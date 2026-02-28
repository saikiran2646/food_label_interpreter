# D:\Minor-Project\pipeline\analyzer.py
from __future__ import annotations
import os
import json
import re
from typing import Iterator, List, Dict, Any
import requests

from pipeline.config import OLLAMA_URL, OLLAMA_MODEL

_SESSION = requests.Session()

# -------------------- EXISTING (unchanged) PROMPTS --------------------
def _fast_prompt(ingredient_text: str) -> str:
    # short, structured, and capped to keep latency low
    return (
        "You are a nutrition expert. Provide a VERY brief, practical assessment.\n\n"
        "Rules: Output exactly 6 bullets (≤12 words each) + 1-line advice.\n"
        "• Overall (optional score /10).\n"
        "• Positives (protein/fiber/whole grains/micronutrients).\n"
        "• Risks (added sugar g, sodium mg, sat/trans fat g; refined carbs).\n"
        "• Additives/Allergens (only if present; list 'contains: …').\n"
        "• Who should be cautious (diabetes, HTN, heart/kidney disease, pregnancy/breastfeeding; only if justified).\n"
        "• Possible side effects if applicable (e.g., sugar alcohols → GI upset).\n"
        "Constraints: Use only info supported by ingredients; if unknown write 'not listed'.\n"
        "Advice: one short practical swap/usage tip.\n\n"
        f"Ingredients:\n{ingredient_text[:800]}\n"
    )

def _options(fast: bool = True) -> dict:
    return {
        "num_predict": 120 if fast else 220,
        "temperature": 0.2,
        "top_k": 15,
        "top_p": 0.9,
        "num_ctx": 512,
        "num_thread": os.cpu_count() or 4,
        "repeat_penalty": 1.05,
        "mirostat": 0,
    }

def _options_detailed() -> dict:
    return {
        "num_predict": 500,
        "temperature": 0.2,
        "top_k": 20,
        "top_p": 0.9,
        "num_ctx": 1024,
        "num_thread": os.cpu_count() or 4,
        "repeat_penalty": 1.05,
        "mirostat": 0,
    }

def _section_prompt(section: str, ingredient_text: str) -> str:
    base_rules = (
        "You are a nutrition expert. Use only what the ingredients justify; "
        "if unknown, write 'not listed'. Keep sentences short and clear.\n\n"
        f"Ingredients:\n{ingredient_text[:1200]}\n\n"
    )
    if section == "Overall":
        return base_rules + "SECTION: Overall\nTask: One-line health summary (optional score /10) and context.\nLength: 2–3 short sentences.\n"
    if section == "Positives":
        return base_rules + "SECTION: Positives\nTask: Benefits (protein/fiber/whole grains/micronutrients; natural ingredients).\nLength: 3–4 short bullets.\n"
    if section == "Risks":
        return base_rules + "SECTION: Risks\nTask: Quantify (added sugar g, sodium mg, sat/trans fat g; refined carbs).\nLength: 3–5 short bullets.\n"
    if section == "Additives/Allergens":
        return base_rules + "SECTION: Additives/Allergens\nTask: List 'contains: …' allergens; flag preservatives/colors/flavor enhancers only if present.\nLength: 3–5 short bullets.\n"
    if section == "Who should be cautious":
        return base_rules + "SECTION: Who should be cautious\nTask: Diabetes, hypertension, heart/kidney disease, pregnancy/breastfeeding, allergies—only if justified.\nLength: 3–5 short bullets.\n"
    if section == "Possible side effects":
        return base_rules + "SECTION: Possible side effects\nTask: Only when applicable (e.g., sugar alcohols → GI upset; MSG → headaches; artificial colors → hyperactivity in children).\nLength: 2–4 short bullets.\n"
    if section == "Advice":
        return base_rules + "SECTION: Advice\nTask: One practical swap or usage tip and portion guidance.\nLength: 1–2 short sentences.\n"
    return base_rules + f"SECTION: {section}\nTask: Provide concise, factual notes.\nLength: 3–5 bullets.\n"

# -------------------- LOW-LEVEL OLLAMA STREAM HELPERS (unchanged behavior) --------------------
def _chat_stream(messages: List[Dict[str, str]], opts: Dict[str, Any]) -> Iterator[str]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "options": opts,
        "keep_alive": "10m",
    }
    with _SESSION.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=180) as r:
        if r.status_code == 404:
            raise FileNotFoundError("/api/chat not available")
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
                chunk = obj.get("message", {}).get("content", "")
                if chunk:
                    yield chunk
            except Exception:
                continue

def _gen_stream(prompt: str, opts: Dict[str, Any]) -> Iterator[str]:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": opts,
        "keep_alive": "10m",
    }
    with _SESSION.post(f"{OLLAMA_URL}/api/generate", json=payload, stream=True, timeout=180) as r:
        if r.status_code == 404:
            raise FileNotFoundError("/api/generate not available")
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
                chunk = obj.get("response", "")
                if chunk:
                    yield chunk
            except Exception:
                continue

# -------------------- MULTILINGUAL AWARENESS (added; minimal intrusion) --------------------
_MULTI_SCRIPT_RE = re.compile(
    r"[\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u3040-\u30FF\u4E00-\u9FFF\u3400-\u4DBF]"
)
# Devanagari (Hindi), Tamil, Telugu, Hiragana/Katakana, CJK Unified Ideographs (Chinese/Japanese Kanji)

def _looks_multilingual(s: str) -> bool:
    if not s:
        return False
    # If we find any of the above script ranges OR if >25% non-ASCII, treat as multilingual
    if _MULTI_SCRIPT_RE.search(s):
        return True
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    return (non_ascii / max(1, len(s))) > 0.25

def _translate_to_english(text: str) -> str:
    """
    Translate to concise English with Ollama while preserving ingredient names.
    Falls back to original text on any error.
    """
    sys_msg = {
        "role": "system",
        "content": (
            "Translate to concise English for nutrition analysis. "
            "Keep ingredient names; transliterate only if needed. "
            "Do not add or infer facts."
        ),
    }
    usr_msg = {"role": "user", "content": f"{text[:2500]}"}
    try:
        out = []
        for chunk in _chat_stream([sys_msg, usr_msg], _options(fast=True)):
            out.append(chunk)
        translated = "".join(out).strip()
        if translated:
            return translated
    except Exception:
        pass

    # Fallback to /generate
    try:
        combined = sys_msg["content"] + "\n\n" + usr_msg["content"]
        out2 = []
        for chunk in _gen_stream(combined, _options(fast=True)):
            out2.append(chunk)
        translated = "".join(out2).strip()
        return translated or text
    except Exception:
        return text

def _maybe_english(text: str) -> str:
    """Return English text: translate if looks multilingual, else return as-is."""
    if _looks_multilingual(text):
        return _translate_to_english(text)
    return text

# -------------------- PUBLIC APIS (only minimal changes to pipe translated text) --------------------
def analyze_with_local_llm_stream(ingredient_text: str, fast: bool = True) -> Iterator[str]:
    """
    Primary streaming path (tries /api/chat, falls back to /api/generate).
    If the input looks multilingual, we translate to English first, then feed your existing prompts.
    """
    english_text = _maybe_english(ingredient_text) if ingredient_text else ingredient_text
    opts = _options(fast)
    sys_msg = {"role": "system", "content": "Be precise, concise, and consumer-friendly."}
    # NOTE: We keep your original prompt text exactly the same; we just pass the English text into it.
    usr_msg = {"role": "user", "content": _fast_prompt(english_text)}
    messages = [sys_msg, usr_msg]

    try:
        yield from _chat_stream(messages, opts)
    except Exception:
        combined = sys_msg["content"] + "\n\n" + usr_msg["content"]
        yield from _gen_stream(combined, opts)

def analyze_sections_stream(ingredient_text: str, sections=None) -> Iterator[str]:
    """Stream a detailed report section-by-section. Prompts unchanged; input text may be pre-translated."""
    if sections is None:
        sections = [
            "Overall",
            "Positives",
            "Risks",
            "Additives/Allergens",
            "Who should be cautious",
            "Possible side effects",
            "Advice",
        ]

    english_text = _maybe_english(ingredient_text) if ingredient_text else ingredient_text

    def _try_stream(prompt_text: str):
        sys_msg = {"role": "system", "content": "Be precise, concise, and consumer-friendly."}
        usr_msg = {"role": "user", "content": prompt_text}
        # try chat
        try:
            yield from _chat_stream([sys_msg, usr_msg], _options_detailed())
            return
        except Exception:
            # fallback to generate
            combined = sys_msg["content"] + "\n\n" + usr_msg["content"]
            yield from _gen_stream(combined, _options_detailed())

    for sec in sections:
        yield f"\n**{sec}**\n"
        # Keep your prompt template 100% as-is, but feed English text into it.
        for piece in _try_stream(_section_prompt(sec, english_text)):
            yield piece
        yield "\n"

def analyze_with_local_llm(ingredient_text: str, fast: bool = True) -> str:
    """Non-streaming convenience (collects the stream)."""
    out = []
    for piece in analyze_with_local_llm_stream(ingredient_text, fast=fast):
        out.append(piece)
    return "".join(out).strip() or "No response from local LLM."
