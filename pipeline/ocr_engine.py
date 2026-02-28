# D:\Minor-Project\pipeline\ocr_engine.py
from __future__ import annotations
from typing import List, Union
from pathlib import Path
import os
import re
import cv2
import numpy as np

from pipeline.config import OCR_LANGS, TESSERACT_EXE

# Optional: OCR language hint from config (backward compatible if missing)
try:
    from pipeline.config import OCR_LANG_HINT  # e.g., "hin,tam"
except Exception:
    OCR_LANG_HINT = ""

# ---------- ENG-first helpers ----------
ASCII_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789%()[]:;.,/- +"

KEYWORDS_EN = (
    "nutrition facts", "serving", "servings per", "calories",
    "amount per serving", "% daily value", "percent daily value",
    "total fat", "saturated fat", "trans fat", "cholesterol", "sodium",
    "total carbohydrate", "dietary fiber", "sugars", "added sugars",
    "protein"
)

def _ascii_ratio(s: str) -> float:
    if not s:
        return 0.0
    ascii_count = sum(1 for ch in s if 32 <= ord(ch) < 127)
    return ascii_count / max(1, len(s))

def _looks_like_english_panel(s: str) -> bool:
    t = (s or "").lower()
    hits = sum(1 for k in KEYWORDS_EN if k in t)
    return hits >= 2 or _ascii_ratio(s) > 0.85
# ---------------------------------------

def _init_tesseract():
    """
    Point pytesseract to the Windows executable using the path from config.py.
    """
    try:
        import pytesseract
    except Exception as e:
        raise ImportError("[ocr] Missing Python libs. Install: pip install pytesseract pillow") from e

    if not TESSERACT_EXE:
        raise FileNotFoundError(
            "[ocr] TESSERACT_EXE is empty. Set it in pipeline/config.py "
            "or as an environment variable."
        )
    if not os.path.exists(TESSERACT_EXE):
        raise FileNotFoundError(
            f"[ocr] Tesseract not found at: {TESSERACT_EXE}\n"
            "Install via winget or fix TESSERACT_EXE in pipeline/config.py."
        )
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE

def _upsample_if_small(img: np.ndarray) -> np.ndarray:
    """Upscale small crops to improve OCR accuracy."""
    h, w = img.shape[:2]
    m = max(h, w)
    if m < 900:
        scale = 2.0
    elif m < 1200:
        scale = 1.5
    else:
        scale = 1.0
    if scale == 1.0:
        return img
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

def _preprocess_for_ocr(crop_bgr: np.ndarray) -> np.ndarray:
    """
    grayscale -> denoise -> CLAHE (contrast) -> adaptive threshold.
    Returns a binarized image (uint8, 0/255).
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 35, 10
    )
    return thr

def _dedup(seq: list[str]) -> list[str]:
    seen = set()
    out = []
    for s in seq:
        if s and s not in seen:
            out.append(s); seen.add(s)
    return out

def _limit_bundle(lang_string: str, max_parts: int = 2) -> str:
    """Ensure a lang bundle never exceeds max_parts (to avoid huge RAM)."""
    parts = [p for p in (lang_string or "").split("+") if p]
    return "+".join(parts[:max_parts]) if parts else "eng"

def _compose_lang_bundles(base_langs: str, hint_csv: str) -> list[str]:
    """
    Build a prioritized list of language bundles (each <= 2 langs).
    Order:
      1) hinted pair (if >=2 hints), then hinted singles
      2) first two from base_langs as a pair, then singles from base_langs
      3) common singles (if present in base_langs)
    """
    base_parts = [p for p in (base_langs or "eng").split("+") if p]
    hints = [h.strip() for h in (hint_csv or "").split(",") if h.strip()]

    bundles: list[str] = []

    # (1) hinted pair + hinted singles
    if len(hints) >= 2:
        bundles.append(_limit_bundle("+".join(hints[:2]), 2))
    for h in hints:
        bundles.append(_limit_bundle(h, 1))

    # (2) base first-two pair + base singles
    if len(base_parts) >= 2:
        bundles.append(_limit_bundle("+".join(base_parts[:2]), 2))
    for b in base_parts:
        bundles.append(_limit_bundle(b, 1))

    # (3) common singles in case they exist in base_langs
    common = ["tam", "tel", "hin", "jpn", "chi_sim", "chi_tra", "eng"]
    for c in common:
        if c in base_parts:
            bundles.append(c)

    # de-duplicate, keep order
    bundles = _dedup(bundles)
    # final safety: ensure each bundle <= 2 parts
    bundles = [_limit_bundle(b, 2) for b in bundles if b]
    # if nothing, default to eng
    return bundles or ["eng"]

def _insert_label_breaks(text: str) -> str:
    """
    If OCR returns a single long line, insert breaks before common nutrition labels
    to help downstream parsers/LLMs. Includes English + Chinese + Telugu + Tamil keywords.
    """
    if text.count("\n") >= 2:
        return text
    pattern = (
        r"(?i)\b(Ingredients?|Calories|Total Fat|Saturated Fat|Trans Fat|Cholesterol|Sodium|"
        r"Total Carbohydrate|Dietary Fiber|Total Sugars|Added Sugars|Protein|Vitamin [A-K0-9]+|"
        r"Calcium|Iron|Potassium|Magnesium|Zinc|Phosphorus|Copper|Manganese|Selenium)\b"
        r"|配料|成分|营养成分|能量|脂肪|碳水|蛋白质|钠|糖|维生素"
        r"|పదార్థాలు|వినియోగం|విధానం|సర్వింగ్|నికర బరువు|ఉత్తమంగా"
        r"|சேர்வுகள்|பயன்பாடு|வழிமுறை|சர்விங்|நிகர எடை|சிறந்த நாள்"
    )
    return re.sub(pattern, r"\n\g<0>", text)

def extract_text_from_box(image_path: Union[str, Path], box: List[int]) -> str:
    """
    Read image at image_path, crop by [x1,y1,x2,y2], run Tesseract, return text (stripped).
    Strategy:
      - PASS 0: English-only with ASCII whitelist (best for US Nutrition Facts).
      - PASS 1: memory-safe multilingual bundles (<=2 langs) with PSM 6/4/11.
      - Insert line breaks before common nutrition labels if text is one line.
    """
    _init_tesseract()

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"[ocr] Cannot read image: {image_path}")

    x1, y1, x2, y2 = map(int, box)
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img_bgr.shape[1] - 1, x2); y2 = min(img_bgr.shape[0] - 1, y2)

    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return ""

    crop = _upsample_if_small(crop)
    proc = _preprocess_for_ocr(crop)

    try:
        import pytesseract
    except Exception as e:
        raise ImportError("[ocr] Missing Python libs. Install: pip install pytesseract pillow") from e

    # ---------- PASS 0: English-only, whitelisted (precise for English panels) ----------
    eng_cfg = (
        "--psm 6 --oem 3 "
        "-c load_system_dawg=0 -c load_freq_dawg=0 "
        f"-c tessedit_char_whitelist={ASCII_WHITELIST}"
    )
    eng_text = pytesseract.image_to_string(proc, lang="eng", config=eng_cfg).strip()
    if len(eng_text) >= 25 and _looks_like_english_panel(eng_text):
        return _insert_label_breaks(eng_text).strip()

    # ---------- PASS 1: memory-safe multilingual retry (<=2 langs at a time) ----------
    bundles = _compose_lang_bundles(OCR_LANGS, OCR_LANG_HINT)
    psm_modes = (6, 4, 11)  # block, single column(s), sparse

    def _cfg(psm: int) -> str:
        return f"--psm {psm} --oem 3 -c load_system_dawg=0 -c load_freq_dawg=0"

    best = eng_text
    best_len = len(best)

    for langs in bundles:
        for psm in psm_modes:
            try:
                cand = pytesseract.image_to_string(proc, lang=langs, config=_cfg(psm)).strip()
            except Exception:
                continue
            if len(cand) > best_len:
                best, best_len = cand, len(cand)
        # early exit if we have a decent chunk and it looks like an English panel
        if best_len >= 40 and _looks_like_english_panel(best):
            break

    return _insert_label_breaks(best).strip()
