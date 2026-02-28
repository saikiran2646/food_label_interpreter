# D:\Minor-Project\pipeline\config.py
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]

YOLO_MODEL_PATH = Path(
    os.getenv("YOLO_MODEL_PATH", r"D:\Minor-Project\runscopy\detect\train4\weights\best.pt")
).resolve()

# ---------------- Detection knobs ----------------
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
IOU_THRESHOLD        = float(os.getenv("IOU_THRESHOLD", "0.45"))
DEVICE               = os.getenv("DEVICE", "cpu")  # "cpu" | "cuda" | "cuda:0"

# ---------------- OCR (multilingual) ----------------
OCR_ENGINE    = os.getenv("OCR_ENGINE", "tesseract")  # "paddle" | "tesseract" | "easyocr"
OCR_LANGS     = os.getenv("OCR_LANGS", "eng+hin+tam+tel+jpn+chi_sim+chi_tra")
OCR_LANG_HINT = os.getenv("OCR_LANG_HINT", "hin,tam")
OCR_DPI       = int(os.getenv("OCR_DPI", "300"))

# --- Tesseract specifics (Windows) ---
TESSERACT_EXE = os.getenv("TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# --- PaddleOCR specifics (optional knobs) ---
PADDLE_LANG        = os.getenv("PADDLE_LANG", "multilingual")
PADDLE_USE_GPU     = os.getenv("PADDLE_USE_GPU", "False").lower() == "true"
PADDLE_NUM_THREADS = int(os.getenv("PADDLE_NUM_THREADS", str(os.cpu_count() or 4)))

# --- EasyOCR specifics (optional) ---
EASYOCR_USE_GPU = os.getenv("EASYOCR_USE_GPU", "False").lower() == "true"

# ---------------- Local LLM (Ollama) ----------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:latest")
OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://127.0.0.1:11434")
TRANSLATE_WITH_LLM = os.getenv("TRANSLATE_WITH_LLM", "True").lower() == "true"
TRANSLATION_TARGET = os.getenv("TRANSLATION_TARGET", "en")

# ---------------- Safe import-time status ----------------
CONFIG_ERRORS: list[str] = []
CONFIG_INFOS:  list[str] = []

# Fatal only if YOLO weights missing
if not YOLO_MODEL_PATH.exists():
    CONFIG_ERRORS.append(
        f"[config] YOLO weights not found at: {YOLO_MODEL_PATH}\n"
        f"Set YOLO_MODEL_PATH or fix the path above."
    )

# Tesseract checks
if OCR_ENGINE.lower() == "tesseract":
    tpath = Path(TESSERACT_EXE)
    # If you rely on a specific exe path and it doesn't exist, treat as error
    if not tpath.exists():
        CONFIG_ERRORS.append(
            "[config] Tesseract executable not found at:\n"
            f"         {TESSERACT_EXE}\n"
            "Install Tesseract or set TESSERACT_EXE to the correct path."
        )
    # Multilingual traineddata note (non-fatal info)
    if any(tag in (OCR_LANGS or "") for tag in ("hin", "tam", "tel", "jpn", "chi_sim", "chi_tra")):
        CONFIG_INFOS.append(
            "[config] Using Tesseract with multilingual OCR. Ensure the respective "
            ".traineddata files exist in a tessdata folder (e.g., hin/tam/tel/jpn/chi_sim/chi_tra)."
        )

# Paddle advisory (non-fatal info)
if OCR_ENGINE.lower() == "paddle":
    CONFIG_INFOS.append(
        "[config] OCR_ENGINE=paddle. On Windows CPU, install PaddleOCR & PaddlePaddle CPU builds. "
        "If install is heavy, temporarily set OCR_ENGINE=tesseract."
    )

def assert_config_ok() -> None:
    """Raise only for real errors; infos are for UI display."""
    if CONFIG_ERRORS:
        raise FileNotFoundError("\n".join(CONFIG_ERRORS))
