# D:\Minor-Project\app.py

import os
import sys
import tempfile
import cv2
import numpy as np
import streamlit as st
import requests

# Ensure project root is importable even when Streamlit changes CWD
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---- Package imports (fail gracefully if something is missing) ----
try:
    from pipeline.detector import detect_ingredient_box
    from pipeline.ocr_engine import extract_text_from_box
    from pipeline.analyzer import (
        analyze_with_local_llm_stream,
        analyze_sections_stream,
        analyze_with_local_llm,
    )
    from pipeline.config import YOLO_MODEL_PATH, OLLAMA_URL
except Exception as e:
    st.error(f"Import error: {e}")
    st.stop()

st.set_page_config(page_title="Ingredient Analyzer (YOLO + OCR + Local LLM)", layout="centered")
st.title("🥫 Ingredient Analyzer — YOLOv8 + OCR (Tesseract) + Local LLM")

st.markdown(
    """
Upload a food package image. The app will:
1) detect the **ingredient/nutrition box** with YOLOv8,  
2) extract the **text** with OCR (Tesseract), and  
3) generate a **health analysis** using your local LLM (Ollama).  
"""
)

def _draw_box_preview(img_bgr, box):
    x1, y1, x2, y2 = map(int, box)
    vis = img_bgr.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
    return vis, img_bgr[y1:y2, x1:x2]

def _ollama_ok():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False

def _shorten_for_llm(text: str, limit: int = 1200) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    keep = None
    for ln in lines:
        if "ingredient" in ln.lower():
            keep = ln
            break
    if not keep:
        keep = " ".join(lines)
    return keep[:limit]

# ---------------- Sidebar ----------------
with st.sidebar:
    st.subheader("Model / Runtime")
    st.caption("Choose speed vs. detail and monitor Ollama status.")
    st.write("YOLO weights:")
    st.code(str(YOLO_MODEL_PATH), language="text")
    st.caption("Ensure this path exists and points to your trained `best.pt`.")

    fast_mode = st.toggle("⚡ Fast mode", value=True)
    mode = st.radio("Analysis mode", ["Fast (6 bullets)", "Detailed (section-by-section)"], index=1)

    if _ollama_ok():
        st.success(f"Ollama OK: {OLLAMA_URL}")
    else:
        st.warning(f"Ollama not reachable at {OLLAMA_URL}. Start it with `ollama serve`.")

# ---------------- Main flow ----------------
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
analyze_btn = st.button("Run Analysis", type="primary", disabled=not uploaded)

if analyze_btn and uploaded:
    # Save upload to a temp file
    tmpdir = tempfile.mkdtemp()
    img_path = os.path.join(tmpdir, uploaded.name)
    with open(img_path, "wb") as f:
        f.write(uploaded.read())

    st.image(img_path, caption="Uploaded Image", use_column_width=True)

    # 1) Detection
    with st.status("Detecting ingredient box with YOLOv8…", expanded=False) as status:
        try:
            box = detect_ingredient_box(img_path)  # -> [x1,y1,x2,y2] or None
        except FileNotFoundError as e:
            st.error(f"YOLO weights not found. Update `YOLO_MODEL_PATH` in pipeline/config.py. {e}")
            box = None
            status.update(label="Detection failed", state="error")
        except Exception as e:
            st.error(f"Detection error: {e}")
            box = None
            status.update(label="Detection failed", state="error")
        else:
            if box is None:
                status.update(label="Detection failed", state="error")
            else:
                status.update(label="Detection complete", state="complete")
 
    if box is not None:
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            st.error("Failed to read the uploaded image (cv2.imread returned None).")
            st.stop()

        vis, crop = _draw_box_preview(img_bgr, box)
        st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="Detected Ingredient Box", use_column_width=True)
        st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption="Cropped Region for OCR", use_column_width=True)

        # 2) OCR
        with st.status("Extracting text with OCR…", expanded=False) as status:
            try:
                extracted_text = extract_text_from_box(img_path, box)
            except Exception as e:
                st.error(f"OCR error: {e}")
                extracted_text = ""
                status.update(label="OCR failed", state="error")
            else:
                if not extracted_text.strip():
                    status.update(label="OCR finished (empty)", state="complete")  # valid state
                    st.warning("OCR returned empty text. Try a clearer image (higher resolution, less glare).")
                else:
                    status.update(label="OCR finished", state="complete")

        st.text_area("Extracted OCR Text", extracted_text, height=220)

        # 3) Analysis
        if extracted_text.strip():
            cleaned_text = _shorten_for_llm(extracted_text)
            st.markdown("### 🧠 Health Analysis")
            placeholder = st.empty()
            accum = ""

            with st.status("Generating analysis…", expanded=False) as status:
                try:
                    if mode.startswith("Fast"):
                        for chunk in analyze_with_local_llm_stream(cleaned_text, fast=fast_mode):
                            accum += chunk
                            placeholder.write(accum)
                    else:
                        for chunk in analyze_sections_stream(cleaned_text):
                            accum += chunk
                            placeholder.write(accum)
                    status.update(label="LLM analysis complete", state="complete")
                except Exception as e:
                    accum = f"LLM error: {e}"
                    placeholder.write(accum)
                    status.update(label="LLM error", state="error")

            st.download_button(
                label="📄 Download Report",
                data=accum,
                file_name="ingredient_health_report.txt",
                mime="text/plain",
            )
