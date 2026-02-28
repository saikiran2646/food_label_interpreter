# # pipeline/tableize.py
# from __future__ import annotations
# from typing import List, Tuple
# from pathlib import Path
# import cv2
# import numpy as np

# # we’ll reuse your Tesseract settings (exe + langs) from config
# from pipeline.config import TESSERACT_EXE, OCR_LANGS

# def _ocr_cell(img: np.ndarray) -> str:
#     import pytesseract
#     if TESSERACT_EXE:
#         pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE
#     # light denoise + OCR; allow ASCII plus basic symbols
#     g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     g = cv2.bilateralFilter(g, 5, 40, 40)
#     cfg = (
#         "--psm 6 --oem 3 "
#         "-c load_system_dawg=0 -c load_freq_dawg=0 "
#         "-c preserve_interword_spaces=1 "
#         "-c tessedit_char_whitelist="
#         "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
#         "0123456789%().,;:+-*/_=°µmgkJcalNdLRvi "
#     )
#     txt = pytesseract.image_to_string(g, lang=OCR_LANGS, config=cfg)
#     return " ".join(txt.strip().split())

# def extract_table_markdown(image_path: str | Path, box: List[int]) -> Tuple[str, str]:
#     """
#     Returns (markdown_table, csv_text).
#     If grid not found, falls back to line-based OCR and a 2-col table.
#     """
#     img = cv2.imread(str(image_path))
#     if img is None:
#         return "", ""
#     x1, y1, x2, y2 = map(int, box)
#     x1 = max(0, x1); y1 = max(0, y1)
#     x2 = min(img.shape[1]-1, x2); y2 = min(img.shape[0]-1, y2)
#     crop = img[y1:y2, x1:x2]
#     if crop.size == 0:
#         return "", ""

#     # ---- 1) binarize & find grid lines
#     gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#     gray = cv2.GaussianBlur(gray, (3,3), 0)
#     bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
#                                cv2.THRESH_BINARY_INV, 31, 8)

#     # horizontal & vertical kernels relative to crop size
#     h_len = max(10, crop.shape[1] // 30)
#     v_len = max(10, crop.shape[0] // 30)
#     h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
#     v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

#     h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel, iterations=2)
#     v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel, iterations=2)

#     grid = cv2.addWeighted(h_lines, 0.5, v_lines, 0.5, 0)
#     grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)), iterations=1)

#     # ---- 2) detect cells (connected components)
#     cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     boxes = []
#     area_min = 0.0025 * (crop.shape[0] * crop.shape[1])  # ignore tiny specks
#     for c in cnts:
#         x, y, w, h = cv2.boundingRect(c)
#         if w*h < area_min or w < 12 or h < 12:
#             continue
#         boxes.append((x, y, x+w, y+h))

#     if len(boxes) < 4:
#         # Fallback: no clean grid → split lines left/right into a 2-col table
#         lines_img = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
#                                           cv2.THRESH_BINARY, 35, 10)
#         ys = []
#         hproj = np.sum(lines_img == 0, axis=1)
#         thresh = max(5, int(0.02 * lines_img.shape[1]))
#         in_run = False; start = 0
#         for i, val in enumerate(hproj):
#             if val > thresh and not in_run:
#                 in_run = True; start = i
#             if val <= thresh and in_run:
#                 in_run = False
#                 ys.append((start, i))
#         rows = []
#         for s,e in ys:
#             r = crop[max(0,s-2):min(lines_img.shape[0]-1,e+2), :]
#             rows.append(_ocr_cell(r))
#         # naive split by two+ spaces
#         parsed = [tuple(map(str.strip, re.split(r"\s{2,}", r, maxsplit=1))) if re.search(r"\s{2,}", r)
#                   else (r, "") for r in rows]

#         headers = ["Item", "Value"]
#         md = "| " + " | ".join(headers) + " |\n" + "| " + " | ".join(["---"]*2) + " |\n"
#         csv = ",".join(headers) + "\n"
#         for a,b in parsed:
#             md += f"| {a} | {b} |\n"
#             csv += f"\"{a}\",\"{b}\"\n"
#         return md.strip(), csv.strip()

#     # ---- 3) build a grid from boxes (cluster rows then columns)
#     # sort by top-left y then x
#     boxes.sort(key=lambda b: (b[1], b[0]))
#     # cluster rows
#     rows: list[list[tuple[int,int,int,int]]] = []
#     tol = max(8, crop.shape[0] // 120)
#     for b in boxes:
#         placed = False
#         for row in rows:
#             if abs(b[1] - row[0][1]) <= tol:
#                 row.append(b); placed = True; break
#         if not placed:
#             rows.append([b])
#     # sort cells within each row by x
#     for r in rows:
#         r.sort(key=lambda b: b[0])

#     # normalize column count by choosing the max across rows
#     ncols = max(len(r) for r in rows)
#     # if header row has fewer cells, try to split wide cells
#     # (best-effort: not strictly necessary)

#     # ---- 4) OCR each cell and assemble markdown/csv
#     table_text: list[list[str]] = []
#     for r in rows:
#         row_text = []
#         for (x1,y1,x2,y2) in r:
#             pad = 2
#             cell = crop[max(0,y1+pad):min(crop.shape[0],y2-pad),
#                         max(0,x1+pad):min(crop.shape[1],x2-pad)]
#             row_text.append(_ocr_cell(cell))
#         # pad short rows
#         while len(row_text) < ncols:
#             row_text.append("")
#         table_text.append(row_text[:ncols])

#     # Heuristic: if first row looks like headers (contains words), use it
#     headers = table_text[0]
#     # Simple cleanup (dedupe spaces, strip)
#     headers = [h.strip() or f"Col {i+1}" for i,h in enumerate(headers)]

#     md = "| " + " | ".join(headers) + " |\n" + "| " + " | ".join(["---"]*ncols) + " |\n"
#     csv = ",".join(f"\"{h}\"" for h in headers) + "\n"
#     for row in table_text[1:]:
#         md += "| " + " | ".join(row) + " |\n"
#         csv += ",".join(f"\"{c}\"" for c in row) + "\n"

#     return md.strip(), csv.strip()
