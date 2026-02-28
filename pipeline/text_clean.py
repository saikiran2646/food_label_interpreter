# D:\Minor-Project\pipeline\text_clean.py
from __future__ import annotations
import re
from typing import Dict

# Normalize common OCR artifacts
def normalize_text(t: str) -> str:
    t = t.replace("ﬁ", "fi").replace("ﬂ", "fl")
    t = re.sub(r"[|]", "I", t)      # pipe misread as I
    t = re.sub(r"’", "'", t)
    return t

# Regex to match typical Nutrition Facts / ingredients nutrient lines
# Captures vitamins/minerals too so parsing doesn't stop at Protein.
NUTRIENT_LINE = re.compile(
    r"""
    ^\s*
    (?:
        (Calories?)|
        (Total\s+Fat)| (Saturated\s+Fat)| (Trans\s*Fat)|
        (Cholesterol)| (Sodium)|
        (Total\s+Carbohydrate)| (Dietary\s+Fiber)| (Total\s+Sugars?)| (Added\s+Sugars?)|
        (Protein)|
        (Vitamin\s*A|Vitamin\s*C|Vitamin\s*D|Vitamin\s*E|Vitamin\s*K|Vitamin\s*B\d+)|
        (Calcium|Iron|Potassium|Magnesium|Zinc|Phosphorus|Copper|Manganese|Selenium)
    )
    [^0-9%]*                 # skip label artifacts
    ([0-9]+(?:\.[0-9]+)?)?   # value (optional)
    \s*
    (k?cal|g|mg|mcg|µg|ug|%)? # unit (optional)
    .*$
    """,
    re.IGNORECASE | re.VERBOSE
)

def extract_nutrients(text: str) -> Dict[str, str]:
    """
    Parse OCR’d text; return {nutrient: 'value unit'}.
    Includes vitamins/minerals so rows below Protein are captured.
    """
    out: Dict[str, str] = {}
    text = normalize_text(text)

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = NUTRIENT_LINE.search(line)
        if not m:
            continue

        groups = m.groups()
        # nutrient labels occupy all groups except last two (value, unit)
        label = None
        for g in groups[:-2]:
            if g:
                label = g
                break

        value = groups[-2] or ""   # may be empty (e.g., "% Daily Value only")
        unit  = groups[-1] or ""

        # Clean label/unit formatting
        if label:
            label = re.sub(r"\s+", " ", label.strip().title())
            unit  = unit.replace("ug", "µg")  # unify microgram symbol
            out[label] = f"{value} {unit}".strip()

    return out
