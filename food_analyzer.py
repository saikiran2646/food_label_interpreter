import os
import cv2
import json
import time
import openai
import easyocr
from ultralytics import YOLO

# ====== 🔧 CONFIGURATION ======
YOLO_MODEL_PATH = "runs/detect/train/weights/best.pt"   # ✅ UPDATE this path to your YOLOv8 model
CLASS_NAME = "ingredient_list"                           # Change if you have multiple classes
CONFIDENCE_THRESHOLD = 0.4
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")             # Or replace with your key as string

openai.api_key = OPENAI_API_KEY

# Prompt to extract ingredient list from OCR text
PROMPT_INGREDIENTS = """Extract ingredient lists from the following texts. The ingredient list should start with the first ingredient and end with the last ingredient. It should not include allergy, label or origin information.
Return only a single JSON list. Each item must contain:
- "text": the original ingredient list (unaltered)
- "lang": the detected language."""


# === STEP 1: Detect Ingredient Box ===
def detect_ingredient_region(image_path):
    model = YOLO(YOLO_MODEL_PATH)
    results = model(image_path, conf=CONFIDENCE_THRESHOLD)
    boxes = results[0].boxes

    if len(boxes) == 0:
        print("❌ No ingredient list detected.")
        return None

    xyxy = boxes[0].xyxy[0].tolist()
    return list(map(int, xyxy))


# === STEP 2: Crop Detected Region ===
def crop_image(image_path, bbox):
    image = cv2.imread(image_path)
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2]


# === STEP 3: OCR on Cropped Image ===
def extract_text_from_image(image_crop):
    reader = easyocr.Reader(['en'], gpu=True)
    result = reader.readtext(image_crop, detail=0)
    text = " ".join(result)
    print(f"\n🔠 OCR Text:\n{text[:200]}...\n")
    return text


# === STEP 4: Extract Ingredients Using GPT ===
def extract_ingredients(text):
    messages = [
        {"role": "system", "content": "You are a food expert. Only return compact JSON."},
        {"role": "user", "content": f"{PROMPT_INGREDIENTS}\n\n'''{text}'''"}
    ]

    while True:
        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=messages
            )
            break
        except openai.error.RateLimitError:
            print("⚠️ Rate limit hit. Waiting 60s...")
            time.sleep(60)

    content = response.choices[0].message.content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        print("❌ Invalid JSON from GPT:\n", content)
        return None


# === STEP 5: Analyze Health Risks Using GPT ===
def analyze_health_impact(ingredient_text):
    prompt = f"""
    You are a health and nutrition expert. Analyze this ingredient list and tell whether it's healthy or not.
    Point out any harmful additives, allergens, or controversial ingredients, and explain the long-term effects.
    
    Ingredients: {ingredient_text}
    """

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You're a professional health advisor."},
            {"role": "user", "content": prompt}
        ]
    )

    print("\n🩺 Health Impact Analysis:\n")
    print(response.choices[0].message.content)


# === MAIN PIPELINE ===
def run_pipeline(image_path):
    print(f"\n🚀 Processing image: {image_path}")

    bbox = detect_ingredient_region(image_path)
    if not bbox:
        return

    cropped = crop_image(image_path, bbox)
    ocr_text = extract_text_from_image(cropped)

    if not ocr_text.strip():
        print("❌ OCR failed.")
        return

    ingredients_json = extract_ingredients(ocr_text)

    if ingredients_json:
        print("✅ Extracted Ingredients:")
        print(json.dumps(ingredients_json, indent=4))
        ingredient_text = ingredients_json[0]["text"]
        analyze_health_impact(ingredient_text)
    else:
        print("❌ GPT could not parse ingredients.")


# === ENTRY POINT ===
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python food_analyzer.py path/to/food_image.jpg")
        exit(1)

    img_path = sys.argv[1]
    run_pipeline(img_path)
