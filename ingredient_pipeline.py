import os
import cv2
import json
import openai
import easyocr
from ultralytics import YOLO
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
# === CONFIGURATION ===
YOLO_MODEL_PATH =r"C:\Users\shiva\Downloads\runs_27_04\runs\detect\train\weights\best.pt"
  # ✅ Your trained model here
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")           # or paste directly as a string
CONFIDENCE_THRESHOLD = 0.4

openai.api_key = OPENAI_API_KEY


# === STEP 1: Detect Ingredient List ===
def detect_ingredient_box(image_path):
    model = YOLO(YOLO_MODEL_PATH)
    results = model(image_path, conf=CONFIDENCE_THRESHOLD)
    boxes = results[0].boxes

    if not boxes or len(boxes) == 0:
        print("❌ No ingredient list detected.")
        return None

    xyxy = boxes[0].xyxy[0].tolist()
    return list(map(int, xyxy))


# === STEP 2: Crop the Detected Region ===
def crop_image(image_path, bbox):
    img = cv2.imread(image_path)
    x1, y1, x2, y2 = bbox
    cropped = img[y1:y2, x1:x2]
    return cropped


# === STEP 3: OCR with EasyOCR ===
def extract_text_from_image(image_crop):
    reader = easyocr.Reader(['en'], gpu=True)
    results = reader.readtext(image_crop, detail=0)
    text = " ".join(results)
    print(f"\n🔍 OCR Extracted Text:\n{text}\n")
    return text


# === STEP 4: GPT Health Analysis ===
def analyze_ingredients_with_gpt(ingredient_text):
    openai.api_key = OPENAI_API_KEY  # 🔐 Set it here!

    prompt = f"""
You are a food scientist and nutritionist. The following is a list of food ingredients:

{ingredient_text}

Please identify any potentially harmful or controversial ingredients, common allergens, and give a brief summary of the long-term health implications of consuming this product. Return the answer in clear bullet points.
    """

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You're an expert on food ingredients."},
            {"role": "user", "content": prompt}
        ]
    )

    answer = response.choices[0].message.content
    print("\n🩺 GPT Health Analysis:\n")
    print(answer)
    return answer


# === MAIN FUNCTION ===
def run_pipeline(image_path):
    print(f"\n📦 Processing image: {image_path}")

    box = detect_ingredient_box(image_path)
    if not box:
        return

    cropped = crop_image(image_path, box)
    ingredient_text = extract_text_from_image(cropped)

    if ingredient_text.strip():
        analyze_ingredients_with_gpt(ingredient_text)
    else:
        print("❌ OCR returned empty text.")


# === ENTRY POINT ===
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python ingredient_pipeline.py path/to/image.jpg")
    else:
        run_pipeline(sys.argv[1])
