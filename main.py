import webbrowser
import os
import re
import io

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from PIL import Image
import pytesseract
import cv2
import numpy as np
import google.generativeai as genai

# -------------------------
# CONFIG
# -------------------------
TESSERACT_PATH = os.getenv(
    "TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
else:
    print("⚠️ Tesseract not found. Check path!")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel("gemini-1.5-flash")
else:
    gemini_model = None
    print("⚠️ Gemini API key not set!")

CLAUDE_URL = "https://claude.ai/public/artifacts/b771ad24-d823-4f28-913d-12fc5873e103"

app = FastAPI()

# -------------------------
# AUTO OPEN BROWSER (FIXED)
# -------------------------
browser_opened = False

@app.on_event("startup")
def open_browser():
    global browser_opened
    if not browser_opened:
        try:
            webbrowser.open_new(CLAUDE_URL)
            browser_opened = True
            print("✅ Browser opened")
        except Exception as e:
            print("❌ Browser open failed:", e)

# -------------------------
# CORS
# -------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# HOME REDIRECT
# -------------------------
@app.get("/")
def home():
    return RedirectResponse(CLAUDE_URL)

# -------------------------
# CLEAN TEXT
# -------------------------
def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()

# -------------------------
# PREPROCESS IMAGE (IMPROVED)
# -------------------------
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )
    return thresh

# -------------------------
# SEGMENT LINES
# -------------------------
def segment_lines(img):
    thresh = preprocess(img)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    lines = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h > 15:
            lines.append((y, img[y:y+h, x:x+w]))

    lines = sorted(lines, key=lambda x: x[0])
    return [line for _, line in lines]

# -------------------------
# OCR
# -------------------------
def extract_text(image):
    lines = segment_lines(image)
    results = []

    for line in lines:
        line = cv2.resize(line, None, fx=2, fy=2,
                          interpolation=cv2.INTER_CUBIC)

        config = r'--oem 3 --psm 6 -l eng'
        text = pytesseract.image_to_string(line, config=config)

        text = clean_text(text)

        if text:
            results.append(text)

    return " ".join(results)

# -------------------------
# GEMINI IMPROVEMENT (SAFE)
# -------------------------
def improve_text(text):
    if not gemini_model:
        return text  # fallback

    try:
        response = gemini_model.generate_content(f"""
Correct OCR text into proper readable English.

Rules:
- Fix spelling mistakes
- Fix broken words
- Maintain meaning
- Do not hallucinate

Text:
{text}
""")
        return response.text.strip()
    except Exception as e:
        print("❌ Gemini error:", e)
        return text

# -------------------------
# MAIN API
# -------------------------
@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    try:
        # Validate file
        if not file.content_type.startswith("image/"):
            return JSONResponse(
                {"error": "Invalid file type"},
                status_code=400
            )

        image_bytes = await file.read()

        if len(image_bytes) > 5_000_000:
            return JSONResponse(
                {"error": "File too large (max 5MB)"},
                status_code=400
            )

        # Convert image
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = np.array(pil_image)

        # OCR
        raw_text = extract_text(image)

        if not raw_text:
            return JSONResponse(
                {"error": "No text detected"},
                status_code=400
            )

        final_text = improve_text(raw_text)

        confidence_score = round(min(len(raw_text) / 100, 1.0), 2)

        return JSONResponse({
            "raw_text": raw_text,
            "final_text": final_text,
            "model": "Tesseract + Gemini",
            "confidence_score": confidence_score
        })

    except Exception as e:
        print("❌ ERROR:", e)
        return JSONResponse(
            {"error": str(e)},
            status_code=500
        )