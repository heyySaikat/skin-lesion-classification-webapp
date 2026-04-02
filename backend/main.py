import io
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np

import preprocessing
import inference
import gradcam
import ood

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
# 9-class labels matching model output indices 0-8 (alphabetical, as trained)
CLASSES = ['akiec', 'bcc', 'df', 'mel', 'nv', 'pbk', 'scc', 'sk', 'vasc']

@app.post("/predict")
async def predict_endpoint(image: UploadFile = File(...)):
    # 1. Validation: File type
    if image.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=415, detail="Unsupported media type. Image must be JPEG or PNG.")

    # 2. Validation: File size
    contents = await image.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Payload too large. File size must be under 10MB.")

    # 3. Validation: Image load and dimensions
    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    width, height = pil_img.size
    if width < 100 or height < 100:
        raise HTTPException(status_code=400, detail="Bad request. Image dimensions must be at least 100x100.")

    # 4. Validation: Black/White check
    img_array = np.array(pil_img)
    mean_pixel = np.mean(img_array)
    if mean_pixel < 5 or mean_pixel > 250:
        raise HTTPException(status_code=400, detail="Bad request. Image must not be fully black or white.")

    # 5. Preprocessing
    preprocessed = preprocessing.preprocess_image(pil_img)

    # 6. Inference
    predictions = inference.predict(preprocessed)

    # 7. OOD Detection
    ood_result = ood.check_ood(predictions)

    # 8. Grad-CAM
    gradcam_b64 = None
    if not ood_result.get("is_ood"):
        best_class = max(predictions, key=predictions.get)
        class_index = CLASSES.index(best_class) if best_class in CLASSES else 0
        gradcam_b64 = gradcam.generate(preprocessed, class_index, pil_img)

    # 9. Return Response
    return {
        "predictions": predictions,
        "ood": ood_result,
        "gradcam": gradcam_b64
    }
