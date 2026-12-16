
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

from PIL import Image
from torchvision import transforms
from huggingface_hub import hf_hub_download
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "experiments" / "resnet50_baseline"
    / "best_checkpoint.pth"
)

YUNET_PATH = (
    PROJECT_ROOT / "models" / "face_detection"
    / "face_detection_yunet_2023mar.onnx"
)

CLASS_NAMES = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

app = FastAPI(title="FaceSense AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])



MODEL_REPO_ID = "rohitbisht02/FaceSense-AI-ResNet50"


def ensure_checkpoint():
    if CHECKPOINT_PATH.exists():
        print("Using local checkpoint:", CHECKPOINT_PATH)
        return str(CHECKPOINT_PATH)

    print("Downloading FaceSense AI ResNet50 checkpoint...")

    downloaded_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename="best_checkpoint.pth",
        repo_type="model"
    )

    print("Checkpoint ready:", downloaded_path)
    return downloaded_path


# --------------------------------------------------
# LOAD RESNET50
# --------------------------------------------------

def load_model():

    checkpoint_path = ensure_checkpoint()

    print(f"Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True
    )

    network = models.resnet50(weights=None)
    network.fc = nn.Linear(2048, len(CLASS_NAMES))

    network.load_state_dict(checkpoint["model_state_dict"])

    del checkpoint

    network.to(DEVICE)
    network.eval()

    print(f"ResNet50 loaded on {DEVICE}")

    return network


model = load_model()


# --------------------------------------------------
# LOAD YUNET FACE DETECTOR
# --------------------------------------------------

if not YUNET_PATH.exists():
    raise FileNotFoundError(f"YuNet model not found: {YUNET_PATH}")

face_detector = cv2.FaceDetectorYN.create(
    str(YUNET_PATH),
    "",
    (320, 240),
    0.7,    # Detection confidence threshold
    0.3,    # NMS threshold
    5000    # Top K
)

print("YuNet face detector loaded successfully")


# --------------------------------------------------
# FACE DETECTION
# --------------------------------------------------

def detect_and_crop_face(image: Image.Image):

    rgb_image = np.array(image.convert("RGB"))
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    height, width = bgr_image.shape[:2]

    face_detector.setInputSize((width, height))

    _, faces = face_detector.detect(bgr_image)

    if faces is None or len(faces) == 0:
        return None, None

    # Select the largest detected face
    face = max(faces, key=lambda item: item[2] * item[3])

    x, y, w, h = face[:4].astype(int)

    # Add padding around the detected face
    pad_x = int(w * 0.15)
    pad_y = int(h * 0.15)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)

    face_crop = bgr_image[y1:y2, x1:x2]

    if face_crop.size == 0:
        return None, None

    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    face_image = Image.fromarray(face_rgb)

    bounding_box = {
        "x": int(x),
        "y": int(y),
        "width": int(w),
        "height": int(h)
    }

    return face_image, bounding_box


# --------------------------------------------------
# EMOTION PREDICTION
# --------------------------------------------------

def predict_emotion(face_image: Image.Image):

    image_tensor = transform(face_image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    return {
        "emotion": CLASS_NAMES[predicted_index.item()],
        "confidence": round(confidence.item() * 100, 2),
        "probabilities": {
            CLASS_NAMES[i]: round(
                probabilities[0][i].item() * 100, 2
            )
            for i in range(len(CLASS_NAMES))
        }
    }


# --------------------------------------------------
# API ROUTES
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "project": "FaceSense AI",
        "status": "running",
        "device": str(DEVICE),
        "model": "ResNet50",
        "face_detector": "YuNet"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "face_detector_loaded": face_detector is not None,
        "device": str(DEVICE)
    }


@app.post("/predict")
async def predict(request: Request):

    try:
        image_bytes = await request.body()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="No image received"
            )

        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        face_image, bounding_box = detect_and_crop_face(image)

        if face_image is None:
            return {
                "face_detected": False,
                "emotion": None,
                "confidence": 0,
                "probabilities": {},
                "bounding_box": None,
                "message": "No face detected"
            }

        result = predict_emotion(face_image)

        return {
            "face_detected": True,
            **result,
            "bounding_box": bounding_box,
            "image_width": image.width,
            "image_height": image.height
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
 