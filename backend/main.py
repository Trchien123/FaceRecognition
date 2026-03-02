from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from keras.layers import TFSMLayer
from mtcnn.mtcnn import MTCNN
from PIL import Image
import numpy as np
import cv2
import json
from pathlib import Path
import faiss

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
embedding_model = tf.keras.models.load_model("models/embedding_model.keras", compile=False)
emotion_model = tf.keras.models.load_model("models/emotion_model.keras", compile=False)
anti_spoofing_model = TFSMLayer("models/anti_spoofing/anti_spoofing_savedmodel", call_endpoint="serving_default")
detector = MTCNN()

print("All models loaded successfully!")

# Class maps
FAS_CLASS_MAP = {
    0: '3dMask', 1: 'a4', 2: 'faceMask', 3: 'live', 4: 'pad',
    5: 'pc', 6: 'phone', 7: 'photo', 8: 'poster', 9: 'regionMask', 10: 'upperBodyMask'
}

EMOTION_CLASS_MAP = {
    0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy',
    4: 'Neutral', 5: 'Sadness', 6: 'Surprise'
}

# Employee DB
REG_DIR = Path("db")
REG_DIR.mkdir(exist_ok=True)
EMPLOYEE_FILE = REG_DIR / "employees.json"

if EMPLOYEE_FILE.exists():
    with open(EMPLOYEE_FILE, "r") as f:
        employee_db = json.load(f)
else:
    employee_db = {}

embedding_dim = embedding_model.output_shape[1]
index = faiss.IndexFlatL2(embedding_dim)
if employee_db:
    embeddings = [np.array(emp["embedding"]) for emp in employee_db.values()]
    index.add(np.stack(embeddings))


# ================================
# FACE CROPPING
# ================================
def get_cropped_face(img_cv2, face_box, margin=0.2):
    x, y, w, h = face_box
    H, W = img_cv2.shape[:2]

    x1 = max(0, int(x - w * margin / 2))
    y1 = max(0, int(y - h * margin / 2))
    x2 = min(W, int(x + w * (1 + margin / 2)))
    y2 = min(H, int(y + h * (1 + margin / 2)))

    if x1 >= x2 or y1 >= y2:
        return None

    cropped_bgr = img_cv2[y1:y2, x1:x2]
    cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cropped_rgb)


# ================================
# UPDATED EMOTION PREDICTION (224×224×3)
# ================================
def predict_emotion(face_img):
    # Convert PIL → RGB → NumPy
    img = face_img.convert("RGB")

    # Resize to ViT / CNN expected input
    img = img.resize((224, 224))

    # Convert to numpy and normalize
    x = np.array(img, dtype=np.float32) / 255.0

    # Add batch dimension
    x = np.expand_dims(x, axis=0)

    # Predict
    pred = emotion_model.predict(x, verbose=0)[0]

    # Map class
    emotion = EMOTION_CLASS_MAP[int(np.argmax(pred))]
    return emotion


# ================================
# SPOOF PREDICTION
# ================================
def predict_spoof(face_img):
    img_resized = face_img.resize((128, 128))
    x = np.expand_dims(np.array(img_resized, dtype=np.float32) / 255.0, axis=0)
    output = anti_spoofing_model(x)

    logits = list(output.values())[0].numpy()[0]
    return FAS_CLASS_MAP[np.argmax(logits)]


# ================================
# ROUTES
# ================================
@app.get("/")
def read_root():
    return {"message": "Face Attendance System API"}


@app.post("/register")
async def register(name: str = Form(...), files: list[UploadFile] = File(...)):
    embeddings_list = []

    for file in files:
        img = Image.open(file.file)
        img_cv2 = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        faces = detector.detect_faces(np.array(img))

        if not faces:
            continue

        face_img = get_cropped_face(img_cv2, faces[0]["box"], margin=0.2)
        if face_img is None:
            continue

        x = np.expand_dims(np.array(face_img.resize((112, 112)), dtype=np.float32), axis=0)
        emb = embedding_model.predict(x, verbose=0)[0]
        emb /= np.linalg.norm(emb)

        embeddings_list.append(emb)

    if len(embeddings_list) < 5:
        return {"success": False, "message": "Need at least 5 valid face images"}

    avg_emb = np.mean(embeddings_list, axis=0)
    avg_emb /= np.linalg.norm(avg_emb)

    employee_db[name] = {"embedding": avg_emb.tolist()}
    with open(EMPLOYEE_FILE, "w") as f:
        json.dump(employee_db, f)

    index.add(np.expand_dims(avg_emb, axis=0))
    return {"success": True, "message": f"Registered {name} successfully."}


@app.post("/verify")
async def verify(file: UploadFile = File(...)):
    img = Image.open(file.file)
    img_cv2 = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    faces = detector.detect_faces(np.array(img))

    if not faces:
        return {"success": False, "message": "No face detected"}

    # Cropped face for embedding & emotion
    face_img = get_cropped_face(img_cv2, faces[0]["box"], margin=0.2)
    if face_img is None:
        return {"success": False, "message": "Invalid face crop"}

    # Embedding
    x = np.expand_dims(np.array(face_img.resize((112, 112)), dtype=np.float32), axis=0)
    emb = embedding_model.predict(x, verbose=0)[0]
    emb /= np.linalg.norm(emb)

    # Emotion (still on cropped face)
    emotion = predict_emotion(face_img)

    # Liveness/Spoofing on **full screen**
    full_img = img  # PIL Image of the entire frame
    spoof = predict_spoof(full_img)

    # FAISS search
    name = "Unknown"
    confidence = 0.0

    if len(employee_db) > 0:
        D, I = index.search(np.expand_dims(emb, axis=0), k=1)
        if D[0][0] <= 0.03:
            idx = I[0][0]
            name = list(employee_db.keys())[idx]
            confidence = 1.0 - D[0][0]

    return {
        "success": True,
        "name": name,
        "emotion": emotion,
        "spoof": spoof,
        "confidence": float(confidence)
    }