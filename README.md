# Face Attendance System

A comprehensive, modular facial recognition attendance system that integrates identity matching, anti-spoofing (liveness detection), and emotion analysis in a single framework. This project was built from the ground up to explore the fundamental principles of modern computer vision pipelines and deep learning models.

## 🚀 Key Features

* **Face Verification**: Uses a ResNet50 backbone and ArcFace loss to generate 512-dimensional facial embeddings for high-precision identity verification.
* **Anti-Spoofing Module**: A critical security layer that detects presentation attacks such as printed photos, digital screens, and 3D masks using a MobileNetV2 backbone.
* **Emotion Detection**: Powered by a Vision Transformer (ViT), this module classifies seven facial expressions (Angry, Disgusted, Fearful, Happy, Neutral, Sad, Surprised) to provide contextual behavioral cues.
* **Real-Time Processing**: Features a FastAPI backend with FAISS for near-instant identity lookups against a registered employee database.
* **Interactive Interface**: A React-based frontend providing a streamlined workflow for employee registration, attendance checking, and continuous real-time detection.

## 🛠️ Tech Stack

* **Core Models**: ResNet50 (Identity), MobileNetV2 (Liveness), Vision Transformer (Emotion).
* **Backend**: FastAPI, TensorFlow/Keras, MTCNN (Face Detection), FAISS (Vector Search).
* **Frontend**: React, TypeScript, TailwindCSS.

## ⚙️ System Architecture

1.  **Data Preprocessing**: Images are processed through detection and alignment pipelines, including RetinaFace for cropping and quality filtering to ensure clean inputs.
2.  **Liveness Verification**: Before identity check, the system analyzes the frame for 11 distinct spoofing types to ensure a live user is present.
3.  **Embedding Generation**: Identity-specific features are extracted and L2-normalized to project them onto a hypersphere, optimizing them for cosine similarity matching.
4.  **Database Lookup**: The backend performs a high-speed search using FAISS to find the closest match in the employee database (`employees.json`).

## 📊 Performance Summary

* **Verification**: Achieved an AUC of approximately 0.9, representing superior separability in the embedding space.
* **Anti-Spoofing**: Reached 99% training accuracy and 92.4% validation accuracy on the CelebA-Spoof dataset.
* **Emotion Detection**: High AUC scores achieved through a two-stage fine-tuning process (frozen backbone followed by full fine-tuning).

## 📂 Installation & Setup

### Backend
```bash
cd backend
// install necessary librares
uvicorn main:app --reload
```

### Frontend
```bash
cd frontend
npm install
npm start
```

## Acknowledgement
The idea of doing this system is greatly inspired from this Github - https://github.com/yinguobing/arcface?tab=readme-ov-file

## NOTICE
Because of the model is quite heavy, so the training must be performed first after cloning. Then by changing the path correctly, the frontend and backend will work.
