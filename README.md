# KrishiRakshak — Advanced Plant Disease Detection Backend

KrishiRakshak is a robust and intelligent backend service built to detect and analyze plant diseases from leaf images. By combining multiple deep learning architectures with a Large Language Model (LLM) fallback, it ensures high-accuracy predictions, detailed disease progression tracking, and automated treatment recommendations.

## 🚀 Overview

The primary goal of KrishiRakshak is to assist farmers and agricultural professionals to identify plant diseases rapidly. When an image is uploaded via the API, the backend processes it through a sophisticated AI pipeline and returns localized detection bounding boxes, confidence metrics, and actionable treatment methodologies.

## 🧠 The AI Pipeline

The system is not reliant on a single model. Instead, it utilizes a multi-step sequential machine learning pipeline:

1. **YOLOv8 (Leaf Detection):** 
   - The user uploads an image containing a plant leaf. 
   - A YOLOv8 Nano model scans the image to identify the exact coordinates of the leaf, generating a bounding box and cropping out irrelevant background noise to improve the primary classifier's accuracy.

2. **EfficientNet-B4 (Primary Classifier):**
   - The cropped leaf image is fed into a custom-trained `EfficientNet-B4` model.
   - It identifies the specific plant species and diagnoses the disease from a repertoire of 38 distinct classes derived from the **PlantVillage** dataset.

3. **ResNet50 (Ensemble Validation):**
   - Operating in parallel with EfficientNet, a secondary `ResNet50` model also evaluates the cropped leaf.
   - The backend compares the outputs of both models (Ensemble Learning) to cross-validate the results, maximizing classification confidence.

4. **Gemini 2.5 Vision AI (Fallback & Explanations):**
   - **Low Confidence Fallback:** If the ensemble models exhibit low confidence (e.g., encountering an unsupported plant or extremely distorted image), the image is securely routed to the Google Gemini Vision API for advanced zero-shot analysis.
   - **Rich Descriptions:** Gemini is also used to generate highly detailed, contextual agricultural treatments, symptom charts, and prevention strategies based on the identified disease.

## ✨ Features

- **FastAPI Core:** Extremely fast, asynchronous, and robust RESTful API endpoints.
- **Ensemble ML Architecture:** Decreases false positives significantly.
- **Graceful Degradation:** If local models fail or are missing, it falls back to API-driven logic (Demo/Gemini Mode).
- **History Tracking:** Automatically logs predictions into an SQLite database (using SQLAlchemy/Aiosqlite) for historical tracking and pagination.
- **Colab Training Ready:** Includes `train_models_colab.py` for effortless reproduction and fine-tuning on free GPU constraints.

## 🛠 Tech Stack

- **Framework:** FastAPI (Python)
- **Machine Learning Layer:** PyTorch, `timm` (PyTorch Image Models), Ultralytics (YOLOv8)
- **GenAI Layer:** Google Generative AI (Gemini) SDK
- **Database:** SQLite (with `aiosqlite`) and SQLAlchemy ORM
- **Migrations:** Alembic
- **Image Processing:** Pillow (PIL)

## 📦 Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Anujch8889/KrishiRakshakBackend.git
cd KrishiRakshakBackend
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables
Duplicate `.env.example` to `.env` and fill in your credentials.
```bash
cp .env.example .env
```
Ensure you provide your `GEMINI_API_KEY`.

### 5. Add Trained Models
Download your trained `.pt` files and place them in the `/models` directory:
- `models/efficientnet_disease.pt`
- `models/resnet_disease.pt`
- `models/yolov8_leaf_detector.pt`

### 6. Run the Application
```bash
python main.py
```
*The API will be available at `http://127.0.0.1:8000`*

## 📚 API Endpoints

- `POST /api/v1/detect`: Upload a leaf image (multipart/form-data) to identify diseases.
- `GET /api/v1/detect/history`: Retrieve paginated history of past scans.
- `GET /api/v1/detect/{id}`: Fetch detailed breakdown of a specific scan.
- `GET /api/v1/detect/supported-plants`: Get a list of supported plants & diseases.

---
*Built with ❤️ for Agricultural Innovation.*
