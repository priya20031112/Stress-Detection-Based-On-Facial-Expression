# Stress Detection Based on Facial Expression

**Team Members:**
| Name | Roll No |
|------|---------|
| G Hari Priya | 22X41A4220 |
| N Aasritha Devi | 22X41A4236 |
| Shaik Asma | 22X41A4251 |
| Shaik Zayan | 22X41A4248 |

**Guide:** Dr D Anusha

---

## Project Overview

A real-time, non-intrusive stress detection system using **CNN + DNN deep learning** trained on the **FER2013** dataset. The system detects facial emotions through a webcam and maps them to **Low / Medium / High** stress levels with actionable suggestions.

---

## Project Structure

```
stress_detection/
│
├── app.py                  ← Flask backend (main server)
├── train_model.py          ← CNN+DNN model training script
├── requirements.txt        ← Python dependencies
│
├── model/
│   └── stress_model.h5     ← Trained model (generated after training)
│
├── templates/
│   ├── index.html          ← Home page
│   └── detect.html         ← Real-time detection page
│
└── static/
    ├── css/
    │   └── style.css       ← All styles
    └── js/
        └── detect.js       ← Webcam capture & result display
```

---

## Setup Instructions

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download FER2013 Dataset
Download `fer2013.csv` from:
https://www.kaggle.com/datasets/msambare/fer2013

Place `fer2013.csv` in the project root folder.

### Step 3 — Train the Model
```bash
python train_model.py
```
This saves `model/stress_model.h5` and plots training history.

### Step 4 — Run the Web Application
```bash
python app.py
```
Open your browser at: **http://localhost:5000**

---

## System Architecture

```
Webcam → Face Detection (OpenCV Haar Cascade)
       → Preprocessing (Grayscale, Resize 48×48, Normalize)
       → CNN Feature Extraction (Conv2D + MaxPool + BatchNorm)
       → DNN Classifier (Dense layers + Softmax)
       → Emotion (7 classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
       → Stress Level Mapping (Rule-Based)
              ↓
       High   → Angry / Disgust / Fear
       Medium → Neutral / Surprise / Sad
       Low    → Happy
       → Suggestion Display
```

---

## CNN + DNN Model Architecture

| Layer | Type | Details |
|-------|------|---------|
| Input | — | 48×48×1 grayscale |
| Block 1 | Conv2D × 2 | 32 filters, ReLU |
| — | MaxPool + Dropout | 2×2, 0.25 |
| Block 2 | Conv2D × 2 | 64 filters, ReLU |
| — | MaxPool + Dropout | 2×2, 0.25 |
| Block 3 | Conv2D × 2 | 128 filters, ReLU |
| — | MaxPool + Dropout | 2×2, 0.25 |
| DNN 1 | Dense | 512 units, ReLU |
| DNN 2 | Dense | 256 units, ReLU |
| Output | Dense (Softmax) | 7 classes |

---

## Stress Mapping Rules (Slide 26)

| Emotion | Stress Level | Suggestion |
|---------|-------------|------------|
| Angry / Fear / Disgust | High | Practice deep breathing, meditation, or short relaxation exercises. |
| Neutral / Surprise / Sad | Medium | Maintain balance with short breaks and light activities. |
| Happy | Low | Continue positive habits and maintain a healthy life. |

---

## Technologies Used

| Category | Technology |
|----------|-----------|
| Language | Python 3, HTML, CSS, JavaScript |
| Deep Learning | TensorFlow / Keras |
| Computer Vision | OpenCV |
| Web Framework | Flask |
| Data Processing | NumPy, Pandas |
| Dataset | FER2013 |
| IDE | VS Code / Google Colab |
