"""
Stress Detection Based on Facial Expression — Flask Backend
Team: G Hari Priya, N Aasritha Devi, Shaik Asma, Shaik Zayan
Guide: Dr D Anusha
"""

import os
import io
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)

MODEL_PATH  = os.path.join("model", "stress_model.h5")
IMG_SIZE    = 48
HAARCASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# ─── Stress Mapping (Rule-Based) ──────────────────────────────────────────────
# Based on Slide 26 of the project presentation
STRESS_MAP = {
    'Angry':    ('High',   'Angry',
                 'Practice deep breathing, meditation, or short relaxation exercises.'),
    'Disgust':  ('High',   'Disgust',
                 'Practice deep breathing, meditation, or short relaxation exercises.'),
    'Fear':     ('High',   'Fear',
                 'Practice deep breathing, meditation, or short relaxation exercises.'),
    'Sad':      ('Medium', 'Sad',
                 'Maintain balance with short breaks and light activities.'),
    'Neutral':  ('Medium', 'Neutral',
                 'Maintain balance with short breaks and light activities.'),
    'Surprise': ('Medium', 'Surprise',
                 'Maintain balance with short breaks and light activities.'),
    'Happy':    ('Low',    'Happy',
                 'Continue positive habits and maintain a healthy life.'),
}

STRESS_PERCENTAGE = {'High': 85, 'Medium': 50, 'Low': 15}

# ─── Load Model ───────────────────────────────────────────────────────────────
model = None

def get_model():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = load_model(MODEL_PATH)
            print("Model loaded successfully.")
        else:
            print(f"WARNING: Model file not found at {MODEL_PATH}. Run train_model.py first.")
    return model


# ─── Helper: Preprocess Face ──────────────────────────────────────────────────
def preprocess_face(face_roi):
    """Resize, convert to grayscale, normalize for CNN input."""
    face = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
    if len(face.shape) == 3:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = face.astype('float32') / 255.0
    face = np.expand_dims(face, axis=-1)   # (48,48,1)
    face = np.expand_dims(face, axis=0)    # (1,48,48,1)
    return face


# ─── Helper: Detect & Predict ─────────────────────────────────────────────────
def detect_and_predict(img_array):
    """
    Detect face in image, run CNN+DNN prediction, return result dict.
    Returns None if no face is detected.
    """
    face_cascade = cv2.CascadeClassifier(HAARCASCADE)
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        return None

    # Take the largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_roi  = img_array[y:y+h, x:x+w]
    face_input = preprocess_face(face_roi)

    loaded_model = get_model()
    if loaded_model is None:
        # Demo mode when no model is trained yet
        probs   = np.random.dirichlet(np.ones(7)).tolist()
        pred_idx = int(np.argmax(probs))
    else:
        probs    = loaded_model.predict(face_input, verbose=0)[0].tolist()
        pred_idx = int(np.argmax(probs))

    emotion    = EMOTION_LABELS[pred_idx]
    confidence = round(probs[pred_idx] * 100, 2)

    # ── Confidence Threshold Fix ───────────────────────────────────────────
    # confidence < 60% అంటే model sure గా లేదు → Neutral గా treat చేయి
    # ఇది Happy గా ఉన్నా High stress వచ్చే problem fix చేస్తుంది
    CONFIDENCE_THRESHOLD = 60.0
    if confidence < CONFIDENCE_THRESHOLD:
        emotion = 'Neutral'

    stress_level, _, suggestion = STRESS_MAP[emotion]
    stress_pct = STRESS_PERCENTAGE[stress_level]

    # Annotate image
    color_map = {'High': (0, 0, 255), 'Medium': (0, 165, 255), 'Low': (0, 200, 0)}
    color = color_map[stress_level]
    cv2.rectangle(img_array, (x, y), (x+w, y+h), color, 2)
    label = f"{emotion} ({confidence:.1f}%)"
    cv2.putText(img_array, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Encode annotated image to base64
    _, buffer = cv2.imencode('.jpg', img_array)
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    # All emotion probabilities for chart
    emotion_probs = {EMOTION_LABELS[i]: round(probs[i] * 100, 2) for i in range(7)}

    return {
        'emotion':       emotion,
        'confidence':    confidence,
        'stress_level':  stress_level,
        'stress_pct':    stress_pct,
        'suggestion':    suggestion,
        'annotated_img': img_b64,
        'emotion_probs': emotion_probs,
        'face_rect':     {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
    }


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect')
def detect():
    return render_template('detect.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Accepts a base64-encoded image from the webcam, runs stress detection,
    returns JSON result.
    """
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image provided'}), 400

    try:
        # Decode base64 → numpy image
        img_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Invalid image data'}), 400

        result = detect_and_predict(img)

        if result is None:
            return jsonify({'error': 'No face detected. Please position your face in the frame.'}), 200

        return jsonify({'success': True, 'result': result})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)