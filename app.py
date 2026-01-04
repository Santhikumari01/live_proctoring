from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from deepface import DeepFace
from mtcnn import MTCNN
from ultralytics import YOLO
import time, os

app = Flask(__name__)

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = "uploads"
REFERENCE_IMAGE_PATH = os.path.join(UPLOAD_FOLDER, "temp_reference.jpg")

FACE_MATCH_THRESHOLD = 60       # %
ABSENCE_THRESHOLD = 5           # seconds

# Face filtering thresholds (IMPORTANT)
MIN_FACE_CONFIDENCE = 0.95
MIN_FACE_AREA = 5000

FORBIDDEN_OBJECTS = ["cell phone", "book", "backpack"]
# ---------------------------------------

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Models
face_detector = MTCNN()
yolo_model = YOLO("yolov8n.pt")

# Proctoring state
proctoring_active = False
last_face_seen_time = None
object_memory = {}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload_photo", methods=["POST"])
def upload_photo():
    photo = request.files.get("photo")
    if not photo:
        return jsonify({"message": "No photo uploaded"}), 400

    photo.save(REFERENCE_IMAGE_PATH)
    return jsonify({"message": "Reference photo uploaded successfully"})

@app.route("/start_proctoring", methods=["POST"])
def start_proctoring():
    global proctoring_active, last_face_seen_time, object_memory
    proctoring_active = True
    last_face_seen_time = time.time()
    object_memory = {}
    return jsonify({"message": "Proctoring started"})

@app.route("/stop_proctoring", methods=["POST"])
def stop_proctoring():
    global proctoring_active
    proctoring_active = False
    return jsonify({"message": "Proctoring stopped"})

@app.route("/analyze", methods=["POST"])
def analyze():
    global last_face_seen_time, object_memory

    if not proctoring_active:
        return jsonify({
            "face_count": None,
            "face_match_score": None,
            "detected_objects": [],
            "video_alerts": []
        })

    frame_file = request.files.get("frame")
    if not frame_file:
        return jsonify({"error": "No frame received"}), 400

    np_img = np.frombuffer(frame_file.read(), np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    alerts = []
    detected_objects = []
    match_score = None

    # ---------- 1️⃣ FACE DETECTION (FIXED) ----------
    raw_faces = face_detector.detect_faces(frame)
    filtered_faces = []

    for f in raw_faces:
        confidence = f.get("confidence", 0)
        x, y, w, h = f["box"]
        area = w * h

        if confidence >= MIN_FACE_CONFIDENCE and area >= MIN_FACE_AREA:
            filtered_faces.append(f)

    face_count = len(filtered_faces)

    if face_count > 1:
        alerts.append("Multiple persons detected")

    # Select largest face only
    main_face = None
    if filtered_faces:
        filtered_faces = sorted(
            filtered_faces,
            key=lambda x: x["box"][2] * x["box"][3],
            reverse=True
        )
        main_face = filtered_faces[0]

    # ---------- 2️⃣ PRESENCE MONITORING ----------
    if face_count >= 1:
        last_face_seen_time = time.time()
    elif last_face_seen_time and time.time() - last_face_seen_time > ABSENCE_THRESHOLD:
        alerts.append("Candidate left frame")

    # ---------- 3️⃣ FACE VERIFICATION ----------
    if face_count == 1 and os.path.exists(REFERENCE_IMAGE_PATH):
        try:
            result = DeepFace.verify(
                img1_path=REFERENCE_IMAGE_PATH,
                img2_path=frame,
                enforce_detection=False,
                model_name="Facenet"
            )
            match_score = round(result.get("confidence", 0), 2)
            if match_score < FACE_MATCH_THRESHOLD:
                alerts.append("Face mismatch")
        except Exception as e:
            print("Face verify error:", e)

    # ---------- 4️⃣ OBJECT DETECTION ----------
    results = yolo_model(frame, conf=0.25, verbose=False)
    current_detected = []

    for r in results:
        for box in r.boxes:
            label = yolo_model.names[int(box.cls)]
            if label in FORBIDDEN_OBJECTS:
                current_detected.append(label)

    for obj in current_detected:
        object_memory[obj] = object_memory.get(obj, 0) + 1

    for key in list(object_memory.keys()):
        if key not in current_detected:
            object_memory[key] = 0

    confirmed_objects = [k for k, v in object_memory.items() if v >= 2]

    if confirmed_objects:
        detected_objects.extend(confirmed_objects)
        alerts.append("Unauthorized object detected")

    return jsonify({
        "face_count": face_count,
        "face_match_score": match_score,
        "detected_objects": list(set(detected_objects)),
        "video_alerts": list(set(alerts))
    })

if __name__ == "__main__":
    app.run(debug=True)
