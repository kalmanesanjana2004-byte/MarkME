"""
Smart Attendance System - Flask Web Application
Main application with routes for webcam feed, attendance marking, and dashboard.
"""
import os
import cv2
import json
import time
import threading
from datetime import datetime
from flask import (
    Flask, render_template, Response, request, jsonify,
    send_file, redirect, url_for
)
import config
from face_manager import FaceManager
from attendance_manager import AttendanceManager

# Initialize Flask app
app = Flask(__name__)
app.secret_key = config.SECRET_KEY

# Initialize managers
face_mgr = FaceManager()
attendance_mgr = AttendanceManager()

# Global state
camera = None
camera_lock = threading.Lock()
is_recognizing = False
recognition_results = []
last_attendance_status = {}


def get_camera():
    """Get or initialize the camera."""
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        time.sleep(0.5)  # Allow camera to warm up
    return camera


def release_camera():
    """Release the camera resource."""
    global camera
    if camera is not None:
        camera.release()
        camera = None


def generate_frames(mode="preview"):
    """
    Generator for video frames.
    mode: 'preview' for simple feed, 'recognize' for face recognition overlay.
    """
    global recognition_results, last_attendance_status

    frame_count = 0

    while True:
        with camera_lock:
            cam = get_camera()
            success, frame = cam.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)  # Mirror the frame
        frame_count += 1

        if mode == "recognize" and is_recognizing:
            # Run recognition every 3rd frame for performance
            if frame_count % 3 == 0:
                results = face_mgr.recognize_faces(frame)
                recognition_results = results

                # Auto-mark attendance for recognized faces
                for result in results:
                    if result["name"] != "Unknown" and result["confidence"] >= config.MIN_CONFIDENCE:
                        status = attendance_mgr.mark_attendance(
                            result["name"], result["confidence"]
                        )
                        last_attendance_status[result["name"]] = status

            # Draw overlays
            for result in recognition_results:
                loc = result["location"]
                name = result["name"]
                conf = result["confidence"]

                # Choose color based on recognition
                if name != "Unknown" and conf >= config.MIN_CONFIDENCE:
                    color = (0, 220, 100)  # Green for recognized
                    label = f"{name} ({conf}%)"
                elif name != "Unknown":
                    color = (0, 180, 255)  # Orange for low confidence
                    label = f"{name}? ({conf}%)"
                else:
                    color = (0, 80, 255)  # Red for unknown
                    label = f"Unknown ({conf}%)"

                # Draw bounding box
                cv2.rectangle(frame,
                              (loc["left"], loc["top"]),
                              (loc["right"], loc["bottom"]),
                              color, 2)

                # Draw label background
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame,
                              (loc["left"], loc["top"] - label_size[1] - 12),
                              (loc["left"] + label_size[0] + 8, loc["top"]),
                              color, -1)

                # Draw label text
                cv2.putText(frame, label,
                            (loc["left"] + 4, loc["top"] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2)

        elif mode == "capture":
            # Draw capture guide overlay
            h, w = frame.shape[:2]
            # Draw face guide oval
            center = (w // 2, h // 2 - 20)
            axes = (120, 160)
            cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 220, 100), 2)
            cv2.putText(frame, "Position your face in the oval",
                        (w // 2 - 160, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 100), 2)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# ==================== ROUTES ====================

@app.route("/")
def index():
    """Main dashboard page."""
    stats = attendance_mgr.get_statistics()
    people = face_mgr.get_registered_people()
    model_trained = face_mgr.is_trained
    return render_template("index.html",
                           stats=stats,
                           people=people,
                           model_trained=model_trained)


@app.route("/recognize")
def recognize_page():
    """Live recognition page."""
    model_trained = face_mgr.is_trained
    return render_template("recognize.html", model_trained=model_trained)


@app.route("/register")
def register_page():
    """Register new person page."""
    return render_template("register.html")


@app.route("/attendance")
def attendance_page():
    """Attendance records page."""
    date = request.args.get("date", datetime.now().strftime("%Y-%m-%d"))
    records = attendance_mgr.get_attendance_by_date(date)
    return render_template("attendance.html", records=records, selected_date=date)


@app.route("/reports")
def reports_page():
    """Reports and analytics page."""
    now = datetime.now()
    year = int(request.args.get("year", now.year))
    month = int(request.args.get("month", now.month))
    summary = attendance_mgr.get_monthly_summary(year, month)
    stats = attendance_mgr.get_statistics()
    return render_template("reports.html",
                           summary=summary,
                           stats=stats,
                           year=year,
                           month=month)


@app.route("/people")
def people_page():
    """Registered people management page."""
    people = face_mgr.get_registered_people()
    return render_template("people.html", people=people)


# ==================== API ROUTES ====================

@app.route("/video_feed/<mode>")
def video_feed(mode):
    """Video streaming route."""
    return Response(
        generate_frames(mode),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/start_recognition", methods=["POST"])
def start_recognition():
    """Start face recognition."""
    global is_recognizing
    if not face_mgr.is_trained:
        return jsonify({"status": "error", "message": "No trained model found. Please train first."})
    is_recognizing = True
    return jsonify({"status": "success", "message": "Recognition started."})


@app.route("/api/stop_recognition", methods=["POST"])
def stop_recognition():
    """Stop face recognition."""
    global is_recognizing, recognition_results
    is_recognizing = False
    recognition_results = []
    return jsonify({"status": "success", "message": "Recognition stopped."})


@app.route("/api/recognition_status")
def recognition_status():
    """Get current recognition status and results."""
    global last_attendance_status
    status_copy = dict(last_attendance_status)
    last_attendance_status = {}  # Clear after reading
    return jsonify({
        "is_active": is_recognizing,
        "results": recognition_results,
        "attendance_updates": status_copy
    })


@app.route("/api/register", methods=["POST"])
def register_person():
    """Start data collection for a new person."""
    data = request.get_json()
    name = data.get("name", "").strip()

    if not name:
        return jsonify({"status": "error", "message": "Name is required."})

    # Check if name already exists
    person_dir = os.path.join(config.DATASET_DIR, name.replace(" ", "_"))
    if os.path.exists(person_dir):
        return jsonify({
            "status": "warning",
            "message": f"{name} already exists. Images will be added to existing data."
        })

    return jsonify({"status": "ready", "message": f"Ready to capture images for {name}."})


@app.route("/api/capture_images", methods=["POST"])
def capture_images():
    """Capture face images for registration."""
    data = request.get_json()
    name = data.get("name", "").strip().replace(" ", "_")
    num_images = data.get("num_images", config.IMAGES_PER_PERSON)

    if not name:
        return jsonify({"status": "error", "message": "Name is required."})

    results = []
    for status in face_mgr.capture_faces(name, num_images):
        results.append(status)

    final_status = results[-1] if results else {"status": "error", "message": "No results."}
    return jsonify(final_status)


@app.route("/api/train", methods=["POST"])
def train_model():
    """Train the face recognition model."""
    result = face_mgr.train_model()
    return jsonify(result)


@app.route("/api/delete_person", methods=["POST"])
def delete_person():
    """Delete a registered person."""
    data = request.get_json()
    name = data.get("name", "")
    result = face_mgr.delete_person(name)
    return jsonify(result)


@app.route("/api/today_attendance")
def today_attendance():
    """Get today's attendance as JSON."""
    records = attendance_mgr.get_today_attendance()
    return jsonify(records)


@app.route("/api/attendance/<date>")
def attendance_by_date(date):
    """Get attendance for a specific date."""
    records = attendance_mgr.get_attendance_by_date(date)
    return jsonify(records)


@app.route("/api/monthly_summary")
def monthly_summary():
    """Get monthly summary."""
    year = int(request.args.get("year", datetime.now().year))
    month = int(request.args.get("month", datetime.now().month))
    summary = attendance_mgr.get_monthly_summary(year, month)
    return jsonify(summary)


@app.route("/api/statistics")
def statistics():
    """Get overall statistics."""
    stats = attendance_mgr.get_statistics()
    return jsonify(stats)


@app.route("/api/download/<date>")
def download_attendance(date):
    """Download attendance CSV for a specific date."""
    content = attendance_mgr.get_csv_content(date)
    if content is None:
        return jsonify({"status": "error", "message": f"No attendance found for {date}."}), 404

    csv_path = attendance_mgr._get_csv_path(date)
    return send_file(csv_path, as_attachment=True,
                     download_name=f"attendance_{date}.csv",
                     mimetype="text/csv")


@app.route("/api/download_all")
def download_all():
    """Download all attendance records as CSV."""
    content = attendance_mgr.get_all_csv_content()

    # Write to temp file
    temp_path = os.path.join(config.ATTENDANCE_DIR, "all_attendance.csv")
    with open(temp_path, "w", encoding="utf-8") as f:
        f.write(content)

    return send_file(temp_path, as_attachment=True,
                     download_name="all_attendance.csv",
                     mimetype="text/csv")


@app.route("/api/release_camera", methods=["POST"])
def api_release_camera():
    """Release camera resource."""
    global is_recognizing
    is_recognizing = False
    release_camera()
    return jsonify({"status": "success", "message": "Camera released."})


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", stats=attendance_mgr.get_statistics(),
                           people=face_mgr.get_registered_people(),
                           model_trained=face_mgr.is_trained), 404


# ==================== MAIN ====================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Smart Attendance System with Face Recognition")
    print("=" * 60)
    print(f"  [Dataset]    {config.DATASET_DIR}")
    print(f"  [Attendance] {config.ATTENDANCE_DIR}")
    print(f"  [Model]      {config.ENCODINGS_FILE}")
    print(f"  [Registered] {len(face_mgr.label_to_name)} people")
    print(f"  [URL]        http://localhost:{config.PORT}")
    print("=" * 60 + "\n")

    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG, threaded=True)
