from flask import Flask, render_template, request, jsonify
import os
import time
import subprocess
import base64
import cv2
import numpy as np
from ultralytics import YOLO

from camera import (
    get_frame,
    start_camera,
    stop_camera
)

from video_detector import process_video
model = YOLO("yolov8n.pt")
app = Flask(__name__)

# ---------------------------------------------------
# FOLDERS
# ---------------------------------------------------

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/detected"

VIDEO_UPLOAD_FOLDER = "static/video_uploads"
VIDEO_OUTPUT_FOLDER = "static/detected_videos"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

os.makedirs(VIDEO_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIDEO_OUTPUT_FOLDER, exist_ok=True)

# ---------------------------------------------------
# HOME PAGE
# ---------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")

# ---------------------------------------------------
# IMAGE DETECTION
# ---------------------------------------------------

@app.route("/detect", methods=["POST"])
def detect():

    try:

        file = request.files["image"]

        filename = f"img_{int(time.time())}.jpg"

        input_path = os.path.abspath(
            os.path.join(UPLOAD_FOLDER, filename)
        )

        file.save(input_path)

        result = subprocess.run(
            [
                "python",
                "yolo.py",
                "--image",
                input_path.replace("\\", "/")
            ],
            capture_output=True,
            text=True
        )

        output_filename = result.stdout.strip()

        if not output_filename:
            return jsonify({
                "error": "Detection failed"
            })

        return jsonify({
            "input": f"/static/uploads/{filename}",
            "output": f"/static/detected/{output_filename}"
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        })

# ---------------------------------------------------
# VIDEO DETECTION
# ---------------------------------------------------

@app.route("/detect_video", methods=["POST"])
def detect_video():

    try:

        file = request.files["video"]

        filename = f"video_{int(time.time())}.mp4"

        input_path = os.path.join(
            VIDEO_UPLOAD_FOLDER,
            filename
        )

        file.save(input_path)

        output_filename = f"detected_{filename}"

        output_path = os.path.join(
            VIDEO_OUTPUT_FOLDER,
            output_filename
        )

        process_video(input_path, output_path)

        return jsonify({
            "input_video": f"/static/video_uploads/{filename}",
            "output_video": f"/static/detected_videos/{output_filename}"
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        })

# ---------------------------------------------------
# LIVE CAMERA
# ---------------------------------------------------


@app.route("/process_frame", methods=["POST"])
def process_frame():
    data = request.json["image"]

    # remove base64 prefix
    img_data = data.split(",")[1]

    img_bytes = base64.b64decode(img_data)

    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model(frame, verbose=False)
    annotated = results[0].plot()

    _, buffer = cv2.imencode(".jpg", annotated)
    encoded = base64.b64encode(buffer).decode("utf-8")

    return jsonify({"frame": encoded})

# ---------------------------------------------------
# RUN
# ---------------------------------------------------

# if __name__ == "__main__":

#     app.run(debug=True)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)