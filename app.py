from flask import Flask, render_template, request, jsonify
import os
import time
import subprocess

from camera import (
    get_frame,
    start_camera,
    stop_camera
)

from video_detector import process_video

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

@app.route('/frame')
def frame():

    frame_data = get_frame()

    return jsonify({
        "frame": frame_data
    })

@app.route('/start_camera')
def start_camera_route():

    start_camera()

    return "Camera Started"

@app.route('/stop_camera')
def stop_camera_route():

    stop_camera()

    return "Camera Stopped"

# ---------------------------------------------------
# RUN
# ---------------------------------------------------

# if __name__ == "__main__":

#     app.run(debug=True)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)