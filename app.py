from flask import Flask, render_template, request, jsonify
import os, time, base64
import cv2
import numpy as np
from ultralytics import YOLO

app = Flask(__name__)

# ✅ LOAD MODEL ONLY ONCE
model = YOLO("yolov8n.pt")

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/detected"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---------------- HOME ----------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------- IMAGE DETECTION (FIXED) ----------------
@app.route("/detect", methods=["POST"])
def detect():
    try:
        file = request.files["image"]

        filename = f"{int(time.time())}.jpg"
        path = os.path.join(UPLOAD_FOLDER, filename)

        file.save(path)

        image = cv2.imread(path)

        if image is None:
            return jsonify({"error": "Invalid image"})

        # 🔥 FORCE LOW MEMORY MODE
        results = model.predict(
            image,
            imgsz=320,
            conf=0.25,
            device="cpu",
            verbose=False
        )

        result_img = results[0].plot()

        output_name = f"det_{filename}"
        out_path = os.path.join(OUTPUT_FOLDER, output_name)

        cv2.imwrite(out_path, result_img)

        return jsonify({
            "input": f"/static/uploads/{filename}",
            "output": f"/static/detected/{output_name}"
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# ---------------- VIDEO DETECTION (FIXED) ----------------
@app.route("/detect_video", methods=["POST"])
def detect_video():
    try:
        file = request.files["video"]

        filename = f"{int(time.time())}.mp4"
        input_path = os.path.join("static/video_uploads", filename)
        output_path = os.path.join("static/detected_videos", "det_" + filename)

        os.makedirs("static/video_uploads", exist_ok=True)
        os.makedirs("static/detected_videos", exist_ok=True)

        file.save(input_path)

        cap = cv2.VideoCapture(input_path)

        width = int(cap.get(3))
        height = int(cap.get(4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        out = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, imgsz=640, verbose=False)
            frame = results[0].plot()
            out.write(frame)

        cap.release()
        out.release()

        return jsonify({
            "input_video": f"/static/video_uploads/{filename}",
            "output_video": f"/static/detected_videos/det_{filename}"
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# ---------------- LIVE CAMERA (FIXED FOR FRONTEND ONLY) ----------------
@app.route("/process_frame", methods=["POST"])
def process_frame():
    try:
        data = request.json["image"]
        img_data = data.split(",")[1]

        img_bytes = base64.b64decode(img_data)

        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        results = model.predict(frame, imgsz=640, verbose=False)
        annotated = results[0].plot()

        _, buffer = cv2.imencode(".jpg", annotated)
        encoded = base64.b64encode(buffer).decode("utf-8")

        return jsonify({"frame": encoded})

    except Exception as e:
        return jsonify({"error": str(e)})


# ---------------- RUN (RENDER SAFE) ----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)