from ultralytics import YOLO
import cv2
import os

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = YOLO("yolov8n.pt")

# ---------------------------------------------------
# PROCESS VIDEO
# ---------------------------------------------------

def process_video(input_path, output_path):

    cap = cv2.VideoCapture(input_path)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        fps = 25

    # ---------------------------------------------------
    # BETTER CODEC
    # ---------------------------------------------------

    # fourcc = cv2.VideoWriter_fourcc(*'avc1')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # YOLO DETECTION
        results = model(
            frame,
            verbose=False
        )

        annotated_frame = results[0].plot()

        out.write(annotated_frame)

    cap.release()
    out.release()