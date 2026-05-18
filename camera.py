import cv2
import base64

from ultralytics import YOLO

# ---------------------------------------------------
# LOAD YOLO MODEL
# ---------------------------------------------------

model = YOLO("yolov8n.pt")

camera = None

# ---------------------------------------------------
# START CAMERA
# ---------------------------------------------------

def start_camera():

    global camera

    if camera is None:

        camera = cv2.VideoCapture(0)

# ---------------------------------------------------
# STOP CAMERA
# ---------------------------------------------------

def stop_camera():

    global camera

    if camera is not None:

        camera.release()

        camera = None

# ---------------------------------------------------
# GET FRAME
# ---------------------------------------------------

def get_frame():

    global camera

    if camera is None:
        return None

    success, frame = camera.read()

    if not success:
        return None

    # YOLO DETECTION
    results = model(frame, verbose=False)

    annotated_frame = results[0].plot()

    # Convert frame to base64
    _, buffer = cv2.imencode('.jpg', annotated_frame)

    frame_base64 = base64.b64encode(buffer).decode('utf-8')

    return frame_base64