from ultralytics import YOLO
import cv2
import os
import time
import argparse

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = YOLO("yolov8n.pt")

# ---------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    required=True
)

args = parser.parse_args()

image_path = args.image

# ---------------------------------------------------
# READ IMAGE
# ---------------------------------------------------

image = cv2.imread(image_path)

if image is None:

    print("")

    exit()

# ---------------------------------------------------
# DETECTION
# ---------------------------------------------------

results = model(
    image,
    verbose=False
)

annotated_image = results[0].plot()

# ---------------------------------------------------
# SAVE OUTPUT
# ---------------------------------------------------

OUTPUT_FOLDER = "static/detected"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

output_filename = f"detected_{int(time.time())}.jpg"

output_path = os.path.join(
    OUTPUT_FOLDER,
    output_filename
)

cv2.imwrite(output_path, annotated_image)

# ---------------------------------------------------
# PRINT ONLY FILENAME
# ---------------------------------------------------

print(output_filename)