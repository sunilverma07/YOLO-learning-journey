import os
os.environ["YOLO_CONFIG_DIR"] = r"E:\YOLOConfig"

from ultralytics import YOLO

# COCO128 sample dataset auto-download hoga (~7MB)
model = YOLO("yolov8n.pt")

results = model.train(
    data="coco128.yaml",
    epochs=3,              # Sirf 3 epochs — flow samajhne ke liye
    imgsz=640,
    batch=8,
    device="cpu",
    project=r"E:\yolo_project\runs",
    name="sample_train"
)