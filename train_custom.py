import os
os.environ["YOLO_CONFIG_DIR"] = r"E:\YOLOConfig"

from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.train(
    data=r"E:\yolov8\data.yaml",
    epochs=150,
    imgsz=640,
    batch=4,
    device="cpu",
    mosaic=0.0,
    project=r"E:\yolov8\runs",
    name="washer_model_v2"
)