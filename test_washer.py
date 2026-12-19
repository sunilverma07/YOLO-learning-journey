import os
os.environ["YOLO_CONFIG_DIR"] = r"E:\YOLOConfig"

from ultralytics import YOLO

# Naye trained model ka path
model = YOLO(r"E:\yolov8\runs\washer_model_v2\weights\best.pt")

# Val image pe test (conf=0.15)
results = model(r"E:\yolov8\images\val\5.jpg", conf=0.15)

os.makedirs(r"E:\YOLOOutput", exist_ok=True)
for r in results:
    r.save(filename=r"E:\YOLOOutput\washer_result.jpg")
    print(f"Detections: {len(r.boxes)}")
    for box in r.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        coords = box.xyxy[0].tolist()
        print(f"  Class: {r.names[cls]}, Conf: {conf:.2f}, Box: {coords}")