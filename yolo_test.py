import os
os.environ["YOLO_CONFIG_DIR"] = r"E:\YOLOConfig"

from ultralytics import YOLO

model = YOLO("yolov8n.pt")
print("YOLO loaded successfully")

results = model(r"C:\Users\u8-sunil.ai\Desktop\RR_Auto\1.png")
print(f"Total detections: {len(results[0].boxes)}")

os.makedirs(r"E:\YOLOOutput", exist_ok=True)
results[0].save(filename=r"E:\YOLOOutput\yolo_test_output.jpg")
print("Output saved: E:\\YOLOOutput\\yolo_test_output.jpg")