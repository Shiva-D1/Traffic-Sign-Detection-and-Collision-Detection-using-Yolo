from ultralytics import YOLO
import os

# Paths
DATA_YAML = r"C:\Users\CRD\Desktop\final_project\dataset\data.yaml"
PROJECT_DIR = "YOLOv8_results"
RUN_NAME = "traffic_sign_yolov8_accuracy"
MODEL_PATH = "yolov8s.pt"

# Hyperparameters
IMG_SIZE = 640      # Slightly smaller for faster training
BATCH_SIZE = 2
EPOCHS = 50
WORKERS = 2         # Reduce data loading threads
DEVICE = 0
FP16 = True

if __name__ == "__main__":
    model = YOLO(MODEL_PATH)

    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        workers=WORKERS,
        optimizer="AdamW",
        patience=20,
        augment=True,
        scale=0.75,          # Moderate scaling for small objects
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=True,         # Strong augmentation initially
        close_mosaic=5,      # Disable mosaic last 5 epochs
        mixup=0.05,          # Small mixup
        fliplr=0.5,          # Horizontal flips
        flipud=0.0,          # No vertical flips
        degrees=10,          # Small rotations
        cache=True,
        half=FP16
    )

    print("✅ YOLOv8 training finished! Check results in:", os.path.join(PROJECT_DIR, RUN_NAME))
