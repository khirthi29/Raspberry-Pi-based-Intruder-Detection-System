import cv2
import time
import pandas as pd
import numpy as np
import os
from ultralytics import YOLO
from pir_simulation import SyntheticPIR
from collections import deque
from datetime import datetime

# Create output directory if not exist
os.makedirs("logs", exist_ok=True)
os.makedirs("results/snaps", exist_ok=True)


# Load YOLOv8 model (Ultralytics pretrained on COCO)
model = YOLO("yolov8n.pt")  # 'n' version is lightweight

# Initialize PIR simulator
pir = SyntheticPIR(motion_prob=0.05, fps=30)

# Use video file or webcam (0)
video_path = "test_video.mp4"
cap = cv2.VideoCapture(video_path)

# Fusion settings
confidence_threshold = 0.5
sliding_window_duration = 3  # seconds
fps = cap.get(cv2.CAP_PROP_FPS)
sliding_window_size = int(sliding_window_duration * fps)
fusion_window = deque(maxlen=sliding_window_size)

# Output log storage
log_data = []

frame_count = 0
start_time = time.time()

print("[INFO] Starting simulation...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    timestamp = time.time() - start_time

    # 🟨 SKIP frames to improve speed
    if frame_count % 3 != 0:
        continue

    # 🟨 Resize frame to speed up YOLOv8 inference
    frame = cv2.resize(frame, (640, 360))

    # YOLOv8 detection
    results = model(frame)[0]
    detections = results.boxes
    person_detected = False
    confidence = 0

    for box in detections:
        cls = int(box.cls.item())
        conf = float(box.conf.item())
        if model.names[cls] == 'person' and conf >= confidence_threshold:
            person_detected = True
            confidence = conf
            break  # Only care about 1 person detection

    # PIR status
    pir_status = pir.update()

    # Sensor fusion: within sliding window
    fusion_window.append((person_detected, pir_status))

    # Check if both occurred within the window
    intruder_flagged = any(p and pir for p, pir in fusion_window)

    # Logging
    log_entry = {
        "frame": frame_count,
        "timestamp": round(timestamp, 2),
        "person_detected": person_detected,
        "confidence": round(confidence, 2) if person_detected else 0,
        "pir_triggered": pir_status,
        "intruder_flagged": intruder_flagged,
        "cpu_load": round(np.random.uniform(10, 40), 2),  # Simulated
        "ram_usage": round(np.random.uniform(200, 400), 2)  # Simulated MB
    }

    log_data.append(log_entry)

    # Optional: Draw bounding box and show frame
    if person_detected:
        for box in detections:
            cls = int(box.cls.item())
            conf = float(box.conf.item())
            if model.names[cls] == 'person' and conf >= confidence_threshold:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
                cv2.putText(frame, f'Person: {conf:.2f}', (xyxy[0], xyxy[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                break

    cv2.putText(frame, f'PIR: {"ON" if pir_status else "OFF"}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255 if not pir_status else 0), 2)
    cv2.putText(frame, f'ALERT: {"YES" if intruder_flagged else "NO"}', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255) if intruder_flagged else (0,255,0), 2)
    
    if intruder_flagged:
        snap_path = f"results/snaps/frame_{frame_count}_alert.jpg"
        cv2.imwrite(snap_path, frame)

    cv2.imshow("Intruder Detection Simulation", frame)
    if cv2.waitKey(1) == 27:  # ESC to break
        break

# Release everything
cap.release()
cv2.destroyAllWindows()

# Save CSV log
df = pd.DataFrame(log_data)

# to create a unique filename based on timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_filename = f"logs/detection_log_{timestamp}.csv"
df.to_csv(csv_filename, index=False)
print(f"[INFO] Simulation completed. Log saved to logs/detection_log{timestamp}.csv")
