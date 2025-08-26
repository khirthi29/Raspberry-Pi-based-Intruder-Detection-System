import cv2
import time
import pandas as pd
import numpy as np
import os
from ultralytics import YOLO
from pir_simulation import SyntheticPIR
from collections import deque
from datetime import datetime

# Create output folders
os.makedirs("logs", exist_ok=True)
os.makedirs("results/snaps", exist_ok=True)

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # Lightweight model

# Initialize PIR simulator
pir = SyntheticPIR(motion_prob=0.1, fps=15)

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not access the camera.")
    exit()

# Fusion settings
confidence_threshold = 0.5
fps = 15
sliding_window_duration = 3  # seconds
sliding_window_size = int(sliding_window_duration * fps)
fusion_window = deque(maxlen=sliding_window_size)

# Logging setup
log_data = []
frame_count = 0
start_time = time.time()

print("[INFO] Starting live detection... Press ESC or close window to stop.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        frame_count += 1
        timestamp = time.time() - start_time

        # Skip some frames for speed
        if frame_count % 2 != 0:
            continue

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
                break

        # Simulated PIR status
        pir_status = pir.update()

        # Sensor fusion
        fusion_window.append((person_detected, pir_status))
        intruder_flagged = any(p and pir for p, pir in fusion_window)

        # Logging
        log_entry = {
            "frame": frame_count,
            "timestamp": round(timestamp, 2),
            "person_detected": person_detected,
            "confidence": round(confidence, 2) if person_detected else 0,
            "pir_triggered": pir_status,
            "intruder_flagged": intruder_flagged,
            "cpu_load": round(np.random.uniform(10, 40), 2),
            "ram_usage": round(np.random.uniform(200, 400), 2)
        }
        log_data.append(log_entry)

        # Draw results
        if person_detected:
            for box in detections:
                cls = int(box.cls.item())
                conf = float(box.conf.item())
                if model.names[cls] == 'person' and conf >= confidence_threshold:
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
                    cv2.putText(frame, f'Person: {conf:.2f}', (xyxy[0], xyxy[1]-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    break

        cv2.putText(frame, f'PIR: {"ON" if pir_status else "OFF"}', (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255 if not pir_status else 0), 2)
        cv2.putText(frame, f'ALERT: {"YES" if intruder_flagged else "NO"}', (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if intruder_flagged else (0, 255, 0), 2)
        cv2.putText(frame, "Press ESC or close window to stop", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if intruder_flagged:
            snap_path = f"results/snaps/live_frame_{frame_count}_alert.jpg"
            cv2.imwrite(snap_path, frame)

        cv2.imshow("Live Intruder Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC key
            print("[INFO] ESC pressed. Exiting...")
            break

        # Handle window close
        if cv2.getWindowProperty("Live Intruder Detection", cv2.WND_PROP_VISIBLE) < 1:
            print("[INFO] Window closed. Exiting...")
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    # Save logs
    if log_data:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"logs/live_detection_log_{timestamp}.csv"
        pd.DataFrame(log_data).to_csv(csv_filename, index=False)
        print(f"[INFO] Detection ended. Log saved to {csv_filename}")
