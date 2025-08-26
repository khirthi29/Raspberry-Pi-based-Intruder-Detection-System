import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score

# Paths
LOG_PATH = "logs\detection_log.csv"

# Extract CSV name without extension and create a unique folder for plots
csv_filename = os.path.splitext(os.path.basename(LOG_PATH))[0]
PLOT_DIR = os.path.join("results", csv_filename)
os.makedirs(PLOT_DIR, exist_ok=True)


# Load detection log
df = pd.read_csv(LOG_PATH)

# Round timestamps for easier plotting
df['timestamp'] = df['timestamp'].round(1)

# Compute confusion matrix
y_true = df['pir_triggered'] & df['person_detected']  # ground truth intrusion
y_pred = df['intruder_flagged']                       # predicted by fusion system

cm = confusion_matrix(y_true, y_pred)
labels = ["No Intrusion", "Intrusion"]

# Compute metrics
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
accuracy = accuracy_score(y_true, y_pred)

# Latency calculation (mean delay between PIR + camera signal and actual flag)
latency_frames = []
flag_indices = df.index[df['intruder_flagged'] == True].tolist()
for idx in flag_indices:
    for back in range(10):
        if idx - back >= 0 and df.loc[idx - back, 'pir_triggered'] and df.loc[idx - back, 'person_detected']:
            latency_frames.append(back)
            break
avg_latency_sec = round(sum(latency_frames)/len(latency_frames)/30, 3) if latency_frames else 0

# Plot 1: Intruder Flags over Time
plt.figure()
df['alert_count'] = df['intruder_flagged'].astype(int)
df.groupby('timestamp')['alert_count'].sum().plot()
plt.title("Intruder Alerts Over Time")
plt.xlabel("Time (s)")
plt.ylabel("Number of Alerts")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "plot1_intruder_alerts.png"))
plt.close()

# Plot 2: Confusion Matrix
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap="YlOrRd", xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "plot2_confusion_matrix.png"))
plt.close()

# Plot 3: Resource Usage
plt.figure()
plt.plot(df['timestamp'], df['cpu_load'], label="CPU (%)")
plt.plot(df['timestamp'], df['ram_usage'], label="RAM (MB)")
plt.title("Simulated Resource Usage Over Time")
plt.xlabel("Time (s)")
plt.ylabel("Usage")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "plot3_resource_usage.png"))
plt.close()

# Plot 4: PIR and Camera Trigger Timeline
plt.figure()
plt.plot(df['timestamp'], df['pir_triggered'].astype(int), label="PIR Triggered")
plt.plot(df['timestamp'], df['person_detected'].astype(int), label="Person Detected")
plt.title("Trigger Timeline")
plt.xlabel("Time (s)")
plt.ylabel("Status (0/1)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "plot4_trigger_timeline.png"))
plt.close()


# === Print Summary ===
print("\n=== Evaluation Summary ===")
print(f"Precision      : {precision:.2f}")
print(f"Recall         : {recall:.2f}")
print(f"Accuracy       : {accuracy:.2f}")
print(f"Avg. Latency   : {avg_latency_sec:.2f} sec")
print(f"Confusion Matrix:\n{cm}")
print(f"\n[INFO] Evaluation plots saved to {PLOT_DIR}")

