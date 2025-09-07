import cv2
import time
import numpy as np
import pandas as pd
from ultralytics import YOLO
from datetime import datetime

# Constants
MAX_GREEN_TIME = 60
MIN_GREEN_TIME = 5
BASE_GREEN_TIME = 2
IMG_SIZE = (640, 480)

# Load model
model = YOLO('yolov8n.pt')

# Video paths
video_paths = [
    r"C:\\Users\\yogya\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\yolov5\\CarDetection.mp4",
    r"C:\\Users\\yogya\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\yolov5\\los_angeles.mp4",
    r"C:\\Users\\yogya\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\yolov5\\PXL_20240314_1842413262.mp4",
    r"C:\\Users\\yogya\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\yolov5\\Test Video.mp4"
]

# Video captures
caps = [cv2.VideoCapture(path) for path in video_paths]
for i, cap in enumerate(caps):
    if not cap.isOpened():
        print(f"Error opening video {video_paths[i]}")

# Signal logic
vehicle_counts = [0] * len(video_paths)
vehicles_passed = [0] * len(video_paths)
previous_counts = [0] * len(video_paths)
signal_states = [0] * len(video_paths)
lane_order = [0, 1, 2, 3]
current_lane_index = 0
last_switch_time = time.time()
initial_green_time = MIN_GREEN_TIME
signal_states[lane_order[current_lane_index]] = 1

# FPS tracking
prev_times = [time.time()] * len(video_paths)
fps_values = [0.0] * len(video_paths)

# Log data
traffic_log = []

def process_frame(frame, video_index):
    global prev_times, fps_values

    # FPS Calculation
    current_time = time.time()
    fps_values[video_index] = 1 / (current_time - prev_times[video_index] + 1e-6)
    prev_times[video_index] = current_time

    results = model(frame, verbose=False)[0]
    count = 0
    for box in results.boxes:
        cls_id = int(box.cls)
        if cls_id in [2, 3, 5, 7]:  # Vehicle classes
            count += 1
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            label = f'{model.names[cls_id]} {conf:.2f}'
            cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (255, 0, 0), 2)
            cv2.putText(frame, label, (xyxy[0], xyxy[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    vehicle_counts[video_index] = count
    cv2.putText(frame, f'Vehicles: {count}', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (126, 255, 0), 3)

    # FPS Display
    cv2.putText(frame, f'FPS: {2*fps_values[video_index]:.2f}', (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    # Signal indicator
    signal_color = (0, 255, 0) if signal_states[video_index] == 1 else (0, 0, 255)
    cv2.circle(frame, (frame.shape[1] - 50, 50), 35, signal_color, -1)

    # Countdown timer
    remaining = max(0, int(initial_green_time - (time.time() - last_switch_time)))
    cv2.putText(frame, f'{remaining}s', (frame.shape[1] - 90, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    return frame

def update_traffic_signals():
    global current_lane_index, last_switch_time, initial_green_time

    current_lane = lane_order[current_lane_index]

    # Determine green time
    if signal_states[current_lane] == 1 and initial_green_time == MIN_GREEN_TIME:
        if vehicle_counts[current_lane] <= 3:
            initial_green_time = MIN_GREEN_TIME
        else:
            initial_green_time = min(BASE_GREEN_TIME * vehicle_counts[current_lane], MAX_GREEN_TIME)

    # Switch signal if green time elapsed
    if time.time() - last_switch_time >= initial_green_time:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for lane in range(len(video_paths)):
            passed = max(0, vehicle_counts[lane] - previous_counts[lane])
            vehicles_passed[lane] += passed
            traffic_log.append({
                "Timestamp": timestamp,
                "Lane": lane,
                "Vehicle Count": vehicle_counts[lane],
                "Signal State": "Green" if signal_states[lane] == 1 else "Red",
                "Mode": "Adaptive",
                "Green Time Duration": initial_green_time if lane == current_lane else 0,
                "Vehicles Passed": passed
            })
            previous_counts[lane] = vehicle_counts[lane]

        signal_states[current_lane] = 0
        initial_green_time = MIN_GREEN_TIME
        current_lane_index = (current_lane_index + 1) % len(lane_order)
        next_lane = lane_order[current_lane_index]
        signal_states[next_lane] = 1
        last_switch_time = time.time()

# Main loop
while True:
    frames = []
    for i, cap in enumerate(caps):
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        frame = cv2.resize(frame, IMG_SIZE)
        frames.append(process_frame(frame, i))

    update_traffic_signals()

    top = cv2.hconcat(frames[:2])
    bottom = cv2.hconcat(frames[2:])
    grid = cv2.vconcat([top, bottom])
    cv2.imshow('Adaptive Traffic Control - YOLOv8', cv2.resize(grid, (900, 700)))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Export log to Excel
df = pd.DataFrame(traffic_log)
df.to_excel("traffic_data_log.xlsx", index=False)
print("Traffic data saved to 'traffic_data_log.xlsx'.")

# Cleanup
for cap in caps:
    cap.release()
cv2.destroyAllWindows()
