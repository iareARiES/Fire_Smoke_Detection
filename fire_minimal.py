#!/usr/bin/env python3
"""
Minimal Fire Detection Script
Only 50 lines - perfect for simple fire/smoke detection
"""

import cv2
import os
import time
from ultralytics import YOLO

def main():
    # Load model
    model = YOLO("Fire_Event_best.onnx")
    print("🔥 Fire Detection Model Loaded")
    
    # For testing with webcam (replace with Pi Camera on Raspberry Pi)
    cap = cv2.VideoCapture(0)  # Use 0 for webcam, or replace with Pi Camera setup
    
    if not cap.isOpened():
        print("❌ Camera not available")
        return
    
    print("🔥 Fire Detection Started! Press 'q' to quit")
    
    fps_history = []
    last_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference
        results = model.predict(frame, conf=0.5, verbose=False, device='cpu')
        
        # Get annotated frame
        annotated = results[0].plot()
        
        # Calculate FPS
        current_time = time.time()
        fps = 1.0 / (current_time - last_time)
        fps_history.append(fps)
        if len(fps_history) > 10:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)
        last_time = current_time
        
        # Count detections
        fire_count = smoke_count = 0
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                if class_id == 0:
                    fire_count += 1
                elif class_id == 1:
                    smoke_count += 1
        
        # Draw info
        cv2.putText(annotated, f"FPS: {avg_fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated, f"Fire: {fire_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(annotated, f"Smoke: {smoke_count}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
        
        # Display
        cv2.imshow('Fire Detection', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("🔥 Fire Detection Complete!")

if __name__ == "__main__":
    main()
