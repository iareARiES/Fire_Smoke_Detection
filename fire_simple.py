#!/usr/bin/env python3
"""
Simple Fire Detection for Raspberry Pi
Optimized for detecting only fire and smoke classes
"""

import cv2
import os
import sys
import time
import numpy as np
from ultralytics import YOLO

# Pi Camera imports
try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
except ImportError:
    PICAMERA_AVAILABLE = False
    print("⚠️ picamera2 not available. Install: sudo apt update && sudo apt install -y python3-picamera2")

def setup_camera(width=640, height=640):
    """Setup Pi Camera for fire detection"""
    if not PICAMERA_AVAILABLE:
        return None
    
    try:
        picam2 = Picamera2()
        config = picam2.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"AeEnable": True, "AwbEnable": True}
        )
        picam2.configure(config)
        picam2.start()
        print(f"🔥 Fire Detection Camera: {width}x{height}")
        return picam2
    except Exception as e:
        print(f"❌ Camera error: {e}")
        return None

def draw_fire_info(frame, results, fps):
    """Draw fire detection info on frame"""
    # Draw FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Count fire and smoke detections
    fire_count = 0
    smoke_count = 0
    
    if results[0].boxes is not None:
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            if class_id == 0:  # fire
                fire_count += 1
            elif class_id == 1:  # smoke
                smoke_count += 1
    
    # Draw detection counts
    cv2.putText(frame, f"Fire: {fire_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, f"Smoke: {smoke_count}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
    
    return frame

def main():
    """Main fire detection loop"""
    # Load model
    model_path = "Fire_Event_best.onnx"
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    print("🔥 Loading fire detection model...")
    model = YOLO(model_path)
    print("✅ Model loaded successfully")
    
    # Setup camera
    camera = setup_camera()
    if camera is None:
        print("❌ Camera not available")
        return
    
    # Performance monitoring
    fps_history = []
    last_time = time.time()
    
    print("🔥 Fire Detection Started!")
    print("Controls: q/ESC quit | s save frame")
    
    try:
        frame_count = 0
        
        while True:
            # Capture frame
            frame_rgb = camera.capture_array()
            
            # Run inference
            start_time = time.time()
            results = model.predict(
                source=frame_rgb,
                conf=0.5,
                verbose=False,
                device='cpu'
            )
            inference_time = time.time() - start_time
            
            # Get annotated frame
            annotated_frame = results[0].plot()
            
            # Calculate FPS
            current_time = time.time()
            fps = 1.0 / (current_time - last_time)
            fps_history.append(fps)
            if len(fps_history) > 30:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)
            last_time = current_time
            
            # Draw info
            annotated_frame = draw_fire_info(annotated_frame, results, avg_fps)
            
            # Display
            cv2.imshow('Fire Detection', annotated_frame)
            
            frame_count += 1
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                save_path = f"fire_frame_{frame_count:06d}.jpg"
                cv2.imwrite(save_path, annotated_frame)
                print(f"💾 Saved: {save_path}")
    
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    
    finally:
        # Cleanup
        camera.stop()
        camera.close()
        cv2.destroyAllWindows()
        
        print(f"🔥 Fire Detection Complete!")
        print(f"📊 Final Stats:")
        print(f"   - Average FPS: {avg_fps:.1f}")
        print(f"   - Total Frames: {frame_count}")

if __name__ == "__main__":
    main()
