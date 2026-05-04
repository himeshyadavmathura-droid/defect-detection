"""
Full pipeline for continuous defect detection on Raspberry Pi.
Captures images from camera, classifies them, and sends results to backend.
"""

import cv2
import time
import requests
from inspect_part import inspect_part

# Configuration
BACKEND_URL = "http://your-backend-url.com/api/results"  # UPDATE THIS with your actual backend URL
CAPTURE_INTERVAL = 3  # Seconds between captures
CAMERA_INDEX = 0  # Default camera device


def capture_from_camera(camera_index=0):
    """
    Capture a single frame from the camera.
    
    Args:
        camera_index: Camera device index (default 0)
        
    Returns:
        BGR frame as numpy array
        
    Raises:
        RuntimeError: If camera capture fails
    """
    # Initialize camera
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera at index {camera_index}")
    
    # Set resolution to 1280x720
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Wait for camera warmup
    time.sleep(0.5)
    
    # Capture frame
    ret, frame = cap.read()
    
    # Release camera immediately
    cap.release()
    
    if not ret or frame is None:
        raise RuntimeError("Failed to capture frame from camera")
    
    return frame



def send_to_backend(result, backend_url=BACKEND_URL):
    """
    Send classification result to backend API.
    
    Args:
        result: Classification result dictionary
        backend_url: Backend API endpoint URL
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # POST JSON result to backend
        response = requests.post(
            backend_url,
            json=result,
            timeout=5
        )
        
        # Print HTTP response status
        print(f"Backend response: HTTP {response.status_code}")
        
        # Return True on success (2xx status codes)
        if 200 <= response.status_code < 300:
            return True
        else:
            print(f"Backend returned non-success status: {response.status_code}")
            return False
            
    except requests.exceptions.Timeout:
        print("Error: Backend request timed out after 5 seconds")
        return False
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to backend")
        return False
    except Exception as e:
        print(f"Error sending to backend: {e}")
        return False



def main_loop():
    """
    Main continuous operation loop.
    Captures images, classifies them, and sends results to backend.
    Runs indefinitely until KeyboardInterrupt (Ctrl+C).
    """
    print("="*60)
    print("Defect Detection Pipeline - Starting")
    print("="*60)
    print(f"Camera index: {CAMERA_INDEX}")
    print(f"Capture interval: {CAPTURE_INTERVAL} seconds")
    print(f"Backend URL: {BACKEND_URL}")
    print("Press Ctrl+C to stop")
    print("="*60 + "\n")
    
    cycle_count = 0
    
    try:
        while True:
            cycle_count += 1
            print(f"\n--- Cycle {cycle_count} ---")
            
            try:
                # Step 1: Capture frame from camera
                print("Capturing image from camera...")
                frame = capture_from_camera(CAMERA_INDEX)
                print("Image captured successfully")
                
                # Step 2: Classify the part
                print("Running classification...")
                result = inspect_part(frame)
                
                # Step 3: Print result
                print(f"Result: {result}")
                
                # Step 4: Send to backend
                print("Sending result to backend...")
                success = send_to_backend(result)
                if success:
                    print("Result sent successfully")
                else:
                    print("Failed to send result (continuing anyway)")
                
            except Exception as e:
                # Handle any errors during the cycle
                print(f"Error in cycle {cycle_count}: {e}")
                print("Waiting 2 seconds before retry...")
                time.sleep(2)
                continue
            
            # Wait before next capture
            print(f"Waiting {CAPTURE_INTERVAL} seconds before next capture...")
            time.sleep(CAPTURE_INTERVAL)
            
    except KeyboardInterrupt:
        # Clean shutdown on Ctrl+C
        print("\n\n" + "="*60)
        print("Stopping pipeline...")
        print("="*60)
        print(f"Total cycles completed: {cycle_count}")
        print("Pipeline stopped successfully")



if __name__ == "__main__":
    main_loop()
