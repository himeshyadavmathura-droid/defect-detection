"""
Core inference module for defect detection on Raspberry Pi.
Loads TFLite model and classifies images as GOOD or DEFECTIVE.
"""

import numpy as np
from PIL import Image
import cv2
from datetime import datetime

# Try to import tflite_runtime (for Raspberry Pi)
# Fall back to tensorflow.lite if not available (for PC testing)
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite

# Configuration
IMG_SIZE = 224

# Confidence threshold for classification
# Adjusted to 0.70 to compensate for model's bias toward predicting DEFECTIVE
# Based on empirical testing: GOOD images avg 0.62, DEFECTIVE images avg 0.86
CONFIDENCE_THRESHOLD = 0.70

# CLASS_FLIP: Set this based on class_indices output from train_model.py
# If class_indices shows {defective: 0, good: 1} → CLASS_FLIP = False (flip the score)
# If class_indices shows {good: 0, defective: 1} → CLASS_FLIP = True (use score as-is)
# This ensures the defect_score is correctly interpreted
CLASS_FLIP = False  # Confirmed: defective=0, good=1 (so we flip: 1-score)

# Model path
MODEL_PATH = 'model/defect_model.tflite'

# Global variables for model (loaded once at startup)
interpreter = None
input_index = None
output_index = None


def load_model(model_path=MODEL_PATH):
    """
    Load TFLite model once at module initialization.
    
    Args:
        model_path: Path to the TFLite model file
        
    Returns:
        interpreter: TFLite interpreter
        input_index: Input tensor index
        output_index: Output tensor index
    """
    print(f"Loading TFLite model from {model_path}...")
    
    # Load TFLite model
    interp = tflite.Interpreter(model_path=model_path)
    interp.allocate_tensors()
    
    # Get input and output tensor indices
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()
    
    input_idx = input_details[0]['index']
    output_idx = output_details[0]['index']
    
    print("Model loaded successfully")
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Output shape: {output_details[0]['shape']}")
    
    return interp, input_idx, output_idx


# Load model at module initialization (only once)
print("Initializing inference engine...")
interpreter, input_index, output_index = load_model()
print("Inference engine ready\n")



def preprocess_image(image):
    """
    Preprocess image for model inference.
    Accepts both file path (str) and OpenCV frame (numpy array).
    
    Args:
        image: Either a file path (str) or OpenCV BGR frame (numpy array)
        
    Returns:
        Preprocessed numpy array of shape (1, 224, 224, 3) with values in [0, 1]
    """
    # Handle file path input
    if isinstance(image, str):
        # Load image from file
        img = Image.open(image)
        # Convert to RGB if needed (handles grayscale, RGBA, etc.)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img = np.array(img)
    else:
        # Treat as OpenCV BGR frame (numpy array)
        img = image
        
        # Handle grayscale images (2D array)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        # Convert BGR to RGB (OpenCV uses BGR, model expects RGB)
        elif len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Handle RGBA images (4 channels)
        elif len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    
    # Resize to 224x224
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
    img = np.expand_dims(img, axis=0)
    
    return img



def run_model(preprocessed_img):
    """
    Run TFLite inference on preprocessed image.
    
    Args:
        preprocessed_img: Preprocessed numpy array of shape (1, 224, 224, 3)
        
    Returns:
        Raw sigmoid score as float in range [0, 1]
    """
    # Set input tensor
    interpreter.set_tensor(input_index, preprocessed_img)
    
    # Run inference
    interpreter.invoke()
    
    # Get output tensor
    output = interpreter.get_tensor(output_index)
    
    # Extract raw sigmoid score
    raw_score = float(output[0][0])
    
    return raw_score



def inspect_part(image):
    """
    Main classification function - classifies image as GOOD or DEFECTIVE.
    
    Args:
        image: Either a file path (str) or OpenCV BGR frame (numpy array)
        
    Returns:
        Dictionary with classification result:
        {
            "status": "GOOD" | "DEFECTIVE" | "ERROR",
            "confidence": float (0.0000 to 1.0000, 4 decimal places),
            "timestamp": ISO 8601 formatted datetime string,
            "error": error message (only present if status="ERROR")
        }
    """
    try:
        # Preprocess image
        preprocessed_img = preprocess_image(image)
        
        # Run model inference
        raw_score = run_model(preprocessed_img)
        
        # Apply CLASS_FLIP logic to get defect_score
        # CLASS_FLIP corrects for different class_indices orderings from training
        if CLASS_FLIP:
            defect_score = raw_score
        else:
            defect_score = 1.0 - raw_score
        
        # Determine status based on configurable threshold
        if defect_score >= CONFIDENCE_THRESHOLD:
            status = "DEFECTIVE"
        else:
            status = "GOOD"
        
        # Build result dictionary
        result = {
            "status": status,
            "confidence": round(defect_score, 4),  # Round to 4 decimal places
            "timestamp": datetime.now().isoformat()
        }
        
        # Print result to console
        print(f"Classification: {status} (confidence: {result['confidence']:.4f})")
        
        return result
        
    except Exception as e:
        # Handle errors gracefully
        error_result = {
            "status": "ERROR",
            "confidence": 0.0,
            "timestamp": datetime.now().isoformat(),
            "error": str(e)
        }
        
        print(f"Error during classification: {e}")
        
        return error_result



if __name__ == "__main__":
    import sys
    import json
    
    # Command-line interface for testing
    if len(sys.argv) < 2:
        print("Usage: python inspect_part.py <image_path>")
        print("Example: python inspect_part.py dataset/good/sample.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    print(f"Testing classification on: {image_path}\n")
    
    # Run classification
    result = inspect_part(image_path)
    
    # Print JSON result
    print("\nJSON Result:")
    print(json.dumps(result, indent=2))
