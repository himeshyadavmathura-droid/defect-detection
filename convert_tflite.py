"""
Convert trained Keras model to TensorFlow Lite format with float16 quantization.
This script runs on PC/laptop after training is complete.
"""

import os
import tensorflow as tf


def convert_to_tflite(model_path, output_path):
    """
    Convert Keras model to TFLite format with float16 quantization.
    
    Args:
        model_path: Path to the saved Keras model (.h5 file)
        output_path: Path to save the TFLite model (.tflite file)
    """
    print(f"Loading model from {model_path}...")
    
    # Load the Keras model
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully")
    
    # Convert to TFLite with float16 quantization
    print("Converting to TFLite with float16 quantization...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    
    tflite_model = converter.convert()
    
    # Save the TFLite model
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    # Get file size in KB
    file_size_kb = os.path.getsize(output_path) / 1024
    
    print(f"\nConversion complete!")
    print(f"TFLite model saved to: {output_path}")
    print(f"File size: {file_size_kb:.2f} KB")
    
    return file_size_kb


if __name__ == "__main__":
    # Configuration
    MODEL_PATH = 'model/defect_model.h5'
    OUTPUT_PATH = 'model/defect_model.tflite'
    
    print("="*60)
    print("TFLite Model Conversion")
    print("="*60)
    
    # Convert model
    convert_to_tflite(MODEL_PATH, OUTPUT_PATH)
    
    print("\nThe TFLite model is ready for deployment on Raspberry Pi!")
