# Defect Detection System

IoT-based defect detection system for robotic arm with camera module on Raspberry Pi.

## Overview

This system uses MobileNetV2 with transfer learning to classify manufactured parts as GOOD or DEFECTIVE. Training happens on PC, and inference runs locally on Raspberry Pi using TensorFlow Lite.

## Project Structure

```
defect_detection/
├── dataset/
│   ├── good/           # Place defect-free images here
│   └── defective/      # Place damaged/scratched images here
├── model/              # Model files saved here after training
├── train_model.py      # Train model on PC
├── convert_tflite.py   # Convert to TFLite on PC
├── inspect_part.py     # Core inference module (runs on Pi)
├── pipeline.py         # Full pipeline (runs on Pi)
├── test_model.py       # Validation tests
├── requirements_pc.txt # Dependencies for PC
└── requirements_pi.txt # Dependencies for Raspberry Pi
```

## Setup

### On PC (Training)

1. Install dependencies:
```bash
pip install -r requirements_pc.txt
```

2. Add your dataset images:
   - Place good images in `dataset/good/`
   - Place defective images in `dataset/defective/`

3. Train the model:
```bash
python train_model.py
```

**IMPORTANT**: Note the `class_indices` output! You'll need this for the next step.

4. Convert to TFLite:
```bash
python convert_tflite.py
```

5. Update CLASS_FLIP in `inspect_part.py`:
   - Open `inspect_part.py`
   - Find the `CLASS_FLIP` variable
   - Set it based on your training output:
     - If `class_indices` shows `{defective: 0, good: 1}` → `CLASS_FLIP = True`
     - If `class_indices` shows `{good: 0, defective: 1}` → `CLASS_FLIP = False`

6. Test the model:
```bash
python test_model.py
```

### On Raspberry Pi (Deployment)

1. Copy these files to your Raspberry Pi:
   - `inspect_part.py`
   - `pipeline.py`
   - `model/defect_model.tflite`
   - `requirements_pi.txt`

2. Install dependencies:
```bash
pip install -r requirements_pi.txt
```

3. Update backend URL in `pipeline.py`:
   - Open `pipeline.py`
   - Update `BACKEND_URL` with your actual backend API endpoint

4. Test single image classification:
```bash
python inspect_part.py path/to/test/image.jpg
```

5. Run the full pipeline:
```bash
python pipeline.py
```

Press Ctrl+C to stop the pipeline.

## Usage

### Training (PC only)

```bash
# Train model
python train_model.py

# Convert to TFLite
python convert_tflite.py

# Test model
python test_model.py
```

### Inference (Raspberry Pi)

```bash
# Test single image
python inspect_part.py dataset/good/sample.jpg

# Run continuous pipeline
python pipeline.py
```

## Output Format

The system returns JSON results in this format:

**Success:**
```json
{
  "status": "GOOD" or "DEFECTIVE",
  "confidence": 0.9876,
  "timestamp": "2024-01-15T14:30:45.123456"
}
```

**Error:**
```json
{
  "status": "ERROR",
  "confidence": 0.0,
  "timestamp": "2024-01-15T14:30:45.123456",
  "error": "Error message"
}
```

## Configuration

### inspect_part.py
- `IMG_SIZE`: Input image size (default: 224)
- `CLASS_FLIP`: Set based on training class_indices
- `MODEL_PATH`: Path to TFLite model

### pipeline.py
- `BACKEND_URL`: Backend API endpoint (UPDATE THIS!)
- `CAPTURE_INTERVAL`: Seconds between captures (default: 3)
- `CAMERA_INDEX`: Camera device index (default: 0)

### train_model.py
- `IMG_SIZE`: Training image size (default: 224x224)
- `BATCH_SIZE`: Batch size (default: 16)
- `EPOCHS`: Training epochs (default: 15)

## Troubleshooting

### Model not loading
- Ensure `model/defect_model.tflite` exists
- Check file permissions
- Verify tflite-runtime is installed

### Camera not working
- Check camera is connected
- Try different `CAMERA_INDEX` values (0, 1, 2...)
- Ensure camera permissions are set

### Wrong classifications
- Verify CLASS_FLIP is set correctly
- Check class_indices from training
- Retrain with more/better images

### Backend errors
- Verify BACKEND_URL is correct
- Check network connectivity
- Backend errors won't stop the pipeline

## Hardware Requirements

- **PC**: For training (any modern PC with Python 3)
- **Raspberry Pi**: 4GB RAM minimum (16GB recommended)
- **Camera**: Compatible with OpenCV VideoCapture
- **Storage**: ~500MB for model and dependencies

## Notes

- All inference runs locally on Raspberry Pi (no cloud dependency)
- Model is optimized with float16 quantization (~8-10 MB)
- Pipeline handles errors gracefully and continues operation
- Results are sent to backend but failures don't stop the pipeline
