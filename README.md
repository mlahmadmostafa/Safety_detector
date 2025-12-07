# Safety Detector - Construction PPE Detection

A computer vision system for detecting Personal Protective Equipment (PPE) in construction environments using YOLO11 object detection.

## Overview

This project uses Ultralytics YOLO11 to detect and classify construction safety equipment on workers, helping improve workplace safety compliance and monitoring. The system can identify various PPE items and detect when workers are missing required safety equipment.

## Detected Classes

The model can detect the following 11 classes:

| Class ID | Class Name | Description |
|----------|------------|-------------|
| 0 | helmet | Safety helmet/hard hat |
| 1 | gloves | Safety gloves |
| 2 | vest | Safety vest/high-visibility vest |
| 3 | boots | Safety boots |
| 4 | goggles | Safety goggles/glasses |
| 5 | none | No PPE detected |
| 6 | Person | Person detection |
| 7 | no_helmet | Person without helmet |
| 8 | no_goggle | Person without goggles |
| 9 | no_gloves | Person without gloves |
| 10 | no_boots | Person without boots |

## Project Structure

```
Safety_detector/
├── models/
│   └── best.onnx           # Trained YOLO11 model (ONNX format)
├── notebooks/
│   ├── training.ipynb      # Model training notebook
│   └── inference.ipynb     # Inference and testing notebook
├── resources/              # Test images and resources
├── runs/                   # Training and inference output
└── src/                    # Source code (if applicable)
```

## Requirements

Install the required dependencies:

```bash
pip install ultralytics
pip install onnxruntime
pip install opencv-python
pip install numpy
```

Or using uv:

```bash
uv pip install ultralytics onnxruntime opencv-python numpy
```

## Usage

### Using Ultralytics YOLO (Recommended)

```python
from ultralytics import YOLO

# Load the trained model
model = YOLO("models/best.onnx")

# Run inference on a single image
results = model("path/to/image.jpg", save=True, conf=0.5)

# Run inference on a directory
results = model("resources/", save=True, conf=0.5)
```

### Using ONNX Runtime (Manual)

For more control over the inference pipeline:

```python
import onnxruntime as ort
import cv2
import numpy as np

# Load model
session = ort.InferenceSession("models/best.onnx", providers=["CPUExecutionProvider"])

# Load and preprocess image
img = cv2.imread("path/to/image.jpg")
# ... (see notebooks/inference.ipynb for full preprocessing code)

# Run inference
outputs = session.run(None, {input_name: input_tensor})

# Postprocess results
# ... (see notebooks/inference.ipynb for full postprocessing code)
```

## Training

The model was trained on the [Construction-PPE dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/) using YOLO11n (nano variant).

### Dataset Statistics

- **Training set**: 1,132 images
- **Validation set**: 143 images
- **Test set**: 141 images

### Training the Model

See `notebooks/training.ipynb` for the complete training pipeline:

```python
from ultralytics import YOLO

# Load pretrained model
model = YOLO("yolo11n.pt")

# Train the model
results = model.train(
    data="construction-ppe.yaml",
    epochs=100,  # Adjust as needed
    imgsz=640
)
```

## Model Performance

The trained model achieves the following metrics on the validation set:

- **Overall mAP50**: 0.473
- **Overall mAP50-95**: 0.231

### Per-Class Performance

| Class | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| helmet | 0.783 | 0.771 | 0.715 | 0.362 |
| gloves | 0.728 | 0.647 | 0.696 | 0.292 |
| vest | 0.697 | 0.807 | 0.807 | 0.449 |
| boots | 0.772 | 0.627 | 0.710 | 0.415 |
| goggles | 0.699 | 0.617 | 0.668 | 0.320 |
| Person | 0.791 | 0.857 | 0.862 | 0.474 |

## Applications

- **Real-time Safety Monitoring**: Monitor construction sites for PPE compliance
- **Automated Compliance Checking**: Verify workers are wearing required safety equipment
- **Safety Analytics**: Generate reports on PPE usage and compliance rates
- **Drone/Robot Inspections**: Integrate with autonomous systems for site monitoring
- **Training & Education**: Use for safety training demonstrations

## Export Formats

The model can be exported to various formats for different deployment scenarios:

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")

# Export to ONNX (already done)
model.export(format="onnx")

# Export to TensorRT for GPU acceleration
model.export(format="engine")

# Export to TensorFlow Lite for mobile
model.export(format="tflite")
```

## License

This project uses the Construction-PPE dataset which is licensed under AGPL-3.0.

## Citation

If you use this project or the Construction-PPE dataset, please cite:

```bibtex
@dataset{Dalvi_Construction_PPE_Dataset_2025,
    author = {Mrunmayee Dalvi and Niyati Singh and Sahil Bhingarde and Ketaki Chalke},
    title = {Construction-PPE: Personal Protective Equipment Detection Dataset},
    month = {January},
    year = {2025},
    version = {1.0.0},
    license = {AGPL-3.0},
    url = {https://docs.ultralytics.com/datasets/detect/construction-ppe/},
    publisher = {Ultralytics}
}
```

## Resources

- [Ultralytics YOLO11 Documentation](https://docs.ultralytics.com/)
- [Construction-PPE Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/)
- [YOLO11 GitHub Repository](https://github.com/ultralytics/ultralytics)

## Acknowledgments

- Built with [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- Dataset provided by Ultralytics
- Based on the Construction-PPE detection dataset
