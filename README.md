# Traffic Object Detection and Counting

This project provides tools for training, evaluating, and deploying YOLO-based object detection models for traffic analysis. It includes scripts for dataset preparation, model training, and traffic counting.

## Project Structure
- `main.py` — Main entry point for running detection or counting tasks.
- `train.py` — Script for training YOLO models.
- `traffic_counter.py` — Counts detected objects in video streams.
- `extract_frames.py` — Extracts frames from videos for dataset creation.
- `split_dataset.py` — Splits data into train/val/test sets.
- `data.yaml` — Dataset configuration for YOLO training.
- `yolov8n.pt`, `best1.pt`, `best2.pt` — Pretrained and best model weights.
- `dataset/` — Contains images and labels for training, validation, and testing.
- `runs/` — YOLO training and detection results.
- `traffic_ai/` — Model training logs and weights.
- `test/` — Test images and labels.
- `vid_test/` — Video files for testing.

## Quick Start
1. **Prepare Dataset:**
   - Place images and labels in the `dataset/` directory.
   - Update `data.yaml` as needed.
2. **Train Model:**
   - Run `python train.py` to start training.
3. **Run Detection/Counting:**
   - Use `main.py` or `traffic_counter.py` for inference and counting.

## Requirements
- Python 3.8+
- PyTorch
- Ultralytics YOLOv8
- OpenCV

Install dependencies:
```
pip install -r requirements.txt
```

## Notes
- See `README.dataset.txt` and `README.roboflow.txt` for dataset details.
- Adjust paths and parameters in scripts as needed for your environment.
