"""
Configuration file for multi-object generation experiment.

Contains model IDs, COCO object categories, paths, and experiment parameters.
"""

from pathlib import Path

# Model configurations
MODEL_IDS = {
    "sd15": "runwayml/stable-diffusion-v1-5",
    "sd14": "CompVis/stable-diffusion-v1-4",
}

# COCO dataset object categories (80 classes)
COCO_OBJECTS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

# File paths
CAPTIONS_TRAIN_PATH = "captions_train2017.json"
CAPTIONS_VAL_PATH = "captions_val2017.json"
IMG_DIR = Path("generated_images")
VIS_DIR = Path("visualizations")
RESULTS_CSV = "multiobject_results.csv"

# YOLO model
YOLO_MODEL_PATH = "yolov8n.pt"

# Experiment parameters
NUM_PROMPTS = 100  # Number of prompt pairs to use
NUM_SEEDS = 5      # Number of random seeds per prompt
INFERENCE_STEPS = 30  # Number of diffusion steps
DETECTION_CONFIDENCE = 0.25  # YOLO detection confidence threshold
