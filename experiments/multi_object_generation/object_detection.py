"""
Object detection functions using YOLO.
"""

from ultralytics import YOLO


def load_yolo_model(model_path):
    """
    Load a YOLO object detection model.
    
    Args:
        model_path (str): Path to YOLO model weights file
        
    Returns:
        tuple: (yolo_model, class_names_dict)
    """
    yolo = YOLO(model_path)
    yolo_names = yolo.model.names
    return yolo, yolo_names


def detect_objects(yolo_model, yolo_names, img, conf=0.25):
    """
    Detect objects in an image using YOLO.
    
    Args:
        yolo_model: YOLO model instance
        yolo_names (dict): Mapping from class ID to class name
        img: PIL Image or numpy array
        conf (float): Confidence threshold for detections (0-1)
        
    Returns:
        list: List of detection dictionaries with keys:
            - 'name': object class name
            - 'conf': confidence score
            - 'bbox': bounding box as (x1, y1, x2, y2)
    """
    results = yolo_model.predict(img, conf=conf, verbose=False)
    detections = []
    
    if results:
        for b in results[0].boxes:
            cls = int(b.cls)
            name = yolo_names[cls]
            confidence = float(b.conf)
            x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
            
            detections.append({
                "name": name,
                "conf": confidence,
                "bbox": (x1, y1, x2, y2)
            })
    
    return detections
