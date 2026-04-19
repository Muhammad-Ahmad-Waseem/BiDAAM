"""
Utility functions for bounding box calculations and object matching.
"""


def bbox_iou(b1, b2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    IoU measures the overlap between two bounding boxes, ranging from 0 (no overlap)
    to 1 (perfect overlap). Used to quantify object entanglement.
    
    Args:
        b1 (tuple): First bounding box as (x1, y1, x2, y2)
        b2 (tuple): Second bounding box as (x1, y1, x2, y2)
        
    Returns:
        float: IoU score between 0 and 1
    """
    x1, y1, x2, y2 = b1
    x1p, y1p, x2p, y2p = b2
    
    # Calculate intersection coordinates
    inter_x1, inter_y1 = max(x1, x1p), max(y1, y1p)
    inter_x2, inter_y2 = min(x2, x2p), min(y2, y2p)
    
    # Calculate intersection area
    iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = iw * ih
    
    # Calculate areas of both boxes
    area1 = max(0, x2 - x1) * max(0, y2 - y1)
    area2 = max(0, x2p - x1p) * max(0, y2p - y1p)
    
    # Calculate union area
    union = area1 + area2 - inter_area
    
    return inter_area / union if union > 0 else 0


def match_object(detections, target_obj):
    """
    Find the best detection matching the target object name.
    
    Matches based on substring matching (case-insensitive) and selects the
    detection with highest confidence if multiple matches exist.
    
    Args:
        detections (list): List of detection dictionaries with keys:
            - 'name': object class name
            - 'conf': confidence score
            - 'bbox': bounding box coordinates
        target_obj (str): Target object name to match
        
    Returns:
        dict or None: Best matching detection, or None if no match found
    """
    obj_lower = target_obj.lower()
    best_match = None
    best_conf = 0
    
    for det in detections:
        # Check if target object name is substring of detected object name
        if obj_lower in det["name"].lower():
            if det["conf"] > best_conf:
                best_match = det
                best_conf = det["conf"]
    
    return best_match
