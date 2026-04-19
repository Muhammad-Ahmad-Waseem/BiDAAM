#!/usr/bin/env python3
"""
COCO Caption Filtering Script

Filters COCO dataset captions based on object count criteria and exact word matching.
Saves filtered captions to a JSON file with naming convention: coco_captions_i_j_n.json

Usage:
    python filter_coco_captions.py --min-objects 2 --max-objects 4 --num-captions 10
"""

import json
import re
import argparse
import random
from pathlib import Path
from typing import List, Dict, Set
from collections import defaultdict

# COCO object categories (80 classes)
COCO_OBJECTS = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def find_objects_in_caption(caption: str, objects: List[str]) -> Set[str]:
    """
    Find all COCO objects that appear as complete words in the caption.
    
    Args:
        caption: The caption text to search
        objects: List of object names to look for
        
    Returns:
        Set of object names found in the caption (as complete words only)
    """
    caption_lower = caption.lower()
    found_objects = set()
    
    for obj in objects:
        # Use word boundary regex to match complete words only
        # This ensures "dog" won't match "dogs" or "doghouse"
        pattern = r'\b' + re.escape(obj) + r'\b'
        if re.search(pattern, caption_lower):
            found_objects.add(obj)
    
    return found_objects


def filter_captions(
    captions_file: str,
    min_objects: int,
    max_objects: int,
    num_captions: int,
    seed: int = 42
) -> List[Dict]:
    """
    Filter COCO captions based on object count criteria with random sampling and even distribution.
    
    Args:
        captions_file: Path to COCO captions JSON file
        min_objects: Minimum number of objects required (i)
        max_objects: Maximum number of objects allowed (j)
        num_captions: Number of captions to return (n)
        seed: Random seed for reproducibility
        
    Returns:
        List of filtered caption dictionaries, evenly distributed across object counts
    """
    print(f"Loading captions from {captions_file}...")
    with open(captions_file, 'r') as f:
        data = json.load(f)
    
    annotations = data['annotations']
    total_captions = len(annotations)
    print(f"Total captions in dataset: {total_captions:,}")
    print(f"Filtering criteria: {min_objects} <= objects <= {max_objects}")
    print(f"Target: {num_captions} captions")
    print(f"Random seed: {seed}\n")
    
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Shuffle annotations for random sampling
    shuffled_annotations = annotations.copy()
    random.shuffle(shuffled_annotations)
    
    # Calculate target captions per object count for even distribution
    object_counts_range = list(range(min_objects, max_objects + 1))
    num_object_counts = len(object_counts_range)
    target_per_count = num_captions // num_object_counts
    remaining = num_captions % num_object_counts
    
    # Initialize target distribution
    target_distribution = {count: target_per_count for count in object_counts_range}
    
    # Distribute remaining captions evenly
    for i in range(remaining):
        target_distribution[object_counts_range[i]] += 1
    
    print("Target distribution:")
    for obj_count in object_counts_range:
        print(f"  {obj_count} objects: {target_distribution[obj_count]} captions")
    print()
    
    # Dictionary to store captions by object count
    captions_by_count = defaultdict(list)
    
    # Process annotations randomly
    processed = 0
    total_found = 0
    
    for annotation in shuffled_annotations:
        processed += 1
        
        # Show progress every 10,000 captions
        if processed % 10000 == 0:
            print(f"Processed: {processed:,}/{total_captions:,} | Found: {total_found}/{num_captions}")
        
        caption_text = annotation['caption']
        
        # Find all objects in this caption
        found_objects = find_objects_in_caption(caption_text, COCO_OBJECTS)
        object_count = len(found_objects)
        
        # Check if caption meets criteria and we still need captions for this count
        if min_objects <= object_count <= max_objects:
            if len(captions_by_count[object_count]) < target_distribution[object_count]:
                captions_by_count[object_count].append({
                    'caption': caption_text,
                    'image_id': annotation['image_id'],
                    'caption_id': annotation['id'],
                    'objects_found': sorted(list(found_objects)),
                    'object_count': object_count
                })
                total_found += 1
                
                # Stop if we've found enough captions
                if total_found >= num_captions:
                    break
    
    # Check if we couldn't fill all object counts
    unfulfilled_counts = []
    for obj_count in object_counts_range:
        actual = len(captions_by_count[obj_count])
        target = target_distribution[obj_count]
        if actual < target:
            unfulfilled_counts.append((obj_count, target - actual))
    
    # If some counts couldn't be filled, redistribute remaining slots
    if unfulfilled_counts and total_found < num_captions:
        print("\nRedistributing unfulfilled slots...")
        remaining_needed = num_captions - total_found
        
        # Continue processing to fill remaining slots
        for annotation in shuffled_annotations[processed:]:
            processed += 1
            
            if processed % 10000 == 0:
                print(f"Processed: {processed:,}/{total_captions:,} | Found: {total_found}/{num_captions}")
            
            caption_text = annotation['caption']
            found_objects = find_objects_in_caption(caption_text, COCO_OBJECTS)
            object_count = len(found_objects)
            
            # Add to any object count that has room (not fully fulfilled)
            if min_objects <= object_count <= max_objects:
                if len(captions_by_count[object_count]) < target_distribution[object_count] + 10:
                    # Allow some overflow for redistribution
                    captions_by_count[object_count].append({
                        'caption': caption_text,
                        'image_id': annotation['image_id'],
                        'caption_id': annotation['id'],
                        'objects_found': sorted(list(found_objects)),
                        'object_count': object_count
                    })
                    total_found += 1
                    
                    if total_found >= num_captions:
                        break
    
    # Combine all captions and limit to requested number
    all_captions = []
    print("\nActual distribution:")
    for obj_count in object_counts_range:
        count_captions = captions_by_count[obj_count]
        print(f"  {obj_count} objects: {len(count_captions)} captions")
        all_captions.extend(count_captions)
    
    # Shuffle final results for variety
    random.shuffle(all_captions)
    
    print(f"\nFinal results: Found {len(all_captions)} captions")
    return all_captions[:num_captions]


def save_results(
    filtered_captions: List[Dict],
    min_objects: int,
    max_objects: int,
    num_captions: int,
    output_dir: str = '.'
) -> str:
    """
    Save filtered captions to a JSON file.
    
    Args:
        filtered_captions: List of filtered caption dictionaries
        min_objects: Minimum object count (i)
        max_objects: Maximum object count (j)
        num_captions: Target number of captions (n)
        output_dir: Directory to save the output file
        
    Returns:
        Path to the saved file
    """
    output_file = f"coco_captions_{min_objects}_{max_objects}_{num_captions}.json"
    output_path = Path(output_dir) / output_file
    
    output_data = {
        'metadata': {
            'min_objects': min_objects,
            'max_objects': max_objects,
            'requested_captions': num_captions,
            'actual_captions': len(filtered_captions),
            'coco_objects': COCO_OBJECTS
        },
        'captions': filtered_captions
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    return str(output_path)


def main():
    parser = argparse.ArgumentParser(
        description='Filter COCO captions based on object count criteria'
    )
    parser.add_argument(
        '--min-objects', '-i',
        type=int,
        required=True,
        help='Minimum number of objects required in caption'
    )
    parser.add_argument(
        '--max-objects', '-j',
        type=int,
        required=True,
        help='Maximum number of objects allowed in caption'
    )
    parser.add_argument(
        '--num-captions', '-n',
        type=int,
        required=True,
        help='Number of captions to collect'
    )
    parser.add_argument(
        '--input-file',
        type=str,
        default='captions_train2017.json',
        help='Path to COCO captions JSON file (default: captions_train2017.json)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='.',
        help='Directory to save output file (default: current directory)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.min_objects < 0:
        parser.error("--min-objects must be non-negative")
    if args.max_objects < args.min_objects:
        parser.error("--max-objects must be >= --min-objects")
    if args.num_captions <= 0:
        parser.error("--num-captions must be positive")
    
    # Check if input file exists
    if not Path(args.input_file).exists():
        parser.error(f"Input file not found: {args.input_file}")
    
    print("="*60)
    print("COCO Caption Filtering Script")
    print("="*60)
    
    # Filter captions
    filtered_captions = filter_captions(
        args.input_file,
        args.min_objects,
        args.max_objects,
        args.num_captions,
        args.seed
    )
    
    # Save results
    if filtered_captions:
        save_results(
            filtered_captions,
            args.min_objects,
            args.max_objects,
            args.num_captions,
            args.output_dir
        )
        
        # Show sample results
        print("\n" + "="*60)
        print("Sample Results (first 3 captions):")
        print("="*60)
        for i, cap in enumerate(filtered_captions[:3], 1):
            print(f"\n{i}. Caption: {cap['caption']}")
            print(f"   Objects ({cap['object_count']}): {', '.join(cap['objects_found'])}")
    else:
        print("\nNo captions found matching the criteria.")
        print("Try adjusting your min/max object count parameters.")


if __name__ == '__main__':
    main()
