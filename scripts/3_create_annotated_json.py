#!/usr/bin/env python3
"""
Create Annotated JSON from CSV Bounding Boxes

Processes CSV file containing bounding box annotations and creates a JSON file
combining captions, image paths, and bounding box data.
"""

import json
import csv
from pathlib import Path
from collections import defaultdict


def load_captions_json(json_file):
    """Load captions from JSON file and create caption_id lookup."""
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Create dictionary mapping caption_id to caption data
    caption_lookup = {}
    for cap in data['captions']:
        caption_lookup[cap['caption_id']] = cap
    
    return caption_lookup


def process_csv_annotations(csv_file, caption_lookup, base_dir):
    """
    Process CSV file and create annotated data structure.
    
    Args:
        csv_file: Path to CSV file with annotations
        caption_lookup: Dictionary mapping caption_id to caption data
        base_dir: Base directory containing images
        
    Returns:
        List of annotated image dictionaries
    """
    # Group annotations by image/caption_id
    annotations_by_image = defaultdict(list)
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Extract caption_id from image_name (e.g., "822221.png" -> 822221)
            image_name = row['image_name']
            caption_id = int(Path(image_name).stem)
            
            # Convert bbox_x, bbox_y, bbox_width, bbox_height to x_min, x_max, y_min, y_max
            bbox_x = float(row['bbox_x'])
            bbox_y = float(row['bbox_y'])
            bbox_width = float(row['bbox_width'])
            bbox_height = float(row['bbox_height'])
            
            # Create bounding box entry
            bbox_entry = {
                'bounding_box': {
                    'x_min': bbox_x,
                    'x_max': bbox_x + bbox_width,
                    'y_min': bbox_y,
                    'y_max': bbox_y + bbox_height
                },
                'key_token': row['label_name']
            }
            
            annotations_by_image[caption_id].append(bbox_entry)
    
    # Create final annotated data
    annotated_data = []
    
    for caption_id, bbox_list in sorted(annotations_by_image.items()):
        # Get caption data
        caption_data = caption_lookup.get(caption_id)
        
        if caption_data is None:
            print(f"Warning: Caption ID {caption_id} not found in JSON file")
            continue
        
        # Construct full image path
        image_path = str(Path(base_dir) / f"{caption_id}.png")
        
        # Create annotated entry
        entry = {
            'caption_id': caption_id,
            'caption': caption_data['caption'],
            'image_path': image_path,
            'annotations': bbox_list
        }
        
        annotated_data.append(entry)
    
    return annotated_data


def main():
    model_name = 'sdl3-5'
    dataset_name = 'coco_captions_2_3_100'
    seed = 42
    base_dir = '/home/csgrad/mwaseem/CSE555-IPR/rdaam/data'

    # Configuration
    json_file = f'{base_dir}/jsons/{dataset_name}.json'
    csv_file = f'{base_dir}/labels/{model_name}/{dataset_name}/{seed}/labels.csv'
    image_base_dir = f'{base_dir}/generated_images/{model_name}/{dataset_name}/{seed}'
    
    # Output file name (append _annotated)
    output_file = f"{dataset_name}_annotated_{model_name}.json"
    output_path = f'{base_dir}/jsons/{output_file}'
    
    print("="*60)
    print("Creating Annotated JSON from CSV Bounding Boxes")
    print("="*60)
    print(f"Input JSON: {json_file}")
    print(f"Input CSV: {csv_file}")
    print(f"Output JSON: {output_path}\n")
    
    # Load captions
    print("Loading captions from JSON...")
    caption_lookup = load_captions_json(json_file)
    print(f"Loaded {len(caption_lookup)} captions\n")
    
    # Process CSV annotations
    print("Processing CSV annotations...")
    annotated_data = process_csv_annotations(csv_file, caption_lookup, image_base_dir)
    print(f"Processed {len(annotated_data)} annotated images\n")
    
    # Save annotated JSON
    output_data = {
        'metadata': {
            'source_json': json_file,
            'source_csv': csv_file,
            'total_images': len(annotated_data),
            'total_annotations': sum(len(img['annotations']) for img in annotated_data)
        },
        'annotated_images': annotated_data
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"✓ Saved annotated JSON to: {output_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"Total annotated images: {len(annotated_data)}")
    print(f"Total bounding boxes: {output_data['metadata']['total_annotations']}")
    
    # Show sample
    if annotated_data:
        print("\nSample entry (first image):")
        sample = annotated_data[0]
        print(f"  Caption ID: {sample['caption_id']}")
        print(f"  Caption: {sample['caption']}")
        print(f"  Image path: {sample['image_path']}")
        print(f"  Number of annotations: {len(sample['annotations'])}")
        if sample['annotations']:
            print(f"  First annotation:")
            ann = sample['annotations'][0]
            print(f"    Key token: {ann['key_token']}")
            print(f"    Bounding box: {ann['bounding_box']}")


if __name__ == '__main__':
    main()
