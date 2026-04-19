"""
Data processing functions for loading and filtering COCO captions.
"""

import json
import re


def load_coco_captions(train_path, val_path):
    """
    Load COCO captions from training and validation JSON files.
    
    Args:
        train_path (str): Path to training captions JSON file
        val_path (str): Path to validation captions JSON file
        
    Returns:
        list: Combined list of lowercase captions from both datasets
    """
    with open(train_path, "r") as f:
        coco_data_train = json.load(f)
    
    with open(val_path, "r") as f:
        coco_data_val = json.load(f)
    
    # Extract and lowercase all captions
    captions = [ann["caption"].lower() for ann in coco_data_train["annotations"]]
    captions += [ann["caption"].lower() for ann in coco_data_val["annotations"]]
    
    return captions


def extract_two_object_captions(captions, coco_objects):
    """
    Extract captions containing exactly two COCO objects connected by 'and'.
    
    Filters captions to find those with exactly two distinct COCO objects
    mentioned in an "X and Y" pattern.
    
    Args:
        captions (list): List of caption strings
        coco_objects (list): List of valid COCO object category names
        
    Returns:
        list: List of tuples (caption, obj1, obj2) for valid two-object captions
    """
    pairs = []
    
    for cap in captions:
        # Skip captions without 'and'
        if " and " not in cap:
            continue
        
        # Find which COCO objects appear in this caption
        objs = [obj for obj in coco_objects if obj in cap]
        
        # Only keep captions with exactly 2 objects
        if len(objs) == 2:
            # Check if objects are connected by 'and' pattern
            pattern = rf"{objs[0]}.* and .*{objs[1]}|{objs[1]}.* and .*{objs[0]}"
            if re.search(pattern, cap):
                pairs.append((cap, objs[0], objs[1]))
    
    return pairs


def create_prompts(caption_pairs, num_prompts):
    """
    Create structured prompt dictionaries from caption pairs.
    
    Args:
        caption_pairs (list): List of (caption, obj1, obj2) tuples
        num_prompts (int): Maximum number of prompts to create
        
    Returns:
        list: List of prompt dictionaries with keys:
            - 'caption_prompt': original COCO caption
            - 'simple_prompt': simplified prompt format
            - 'obj1': first object
            - 'obj2': second object
    """
    prompts = []
    
    for cap, o1, o2 in caption_pairs[:num_prompts]:
        prompts.append({
            "caption_prompt": cap,
            "simple_prompt": f"a photo of {o1} and {o2}",
            "obj1": o1,
            "obj2": o2,
        })
    
    return prompts
