# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import json
import os

import torch
from PIL import Image
from sam3.model.box_ops import box_xyxy_to_xywh
from sam3.train.masks_ops import rle_encode

from .helpers.mask_overlap_removal import remove_overlapping_masks
from .viz import visualize


def sam3_inference_with_points(processor, image_path, point_coords, point_labels=None):
    """
    Run SAM 3 image inference with point prompts and format the outputs
    
    Args:
        processor: SAM3 processor instance
        image_path: Path to the image
        point_coords: List of point coordinates [[x1, y1], [x2, y2], ...]
                     normalized in [0, 1] range
        point_labels: List of point labels [1, 1, ...] where 1=foreground, 0=background
                     If None, all points are treated as foreground
    
    Returns:
        dict: Outputs containing boxes, masks, and scores
    """
    image = Image.open(image_path)
    orig_img_w, orig_img_h = image.size
    
    # Default all points to foreground if not specified
    if point_labels is None:
        point_labels = [1] * len(point_coords)
    
    # Validate inputs
    if len(point_coords) != len(point_labels):
        raise ValueError("point_coords and point_labels must have the same length")
    
    # Set image
    inference_state = processor.set_image(image)
    
    # Convert points to small boxes (point ± delta)
    # Using a small delta to create a box around each point
    delta = 0.02  # 2% of image size
    
    for (x_norm, y_norm), label in zip(point_coords, point_labels):
        # Ensure coordinates are in valid range
        x_norm = max(0, min(1, x_norm))
        y_norm = max(0, min(1, y_norm))
        
        # Create a small box around the point [center_x, center_y, width, height]
        box = [x_norm, y_norm, delta, delta]
        
        # Add geometric prompt (box)
        # label: True for positive (foreground), False for negative (background)
        inference_state = processor.add_geometric_prompt(
            box=box,
            label=bool(label),
            state=inference_state
        )
    
    # Format and assemble outputs
    pred_boxes_xyxy = torch.stack(
        [
            inference_state["boxes"][:, 0] / orig_img_w,
            inference_state["boxes"][:, 1] / orig_img_h,
            inference_state["boxes"][:, 2] / orig_img_w,
            inference_state["boxes"][:, 3] / orig_img_h,
        ],
        dim=-1,
    )  # normalized in range [0, 1]
    
    pred_boxes_xywh = box_xyxy_to_xywh(pred_boxes_xyxy).tolist()
    pred_masks = rle_encode(inference_state["masks"].squeeze(1))
    pred_masks = [m["counts"] for m in pred_masks]
    
    outputs = {
        "orig_img_h": orig_img_h,
        "orig_img_w": orig_img_w,
        "pred_boxes": pred_boxes_xywh,
        "pred_masks": pred_masks,
        "pred_scores": inference_state["scores"].tolist(),
    }
    
    return outputs


def call_sam_point_service(
    sam3_processor,
    image_path: str,
    point_coords: list,
    point_labels: list = None,
    output_folder_path: str = "sam3_output",
):
    """
    Loads an image, performs segmentation with point prompts,
    saves the results, and renders the visualization.
    
    Args:
        sam3_processor: SAM3 processor instance
        image_path: Path to the input image
        point_coords: List of point coordinates [[x, y], ...]
        point_labels: List of point labels [1, 1, ...] (optional)
        output_folder_path: Directory to save outputs
    
    Returns:
        str: Path to the output JSON file
    """
    print(f"📍 Loading image '{image_path}' and segmenting with {len(point_coords)} point(s)...")
    
    # Create safe filename from point coordinates
    points_str = f"points_{len(point_coords)}"
    
    os.makedirs(
        os.path.join(output_folder_path, image_path.replace("/", "-").replace("\\", "-")),
        exist_ok=True
    )
    
    output_json_path = os.path.join(
        output_folder_path,
        image_path.replace("/", "-").replace("\\", "-"),
        f"{points_str}.json",
    )
    output_image_path = os.path.join(
        output_folder_path,
        image_path.replace("/", "-").replace("\\", "-"),
        f"{points_str}.png",
    )
    
    try:
        # Perform inference with point prompts
        serialized_response = sam3_inference_with_points(
            sam3_processor, image_path, point_coords, point_labels
        )
        
        # Prepare the response dictionary
        serialized_response = remove_overlapping_masks(serialized_response)
        serialized_response = {
            "original_image_path": image_path,
            "output_image_path": output_image_path,
            "point_coords": point_coords,
            "point_labels": point_labels if point_labels else [1] * len(point_coords),
            **serialized_response,
        }
        
        # Reorder predictions by scores (highest to lowest)
        if "pred_scores" in serialized_response and serialized_response["pred_scores"]:
            score_indices = sorted(
                range(len(serialized_response["pred_scores"])),
                key=lambda i: serialized_response["pred_scores"][i],
                reverse=True,
            )
            
            serialized_response["pred_scores"] = [
                serialized_response["pred_scores"][i] for i in score_indices
            ]
            serialized_response["pred_boxes"] = [
                serialized_response["pred_boxes"][i] for i in score_indices
            ]
            serialized_response["pred_masks"] = [
                serialized_response["pred_masks"][i] for i in score_indices
            ]
        
        # Remove any invalid RLE masks that are too short
        valid_masks = []
        valid_boxes = []
        valid_scores = []
        for i, rle in enumerate(serialized_response["pred_masks"]):
            if len(rle) > 4:
                valid_masks.append(rle)
                valid_boxes.append(serialized_response["pred_boxes"][i])
                valid_scores.append(serialized_response["pred_scores"][i])
        
        serialized_response["pred_masks"] = valid_masks
        serialized_response["pred_boxes"] = valid_boxes
        serialized_response["pred_scores"] = valid_scores
        
        # Save JSON output
        with open(output_json_path, "w") as f:
            json.dump(serialized_response, f, indent=4)
        print(f"✅ Raw JSON response saved to '{output_json_path}'")
        
        # Render and save visualizations
        print("🔍 Rendering visualizations on the image ...")
        viz_image = visualize(serialized_response)
        os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
        viz_image.save(output_image_path)
        print("✅ Saved visualization at:", output_image_path)
        
    except Exception as e:
        print(f"❌ Error calling point service: {e}")
        raise
    
    return output_json_path
