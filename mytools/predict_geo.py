import os
import sys
import argparse
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import shapes
import torch
from PIL import Image
import warnings
from pathlib import Path
import fiona
from shapely.geometry import shape, mapping

# Suppress warnings
warnings.filterwarnings("ignore")

# Ensure SAM3 can be imported. 
# Assuming this script is run from the directory containing the 'sam3' package or similar structure.
# You might need to adjust this path depending on where you run the script from.
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

try:
    import sam3
    from sam3.train.data.sam3_image_dataset import InferenceMetadata, FindQueryLoaded, Image as SAMImage, Datapoint
    from sam3.train.data.collator import collate_fn_api as collate
    from sam3.model.utils.misc import copy_data_to_device
    from sam3 import build_sam3_image_model
    from sam3.train.transforms.basic_for_api import ComposeAPI, RandomResizeAPI, ToTensorAPI, NormalizeAPI
    from sam3.eval.postprocessors import PostProcessImage
except ImportError as e:
    print(f"Error importing SAM3: {e}")
    print("Please ensure you are in the correct directory or have SAM3 installed.")
    sys.exit(1)

# --- Helper Functions from Notebook ---

GLOBAL_COUNTER = 1

def create_empty_datapoint():
    """ A datapoint is a single image on which we can apply several queries at once. """
    return Datapoint(find_queries=[], images=[])

def set_image(datapoint, pil_image):
    """ Add the image to be processed to the datapoint """
    w, h = pil_image.size
    datapoint.images = [SAMImage(data=pil_image, objects=[], size=[h, w])]

def add_text_prompt(datapoint, text_query):
    """ Add a text query to the datapoint """
    global GLOBAL_COUNTER
    assert len(datapoint.images) == 1, "please set the image first"
    w, h = datapoint.images[0].size
    datapoint.find_queries.append(
        FindQueryLoaded(
            query_text=text_query,
            image_id=0,
            object_ids_output=[], 
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=GLOBAL_COUNTER,
                original_image_id=GLOBAL_COUNTER,
                original_category_id=1,
                original_size=[w, h],
                object_id=0,
                frame_index=0,
            )
        )
    )
    GLOBAL_COUNTER += 1
    return GLOBAL_COUNTER - 1

# --- Main Inference Class ---

class Sam3Predictor:
    def __init__(self, checkpoint_path, device="cuda"):
        self.device = device
        print(f"Loading SAM3 model from {checkpoint_path}...")
        
        # Build Model
        # Assuming bpe path is standard relative to sam3_root
        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")
        
        if not os.path.exists(bpe_path):
             # Fallback or error
             print(f"Warning: BPE path {bpe_path} not found.")

        self.model = build_sam3_image_model(bpe_path=bpe_path, checkpoint_path=checkpoint_path, device=device)
        
        # Transforms
        self.transform = ComposeAPI(
            transforms=[
                RandomResizeAPI(sizes=1008, max_size=1008, square=True, consistent_transform=False),
                ToTensorAPI(),
                NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        
        # Postprocessor
        self.postprocessor = PostProcessImage(
            max_dets_per_img=-1,
            iou_type="segm",
            use_original_sizes_box=True,
            use_original_sizes_mask=True,
            convert_mask_to_rle=False,
            detection_threshold=0.5, # Confidence threshold
            to_cpu=True, # Move results to CPU
        )
        
        # Inference mode
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "autocast"):
            self.autocast_ctx = torch.autocast(device, dtype=torch.bfloat16)
        else:
            self.autocast_ctx = torch.no_grad() # fallback

    def predict_window(self, pil_image, prompt_text):
        global GLOBAL_COUNTER
        with self.autocast_ctx, torch.inference_mode():
            datapoint = create_empty_datapoint()
            set_image(datapoint, pil_image)
            id_query = add_text_prompt(datapoint, prompt_text)
            
            datapoint = self.transform(datapoint)
            batch = collate([datapoint], dict_key="dummy")["dummy"]
            batch = copy_data_to_device(batch, torch.device(self.device), non_blocking=True)
            
            output = self.model(batch)
            results = self.postprocessor.process_results(output, batch.find_metadatas)
            
            return results.get(id_query)

def mask_to_shapefile(mask, transform, output_shp, crs, class_name='detected'):
    """
    Convert binary mask to shapefile
    
    Args:
        mask: Binary mask (numpy array with 0s and 255s)
        transform: Rasterio affine transform
        output_shp: Output shapefile path
        crs: Coordinate reference system from source image
        class_name: Name of the class for the 'class' attribute
    """
    print(f"Converting mask to shapefile: {output_shp}")
    
    # Convert mask to binary (0 and 1)
    binary_mask = (mask > 0).astype(np.uint8)
    
    # Extract shapes from raster
    geom_list = []
    for geom, value in shapes(binary_mask, transform=transform):
        if value == 1:  # Only keep polygons where mask is 1
            geom_list.append(shape(geom))
    
    if not geom_list:
        print(f"Warning: No polygons extracted from mask for class '{class_name}'")
        return
    
    # Define schema
    schema = {
        'geometry': 'Polygon',
        'properties': {'id': 'int', 'class': 'str'}
    }
    
    # Write shapefile
    with fiona.open(output_shp, 'w', driver='ESRI Shapefile', 
                    crs=crs, schema=schema) as shp:
        for idx, geom in enumerate(geom_list):
            shp.write({
                'geometry': mapping(geom),
                'properties': {'id': idx + 1, 'class': class_name}
            })
    
    print(f"Combined shapefile saved with {total_polygons} polygons across {len(class_names)} classes")

def process_raster_stream_to_shapefile(tif_path, output_shp, class_names=None, class_map=None):
    """
    Stream optimized shapefile generation from large GeoTIFF.
    Reads the TIFF in blocks to avoid memory overflow.
    
    Args:
        tif_path: Path to input binary/multiband/class-mapped TIFF
        output_shp: Path to output Shapefile
        class_names: List of class names (for multiband input where band index = list index + 1)
        class_map: Dict mapping pixel values to class names (for single band merge_classes input)
    """
    print(f"Generating shapefile from {tif_path} (Stream Mode)...")
    
    # Define schema
    schema = {
        'geometry': 'Polygon',
        'properties': {'id': 'int', 'class': 'str'}
    }
    
    poly_id = 1
    total_polygons = 0
    
    with fiona.open(output_shp, 'w', driver='ESRI Shapefile', 
                    crs=rasterio.open(tif_path).crs, schema=schema) as shp:
        
        with rasterio.open(tif_path) as src:
            # Iterate over windows (blocks) of the image
            # We use large blocks to reduce boundary effects, but small enough for RAM
            block_size = 2048
            for ji, window in src.block_windows(1):
                 # Or use specific windows if block_windows is too small
                 # Let's define our own generator for reliable memory usage if blocks are weird
                 pass
            
            # Custom window generator
            from itertools import product
            h, w = src.height, src.width
            
            # Ensure we process reasonable chunks
            chunk_size = 4096
            
            x_offsets = range(0, w, chunk_size)
            y_offsets = range(0, h, chunk_size)
            
            windows = []
            for col_off, row_off in product(x_offsets, y_offsets):
                width = min(chunk_size, w - col_off)
                height = min(chunk_size, h - row_off)
                windows.append(Window(col_off, row_off, width, height))
            
            total_chunks = len(windows)
            
            for idx, window in enumerate(windows):
                if idx % 10 == 0:
                    print(f"Vectorizing chunk {idx+1}/{total_chunks}...", end='\r')
                
                # Check if it's multiband or single band
                if src.count > 1:
                    # Multiband case
                    for band_idx in range(1, src.count + 1):
                        data = src.read(band_idx, window=window)
                        # Process if there is any data
                        if data.any():
                            mask = (data > 0).astype(np.uint8)
                            transform = rasterio.windows.transform(window, src.transform)
                            
                            c_name = class_names[band_idx-1] if class_names else f"class_{band_idx}"
                            
                            for geom, value in shapes(mask, transform=transform):
                                if value == 1:
                                    shp.write({
                                        'geometry': mapping(shape(geom)),
                                        'properties': {'id': poly_id, 'class': c_name}
                                    })
                                    poly_id += 1
                                    total_polygons += 1
                else:
                    # Single band case
                    data = src.read(1, window=window)
                    if data.any():
                        transform = rasterio.windows.transform(window, src.transform)
                        
                        if class_map:
                            # Merge classes case (pixels are 1, 2, 3...)
                            # We need to iterate over unique values found in this chunk
                            unique_vals = np.unique(data)
                            unique_vals = unique_vals[unique_vals > 0] # Skip 0
                            
                            for val in unique_vals:
                                c_name = class_map.get(val, f"class_{val}")
                                mask = (data == val).astype(np.uint8)
                                
                                for geom, value in shapes(mask, transform=transform):
                                    if value == 1:
                                        shp.write({
                                            'geometry': mapping(shape(geom)),
                                            'properties': {'id': poly_id, 'class': c_name}
                                        })
                                        poly_id += 1
                                        total_polygons += 1
                        else:
                            # Binary case or unknown
                            mask = (data > 0).astype(np.uint8)
                            c_name = class_names[0] if class_names else "detected"
                            for geom, value in shapes(mask, transform=transform):
                                if value == 1:
                                    shp.write({
                                        'geometry': mapping(shape(geom)),
                                        'properties': {'id': poly_id, 'class': c_name}
                                    })
                                    poly_id += 1
                                    total_polygons += 1

    print(f"\nStream vectorization complete. {total_polygons} polygons saved.")



def main():
    parser = argparse.ArgumentParser(description="SAM3 Geospatial Sliding Window Inference")
    parser.add_argument("--image", help="Path to input GeoTIFF image (use --folder for batch processing)")
    parser.add_argument("--folder", help="Path to folder containing images (.img, .tif, .png)")
    parser.add_argument("--checkpoint", required=True, help="Path to sam3.pt checkpoint")
    parser.add_argument("--output", default="output_mask.tif", help="Path to output GeoTIFF (ignored in folder mode)")
    parser.add_argument("--output-dir", default="output", help="Output directory for batch processing")
    parser.add_argument("--prompt", default="building", help="Text prompt(s) for segmentation. Use comma to separate multiple classes (e.g., 'building,road,tree')")
    parser.add_argument("--multiband", action="store_true", help="Save all classes in a single multiband GeoTIFF (each band = one class).")
    parser.add_argument("--merge-classes", action="store_true", help="Save all classes in a single band GeoTIFF with different pixel values (1=class1, 2=class2...).")
    parser.add_argument("--window-size", type=int, default=1024, help="Sliding window size")
    parser.add_argument("--stride", type=int, default=512, help="Sliding window stride")
    parser.add_argument("--device", default="cuda", help="Device to run on (cuda/cpu)")
    parser.add_argument("--to-shp", action="store_true", help="Convert results to shapefile")
    
    args = parser.parse_args()
    
    # Determine input mode
    if args.folder:
        # Batch processing mode
        folder_path = Path(args.folder)
        if not folder_path.exists():
            print(f"Error: Folder {args.folder} not found.")
            return
        
        # Find all images with specified extensions (including subdirectories)
        image_extensions = ['*.img', '*.tif', '*.tiff', '*.png']
        image_files = []
        for ext in image_extensions:
            image_files.extend(folder_path.rglob(ext))
            # Also check uppercase
            image_files.extend(folder_path.rglob(ext.upper()))
        
        if not image_files:
            print(f"Error: No image files (.img, .tif, .png) found in {args.folder}")
            return
        
        print(f"Found {len(image_files)} images to process (including subdirectories)")
        
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Initialize Predictor once
        predictor = Sam3Predictor(args.checkpoint, device=args.device)
        
        # Process each image
        for idx, img_file in enumerate(image_files, 1):
            # Get relative path from input folder for better display
            try:
                rel_path = img_file.relative_to(folder_path)
            except ValueError:
                rel_path = img_file.name
            
            print(f"\n{'='*60}")
            print(f"Processing ({idx}/{len(image_files)}): {rel_path}")
            print(f"{'='*60}")
            
            # Preserve directory structure in output
            # Calculate relative path from input folder
            try:
                rel_dir = img_file.parent.relative_to(folder_path)
                output_subdir = output_dir / rel_dir
            except ValueError:
                output_subdir = output_dir
            
            # Create subdirectory if it doesn't exist
            output_subdir.mkdir(parents=True, exist_ok=True)
            
            # Parse prompts (support multiple prompts separated by comma)
            prompts = [p.strip() for p in args.prompt.split(',')]
            
            # Define output paths
            output_tif = output_subdir / f"{img_file.stem}_mask.tif"
            output_shp = output_subdir / f"{img_file.stem}_mask.shp"
            
            # Process image
            process_single_image(predictor, str(img_file), str(output_tif), 
                               prompts, args.window_size, args.stride, 
                               str(output_shp) if args.to_shp else None,
                               multiband=args.multiband,
                               merge_classes=args.merge_classes)
    
    elif args.image:
        # Single image mode
        if not os.path.exists(args.image):
            print(f"Error: Image {args.image} not found.")
            return
        
        # Initialize Predictor
        predictor = Sam3Predictor(args.checkpoint, device=args.device)
        
        # Parse prompts (support multiple prompts separated by comma)
        prompts = [p.strip() for p in args.prompt.split(',')]
        
        # Define output paths
        output_shp = args.output.replace('.tif', '.shp') if args.to_shp else None
        
        # Process image
        process_single_image(predictor, args.image, args.output, 
                           prompts, args.window_size, args.stride, 
                           output_shp, multiband=args.multiband,
                           merge_classes=args.merge_classes)
    else:
        print("Error: Please specify either --image or --folder")
        parser.print_help()
        return

def process_single_image(predictor, image_path, output_tif, prompts, window_size, stride, output_shp=None, multiband=False, merge_classes=False):
    """
    Process a single image with sliding window inference for multiple classes.
    Writes results directly to disk to verify OOM on large images.
    """
    if isinstance(prompts, str):
        prompts = [prompts]
    
    print(f"Processing {len(prompts)} class(es): {', '.join(prompts)}")
    
    output_path = Path(output_tif)
    base_name = output_path.stem
    output_dir = output_path.parent
    
    # 1. Initialize Output Files
    output_files = {} # class_name -> file_path
    
    with rasterio.open(image_path) as src:
        src_profile = src.profile.copy()
        src_profile.update(dtype=rasterio.uint8, compress='lzw', nodata=0, tiled=True, blockxsize=256, blockysize=256)
        
        # Determine output structure
        if merge_classes and len(prompts) > 1:
            # Single band, values 1..N
            src_profile.update(count=1)
            output_file = output_dir / f"{base_name}.tif"
            with rasterio.open(output_file, 'w', **src_profile) as dst:
                dst.update_tags(1, CLASSES=",".join(prompts))
            output_mode = 'merge'
            target_files = {'merged': output_file}
            
        elif multiband and len(prompts) > 1:
            # N bands
            src_profile.update(count=len(prompts))
            output_file = output_dir / f"{base_name}.tif"
            with rasterio.open(output_file, 'w', **src_profile) as dst:
                for idx, p in enumerate(prompts, 1):
                    dst.set_band_description(idx, p)
            output_mode = 'multiband'
            target_files = {'multiband': output_file}
            
        else:
            # Separate files (or single class)
            src_profile.update(count=1)
            output_mode = 'separate'
            target_files = {}
            for prompt in prompts:
                if len(prompts) == 1:
                    fname = output_dir / f"{base_name}.tif"
                else:
                    fname = output_dir / f"{base_name}_{prompt}.tif"
                
                with rasterio.open(fname, 'w', **src_profile) as dst:
                    pass
                target_files[prompt] = fname

        print(f"Initialized output file(s) in {output_dir}")
        
        # Helper to get sliding window coordinates
        def get_coords(length, size, stride):
            if length <= size: return [0]
            coords = []
            x = 0
            while x + size < length:
                coords.append(x)
                x += stride
            coords.append(length - size)
            return sorted(list(set(coords)))

        x_coords = get_coords(src.width, window_size, stride)
        y_coords = get_coords(src.height, window_size, stride)
        total_windows = len(x_coords) * len(y_coords)
        
        count = 0
        
        # 2. Iterate and Predict
        # To avoid opening/closing files too often, we can keep them open if system allows (limit is usually high enough for few files)
        # But for 'separate' with many classes, might be an issue. Assuming < 50 classes.
        
        # Open usage handles
        file_handles = {}
        for key, path in target_files.items():
            file_handles[key] = rasterio.open(path, 'r+')
            
        try:
            for x in x_coords:
                for y in y_coords:
                    count += 1
                    if count % 10 == 0:
                        print(f"Processing window {count} / {total_windows}...", end='\r')
                        
                    width = min(window_size, src.width - x)
                    height = min(window_size, src.height - y)
                    window = Window(x, y, width, height)
                    
                    # Read Image
                    img_data = src.read(window=window)
                    
                    # Preprocess Image
                    if img_data.shape[0] >= 3:
                         img_np = np.transpose(img_data[:3, :, :], (1, 2, 0))
                    elif img_data.shape[0] == 1:
                         img_np = np.stack([img_data[0]]*3, axis=-1)
                    else:
                         img_np = np.transpose(img_data[:3, :, :], (1, 2, 0))

                    if img_np.dtype != np.uint8:
                         if img_np.max() <= 1.0: img_np = (img_np * 255).astype(np.uint8)
                         else: img_np = img_np.astype(np.uint8)
                             
                    pil_image = Image.fromarray(img_np)
                    
                    # Predict each prompt
                    for idx_p, prompt in enumerate(prompts):
                        result = predictor.predict_window(pil_image, prompt)
                        if result and 'masks' in result and result['masks'] is not None and len(result['masks']) > 0:
                            
                            # New mask for this window
                            new_mask = result['masks'].any(dim=0).numpy().astype(np.uint8) * 255
                            
                            # Write Logic
                            if output_mode == 'merge':
                                dst = file_handles['merged']
                                # Read existing (if we need to merge/overwrite carefully)
                                # For merge_classes: values 1, 2, 3...
                                # If we just want to overwrite:
                                class_val = idx_p + 1
                                
                                # We need to mask the new_mask to only write pixels that are detected
                                # But we also need to preserve other classes already written if they don't overlap (?)
                                # Standard logic: Read current window -> Apply update -> Write back
                                existing = dst.read(1, window=window)
                                # Update: where new_mask is valid, set directly to class_val
                                existing[new_mask > 0] = class_val
                                dst.write(existing, 1, window=window)
                                
                            elif output_mode == 'multiband':
                                dst = file_handles['multiband']
                                band_idx = idx_p + 1
                                existing = dst.read(band_idx, window=window)
                                combined = np.maximum(existing, new_mask)
                                dst.write(combined, band_idx, window=window)
                                
                            else: # separate
                                dst = file_handles[prompt]
                                existing = dst.read(1, window=window)
                                combined = np.maximum(existing, new_mask)
                                dst.write(combined, 1, window=window)

        finally:
            # Close all handles
            for fh in file_handles.values():
                fh.close()

    print("\nInference complete. Raster saved.")
    
    # 3. Shapefile Generation (Streamed)
    if output_shp:
        target_shp_base = str(Path(output_shp).with_suffix(''))
        
        if output_mode == 'merge':
            shp_path = f"{target_shp_base}.shp"
            class_map = {i+1: p for i, p in enumerate(prompts)}
            process_raster_stream_to_shapefile(target_files['merged'], shp_path, class_map=class_map)
            
        elif output_mode == 'multiband':
            shp_path = f"{target_shp_base}.shp"
            process_raster_stream_to_shapefile(target_files['multiband'], shp_path, class_names=prompts)
            
        else:
            # Separate files
            for prompt in prompts:
                if len(prompts) == 1:
                    tif_path = target_files[prompt]
                    shp_path = f"{target_shp_base}.shp"
                else:
                    tif_path = target_files[prompt]
                    shp_path = f"{target_shp_base}_{prompt}.shp"
                
                process_raster_stream_to_shapefile(tif_path, shp_path, class_names=[prompt])



if __name__ == "__main__":
    main()
