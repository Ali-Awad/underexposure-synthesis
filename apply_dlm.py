#!/usr/bin/env python3
"""
Utility script to apply fitted gamma value from fitv2 to images.
Uses the same transformation method as fitv2 (histogram-based).
"""

import os
import numpy as np
from skimage import io, color, img_as_float
from tqdm import tqdm
from argparse import ArgumentParser, RawDescriptionHelpFormatter
import glob
from concurrent.futures import ThreadPoolExecutor
import warnings

# Suppress color space warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*color.*')

def compute_luminance(img):
    """Compute luminance from image (same as fitv2)."""
    lab = color.rgb2lab(img)
    return lab[..., 0] / 100.0, lab

def apply_gamma_to_image(img, gamma):
    """Apply gamma transformation (same as fitv2)."""
    luminance, lab = compute_luminance(img)
    new_luminance = np.clip(luminance ** gamma, 0, 1)
    lab[..., 0] = new_luminance * 100.0
    new_rgb = color.lab2rgb(lab)
    return np.clip(new_rgb, 0, 1)

def load_gamma_from_results(results_file):
    """Load gamma value from results.txt file."""
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"Results file not found: {results_file}")
    
    gamma = None
    with open(results_file, 'r') as f:
        for line in f:
            # Try different formats
            if 'Best Gamma' in line or 'gamma' in line.lower():
                # Handle formats like "Best Gamma: 10.000000" or "gamma: 10.0"
                parts = line.split(':')
                if len(parts) >= 2:
                    try:
                        gamma = float(parts[1].strip())
                        break
                    except ValueError:
                        continue
    
    if gamma is None:
        raise ValueError(f"Could not find gamma value in {results_file}")
    
    return gamma

def transform_single_image(args):
    """Transform and save a single image - for parallel processing."""
    img_path, output_dir, gamma = args
    try:
        fname = os.path.basename(img_path)
        img = img_as_float(io.imread(img_path))
        out_img = apply_gamma_to_image(img, gamma)
        output_path = os.path.join(output_dir, fname)
        io.imsave(output_path, (out_img * 255).astype(np.uint8))
        return True, fname
    except Exception as e:
        return False, f"{os.path.basename(img_path)}: {str(e)}"

def apply_gamma_to_folder(input_dir, output_dir, gamma, num_workers=4):
    """Apply gamma transformation to all images in a folder."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {input_dir}")
    
    print(f"Found {len(image_paths)} images to process")
    print(f"Applying gamma={gamma:.6f} (using fitv2 method)...")
    
    failed = []
    successful = []
    
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            args_list = [(path, output_dir, gamma) for path in image_paths]
            results = list(tqdm(
                executor.map(transform_single_image, args_list),
                total=len(image_paths),
                desc=f"Processing images"
            ))
            for success, info in results:
                if success:
                    successful.append(info)
                else:
                    failed.append(info)
    else:
        for img_path in tqdm(image_paths, desc=f"Processing images"):
            success, info = transform_single_image((img_path, output_dir, gamma))
            if success:
                successful.append(info)
            else:
                failed.append(info)
    
    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"  Successful: {len(successful)}")
    if failed:
        print(f"  Failed: {len(failed)}")
        print(f"\nFailed images:")
        for f in failed[:10]:  # Show first 10 failures
            print(f"    - {f}")
        if len(failed) > 10:
            print(f"    ... and {len(failed) - 10} more")
    print(f"{'='*60}")
    
    return len(successful), len(failed)

def main():
    parser = ArgumentParser(
        description='Apply fitted gamma transformation from fitv2 to images',
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Load gamma from fitv2 results.txt and apply to images
  python apply_gamma_v2.py --results gamma_results/results.txt --input_dir normal --output_dir output
  
  # Use a specific gamma value
  python apply_gamma_v2.py --gamma 2.5 --input_dir normal --output_dir output
        """
    )
    
    # Gamma source options (mutually exclusive)
    gamma_group = parser.add_mutually_exclusive_group(required=True)
    gamma_group.add_argument('--results', type=str,
                            help='Path to results.txt file from fitv2 containing fitted gamma value')
    gamma_group.add_argument('--gamma', type=float,
                            help='Gamma value to apply directly')
    
    parser.add_argument('--input_dir', required=True,
                       help='Input directory containing images to transform')
    parser.add_argument('--output_dir', required=True,
                       help='Output directory to save transformed images')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of parallel workers (default: 4)')
    
    args = parser.parse_args()
    
    # Load or use gamma
    if args.results:
        print(f"Loading gamma from {args.results}...")
        gamma = load_gamma_from_results(args.results)
        print(f"Loaded gamma: {gamma:.6f}")
    else:
        gamma = args.gamma
        print(f"Using gamma: {gamma:.6f}")
    
    # Validate input directory
    if not os.path.isdir(args.input_dir):
        raise ValueError(f"Input directory does not exist: {args.input_dir}")
    
    # Apply transformation
    successful, failed = apply_gamma_to_folder(
        args.input_dir,
        args.output_dir,
        gamma,
        num_workers=args.num_workers
    )
    
    print(f"\nTransformed images saved to: {args.output_dir}")

if __name__ == "__main__":
    main()

