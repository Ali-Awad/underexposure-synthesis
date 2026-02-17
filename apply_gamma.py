#!/usr/bin/env python3
"""
Utility script to apply a fitted gamma value to images.
Can load gamma from results.txt or use a specified value.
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

def apply_gamma_to_image_improved(img, gamma, preserve_saturation=True):
    """Apply gamma with better color preservation."""
    lab = color.rgb2lab(img)
    luminance = lab[..., 0] / 100.0
    
    # Apply gamma to luminance
    new_luminance = np.clip(luminance ** gamma, 0, 1)
    
    # Preserve chroma (color saturation) better
    if preserve_saturation:
        # Scale chroma to maintain color intensity relative to new luminance
        # Avoid division by zero
        luminance_safe = np.clip(luminance, 1e-6, 1.0)
        chroma_scale = np.sqrt(new_luminance / luminance_safe)
        # Limit scaling to avoid artifacts
        chroma_scale = np.clip(chroma_scale, 0.3, 2.0)
        a = lab[..., 1] * chroma_scale
        b = lab[..., 2] * chroma_scale
    else:
        a = lab[..., 1]
        b = lab[..., 2]
    
    # Reconstruct LAB
    new_lab = np.zeros_like(lab)
    new_lab[..., 0] = new_luminance * 100.0
    new_lab[..., 1] = a
    new_lab[..., 2] = b
    
    # Convert back to RGB with better handling
    new_rgb = color.lab2rgb(new_lab)
    
    # Clip to valid RGB range
    new_rgb = np.clip(new_rgb, 0, 1)
    
    return new_rgb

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
    img_path, output_dir, gamma, preserve_saturation = args
    try:
        fname = os.path.basename(img_path)
        img = img_as_float(io.imread(img_path))
        out_img = apply_gamma_to_image_improved(img, gamma, preserve_saturation=preserve_saturation)
        output_path = os.path.join(output_dir, fname)
        io.imsave(output_path, (out_img * 255).astype(np.uint8))
        return True, fname
    except Exception as e:
        return False, f"{os.path.basename(img_path)}: {str(e)}"

def apply_gamma_to_folder(input_dir, output_dir, gamma, num_workers=4, preserve_saturation=True):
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
    print(f"Applying gamma={gamma:.6f}...")
    
    failed = []
    successful = []
    
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            args_list = [(path, output_dir, gamma, preserve_saturation) for path in image_paths]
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
            success, info = transform_single_image((img_path, output_dir, gamma, preserve_saturation))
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
        description='Apply fitted gamma transformation to images',
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Load gamma from results.txt and apply to images
  python apply_gamma.py --results fid_results_improved/results.txt --input_dir normal --output_dir output
  
  # Use a specific gamma value
  python apply_gamma.py --gamma 10.0 --input_dir normal --output_dir output
  
  # Use fitv2 results (if it has a results file, otherwise use --gamma)
  python apply_gamma.py --gamma 2.5 --input_dir normal --output_dir output
        """
    )
    
    # Gamma source options (mutually exclusive)
    gamma_group = parser.add_mutually_exclusive_group(required=True)
    gamma_group.add_argument('--results', type=str,
                            help='Path to results.txt file containing fitted gamma value')
    gamma_group.add_argument('--gamma', type=float,
                            help='Gamma value to apply directly')
    
    parser.add_argument('--input_dir', required=True,
                       help='Input directory containing images to transform')
    parser.add_argument('--output_dir', required=True,
                       help='Output directory to save transformed images')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of parallel workers (default: 4)')
    parser.add_argument('--no_preserve_saturation', action='store_true',
                       help='Disable color saturation preservation (default: enabled)')
    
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
    preserve_saturation = not args.no_preserve_saturation
    successful, failed = apply_gamma_to_folder(
        args.input_dir,
        args.output_dir,
        gamma,
        num_workers=args.num_workers,
        preserve_saturation=preserve_saturation
    )
    
    print(f"\nTransformed images saved to: {args.output_dir}")

if __name__ == "__main__":
    main()

