import os
import numpy as np
import cv2
from tqdm import tqdm
import argparse
from concurrent.futures import ThreadPoolExecutor
import glob

def load_image_stats(img_path):
    """Compute luminance and saturation for a single image."""
    try:
        # Read BGR
        img = cv2.imread(img_path)
        if img is None:
            return None
        
        # Convert to float 0-1
        img_float = img.astype(np.float32) / 255.0
        
        # Luminance (standard weights)
        # BGR to Gray: 0.114*B + 0.587*G + 0.299*R
        lum = cv2.cvtColor(img_float, cv2.COLOR_BGR2GRAY)
        mean_lum = np.mean(lum)
        
        # Saturation (HSV)
        hsv = cv2.cvtColor(img_float, cv2.COLOR_BGR2HSV)
        # S channel is index 1
        mean_sat = np.mean(hsv[:, :, 1])
        
        return mean_lum, mean_sat, lum.flatten()
    except Exception as e:
        return None

def compute_dataset_stats(folder_path, sample_size=None, num_workers=8):
    """Compute stats for a folder of images."""
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
        
    if not files:
        print(f"Warning: No images found in {folder_path}")
        return None

    if sample_size and len(files) > sample_size:
        np.random.seed(42)
        files = np.random.choice(files, sample_size, replace=False)

    print(f"Processing {len(files)} images from {os.path.basename(folder_path)}...")
    
    luminances = []
    saturations = []
    # Collect sampled pixels for histogram to avoid massive memory usage
    # We'll take a random subset of pixels from each image for the global histogram
    pixel_samples = []
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(load_image_stats, files), total=len(files)))
        
    for res in results:
        if res:
            mean_l, mean_s, pixels = res
            luminances.append(mean_l)
            saturations.append(mean_s)
            
            # Reservoir sample or just take a fixed strided slice of pixels
            # Taking every 100th pixel to keep memory manageable while getting distribution
            if len(pixels) > 1000:
                pixel_samples.append(pixels[::100])
            else:
                pixel_samples.append(pixels)
                
    global_mean_lum = np.mean(luminances)
    global_mean_sat = np.mean(saturations)
    
    # Concatenate all sampled pixels for histogram
    all_pixels = np.concatenate(pixel_samples)
    
    # Compute histogram (256 bins, range 0-1)
    hist, _ = np.histogram(all_pixels, bins=256, range=(0, 1), density=True)
    
    return {
        "mean_lum": global_mean_lum,
        "mean_sat": global_mean_sat,
        "histogram": hist,
        "count": len(files)
    }

def calculate_l2_distance(hist1, hist2):
    return np.linalg.norm(hist1 - hist2)

def main():
    # Updated paths as requested by user
    datasets = {
        "Normal": "input/normal",
        "Real Underexposed": "input/underexp",
        "FitV1": "fitv1/v1",
        "FitV2": "fitv2/v2",
        "FitV3": "fitv3/v3"
    }

    stats = {}
    
    # 1. Compute stats for all
    for name, path in datasets.items():
        if not os.path.exists(path):
            print(f"Error: Path {path} for {name} does not exist.")
            continue
        dataset_stats = compute_dataset_stats(path, sample_size=200) # Use 200 images for speed
        if dataset_stats:
            stats[name] = dataset_stats

    if "Real Underexposed" not in stats:
        print("Critical Error: Real Underexposed dataset not found/processed. Cannot compute L2 distance.")
        return

    target_hist = stats["Real Underexposed"]["histogram"]

    # 2. Generate Table
    print("\n" + "="*80)
    print(f"{'Dataset':<25} | {'Mean Lum':<10} | {'Mean Sat':<10} | {'L2 Hist Error':<15}")
    print("-" * 80)
    
    results_md = []
    results_md.append("| Dataset | Mean Luminance | Mean Saturation | L2 Histogram Error |")
    results_md.append("| :--- | :--- | :--- | :--- |")

    # Order: Normal, Real, V1, V2, V3
    order = ["Normal", "Real Underexposed", "FitV1", "FitV2", "FitV3"]
    
    for name in order:
        if name in stats:
            s = stats[name]
            l2_err = calculate_l2_distance(s["histogram"], target_hist)
            
            # For Real Underexposed, L2 is 0.0
            if name == "Real Underexposed":
                l2_err = 0.0
            elif name == "Normal":
                # Just for reference
                pass
            
            print(f"{name:<25} | {s['mean_lum']:.4f}     | {s['mean_sat']:.4f}     | {l2_err:.4f}")
            results_md.append(f"| **{name}** | {s['mean_lum']:.3f} | {s['mean_sat']:.3f} | {l2_err:.3f} |")

    print("="*80)
    
    # Write to markdown file
    with open("quantitative_analysis.md", "w") as f:
        f.write("# Quantitative Analysis\n\n")
        f.write("The following table presents the statistical comparison between the generated datasets and the real-world reference.\n\n")
        f.write("\n".join(results_md))
        f.write("\n\n**Metrics:**\n")
        f.write("- **Mean Luminance**: Average pixel intensity (0-1).\n")
        f.write("- **Mean Saturation**: Average HSV saturation (0-1).\n")
        f.write("- **L2 Histogram Error**: Euclidean distance between the dataset's luminance histogram and the 'Real Underexposed' histogram.\n")

if __name__ == "__main__":
    main()
