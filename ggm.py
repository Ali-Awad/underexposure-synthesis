import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import argparse

# ---------------------- CONFIG OPTIONS ----------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Fit gamma curve from two image sets and apply it.")
    parser.add_argument("--normal-dir", type=str, default="input/normal", help="Path to normal images folder")
    parser.add_argument("--underexposed-dir", type=str, default="input/underexp", help="Path to underexposed images folder")
    parser.add_argument("--output-dir", type=str, default="./simulated_underexposed", help="Folder to save output images")
    parser.add_argument("--resize", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), help="Resize images to this size before processing (e.g. --resize 256 256)")
    parser.add_argument("--keep-structure", action="store_true", help="Preserve subfolder structure in output")
    parser.add_argument("--bins", type=int, default=64, help="Number of histogram bins")
    parser.add_argument("--gamma-range", type=float, nargs=2, default=(0.5, 4.0), help="Range of gamma values to search (e.g. --gamma-range 0.5 3.5)")
    parser.add_argument("--gamma-steps", type=int, default=100, help="Number of gamma values to try")
    parser.add_argument("--sample-size", type=int, default=1_000_000, help="Number of pixels to sample for distribution matching (to avoid OOM)")
    return parser.parse_args()

# ---------------------- CORE FUNCTIONS ----------------------

def compute_luminance(img):
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]

def apply_gamma_to_image(img, gamma):
    img_np = np.asarray(img).astype(np.float32) / 255.0
    img_gamma = np.power(img_np, gamma)
    img_out = np.clip(img_gamma * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(img_out)

def get_image_files(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return [f for f in folder.rglob("*") if f.suffix.lower() in extensions]

def collect_sampled_luminance(folder, resize, total_samples):
    """
    Streams images from the folder and collects a random sample of luminance values 
    to avoid loading the entire dataset into memory.
    """
    files = get_image_files(folder)
    if not files:
        return np.array([])

    samples_per_file = max(1, total_samples // len(files))
    all_samples = []

    print(f"Sampling approx {samples_per_file} pixels from each of {len(files)} images in {folder}...")
    
    for file in tqdm(files):
        try:
            img = Image.open(file)
            if resize:
                img = img.resize(resize)
            
            # Compute luminance
            luma = compute_luminance(img).ravel()
            luma = luma / 255.0 # Normalize to [0, 1]

            # Randomly sample pixels
            if len(luma) > samples_per_file:
                sampled = np.random.choice(luma, size=samples_per_file, replace=False)
            else:
                sampled = luma # Take all if image is small
            
            all_samples.append(sampled)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            continue

    if not all_samples:
        return np.array([])
        
    return np.concatenate(all_samples)

# ---------------------- MAIN SCRIPT ----------------------

def main():
    args = parse_args()

    normal_dir = Path(args.normal_dir)
    underexposed_dir = Path(args.underexposed_dir)
    output_dir = Path("output/fitv1")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting luminance samples from both sets...")
    luma_normal = collect_sampled_luminance(normal_dir, tuple(args.resize) if args.resize else None, args.sample_size)
    luma_under = collect_sampled_luminance(underexposed_dir, tuple(args.resize) if args.resize else None, args.sample_size)

    if len(luma_normal) == 0 or len(luma_under) == 0:
        raise ValueError("No images found in one or both folders. Please add images before running.")

    # Set matplotlib style for academic figures
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'font.size': 12, 'figure.dpi': 300})

    # Fit gamma
    print("Fitting best gamma value...")
    gamma_vals = np.linspace(args.gamma_range[0], args.gamma_range[1], args.gamma_steps)
    hist_under, _ = np.histogram(luma_under, bins=args.bins, range=(0, 1), density=True)
    losses = []

    for gamma in gamma_vals:
        transformed = np.power(luma_normal, gamma)
        hist_trans, _ = np.histogram(transformed, bins=args.bins, range=(0, 1), density=True)
        loss = np.linalg.norm(hist_trans - hist_under)
        losses.append(loss)

    best_gamma = gamma_vals[np.argmin(losses)]
    print(f"Best gamma: {best_gamma:.2f}")

    # Plot Combined Distributions (Normal, Underexposed, Transformed)
    transformed_luma = np.power(luma_normal, best_gamma)
    
    plt.figure(figsize=(10, 6))
    plt.hist(luma_normal, bins=args.bins, alpha=0.5, label="Source (Normal)", color="blue", density=True, edgecolor='black', linewidth=0.5)
    plt.hist(luma_under, bins=args.bins, alpha=0.5, label="Target (Underexposed)", color="red", density=True, edgecolor='black', linewidth=0.5)
    plt.hist(transformed_luma, bins=args.bins, alpha=0.5, label=f"Transformed ($\gamma$={best_gamma:.2f})", color="purple", density=True, edgecolor='black', linewidth=0.5)
    
    plt.title("Luminance Distribution Comparison")
    plt.xlabel("Normalized Luminance")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "distribution_comparison.png")
    plt.close()

    # Plot Fitted Luminance Curve (Transfer Function)
    x_vals = np.linspace(0, 1, 256)
    y_vals = np.power(x_vals, best_gamma)
    plt.figure(figsize=(6, 6))
    plt.plot(x_vals, x_vals, '--', color='gray', label="Identity (No Change)")
    plt.plot(x_vals, y_vals, color='purple', linewidth=2, label=f"Transfer Function ($\gamma$={best_gamma:.2f})")
    plt.xlabel("Input Luminance ($L_{in}$)")
    plt.ylabel("Output Luminance ($L_{out}$)")
    plt.title("Fitted Luminance Transfer Curve")
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "luminance_transfer_curve.png")
    plt.close()

    print(f"✅ Done! Figures saved to {output_dir.resolve()}")
    # Note regarding image generation being commented out remains same

if __name__ == "__main__":
    main()
