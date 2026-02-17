import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float, img_as_ubyte
from tqdm import tqdm
from argparse import ArgumentParser
from pathlib import Path

# ---------------------- CORE FUNCTIONS ----------------------

def compute_luminance(img):
    # Convert to LAB and extract L channel (0-100), normalize to 0-1
    if img.shape[-1] == 4:
        img = color.rgba2rgb(img)
    if img.ndim == 2:
        img = color.gray2rgb(img)
        
    lab = color.rgb2lab(img)
    return lab[..., 0] / 100.0, lab

def apply_gamma_to_image(img, gamma):
    luminance, lab = compute_luminance(img)
    new_luminance = np.clip(luminance ** gamma, 0, 1)
    lab[..., 0] = new_luminance * 100.0
    new_rgb = color.lab2rgb(lab)
    return np.clip(new_rgb, 0, 1)

def collect_sampled_luminance(folder, total_samples):
    """
    Streams images from the folder and collects a random sample of luminance values 
    to avoid loading the entire dataset into memory.
    """
    folder = Path(folder)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = [f for f in folder.rglob("*") if f.suffix.lower() in extensions]
    
    if not files:
        return np.array([])

    samples_per_file = max(1, total_samples // len(files))
    all_samples = []

    print(f"Sampling approx {samples_per_file} pixels from each of {len(files)} images in {folder}...")
    
    for file in tqdm(files):
        try:
            img = img_as_float(io.imread(str(file)))
            
            # Compute luminance
            luma, _ = compute_luminance(img)
            luma = luma.ravel()

            # Randomly sample pixels
            if len(luma) > samples_per_file:
                sampled = np.random.choice(luma, size=samples_per_file, replace=False)
            else:
                sampled = luma 
            
            all_samples.append(sampled)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            continue

    if not all_samples:
        return np.array([])
        
    return np.concatenate(all_samples)

# ---------------------- MAIN SCRIPT ----------------------

def main():
    parser = ArgumentParser()
    parser.add_argument('--normal_dir', default="input/normal", help="Path to normal image directory")
    parser.add_argument('--dark_dir', default="input/underexp", help="Path to underexposed image directory")
    parser.add_argument('--outdir', default="output/fitv2.1", help="Directory to save outputs")
    parser.add_argument('--img_outdir', default="simulated_underexposed_v2", help="Directory to save synthesized images")
    parser.add_argument('--sample_size', type=int, default=1_000_000, help="Number of pixels to sample")
    parser.add_argument('--bins', type=int, default=64, help="Number of histogram bins")
    parser.add_argument('--gamma_range', type=float, nargs=2, default=(0.1, 5.0))
    parser.add_argument('--generate_images', action='store_true', default=True, help="Generate synthetic images")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1. Compute Histograms via Sampling (Smooth Method)
    print("Collecting luminance samples from both sets...")
    luma_normal = collect_sampled_luminance(args.normal_dir, args.sample_size)
    luma_under = collect_sampled_luminance(args.dark_dir, args.sample_size)

    if len(luma_normal) == 0 or len(luma_under) == 0:
        raise ValueError("No images found in one or both folders.")

    # 2. Fit Gamma
    print("Fitting best gamma value...")
    
    # Pre-compute target histogram for loss calculation
    hist_under, bin_edges = np.histogram(luma_under, bins=args.bins, range=(0, 1), density=True)
    
    gamma_vals = np.linspace(args.gamma_range[0], args.gamma_range[1], 100)
    losses = []

    for gamma in gamma_vals:
        # Transform the raw samples directly (Continuous transformation)
        transformed = np.power(luma_normal, gamma)
        hist_trans, _ = np.histogram(transformed, bins=args.bins, range=(0, 1), density=True)
        
        # L2 Distance between distributions
        loss = np.linalg.norm(hist_trans - hist_under)
        losses.append(loss)

    best_gamma = gamma_vals[np.argmin(losses)]
    print(f"Best gamma (LAB space): {best_gamma:.2f}")

    # 3. Generate Figures
    # Set matplotlib style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'font.size': 12, 'figure.dpi': 300})

    # Figure 1: Distribution Comparison
    transformed_luma = np.power(luma_normal, best_gamma)
    
    plt.figure(figsize=(10, 6))
    plt.hist(luma_normal, bins=args.bins, alpha=0.5, label="Source (Normal)", color="blue", density=True, edgecolor='black', linewidth=0.5)
    plt.hist(luma_under, bins=args.bins, alpha=0.5, label="Target (Underexposed)", color="red", density=True, edgecolor='black', linewidth=0.5)
    plt.hist(transformed_luma, bins=args.bins, alpha=0.5, label=f"Transformed ($\gamma$={best_gamma:.2f})", color="purple", density=True, edgecolor='black', linewidth=0.5)

    plt.title("Luminance (L*) Distribution Comparison")
    plt.xlabel("Normalized Luminance (L*)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "distribution_comparison.png"))
    plt.close()

    # Figure 2: Transfer Curve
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
    plt.savefig(os.path.join(args.outdir, "luminance_transfer_curve.png"))
    plt.close()

    print(f"✅ Figures saved to {os.path.abspath(args.outdir)}")

    # 4. Generate Images
    if args.generate_images:
        print(f"\nGenerating synthetic images with gamma={best_gamma:.2f}...")
        out_img_path = Path(args.img_outdir)
        out_img_path.mkdir(exist_ok=True, parents=True)
        
        normal_path = Path(args.normal_dir)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        image_files = [f for f in normal_path.rglob("*") if f.suffix.lower() in extensions]
        
        for img_file in tqdm(image_files):
            try:
                img = img_as_float(io.imread(str(img_file)))
                out_img = apply_gamma_to_image(img, best_gamma)
                
                # Save logic
                rel_path = img_file.relative_to(normal_path)
                save_path = out_img_path / rel_path
                save_path.parent.mkdir(parents=True, exist_ok=True)
                
                io.imsave(str(save_path), img_as_ubyte(out_img))
            except Exception as e:
                print(f"Failed to process {img_file.name}: {e}")

        print(f"✅ Synthetic images saved to {out_img_path.resolve()}")

if __name__ == "__main__":
    main()






