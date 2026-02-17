import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float
from tqdm import tqdm
from argparse import ArgumentParser

# ---------------------- CORE FUNCTIONS ----------------------

def compute_luminance(img):
    # Convert to LAB and extract L channel (0-100), normalize to 0-1
    lab = color.rgb2lab(img)
    return lab[..., 0] / 100.0, lab

def apply_gamma_to_image(img, gamma):
    luminance, lab = compute_luminance(img)
    new_luminance = np.clip(luminance ** gamma, 0, 1)
    lab[..., 0] = new_luminance * 100.0
    new_rgb = color.lab2rgb(lab)
    return np.clip(new_rgb, 0, 1)

def aggregate_histogram_streamed(img_dir, bins=64, max_images=None):
    """
    Streams images and aggregates their luminance histograms.
    Returns a normalized probability density function (PDF).
    """
    hist_accumulator = np.zeros(bins)
    bin_edges = np.linspace(0, 1, bins + 1)
    
    img_paths = [os.path.join(img_dir, f) for f in os.listdir(img_dir)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif'))]
    
    if max_images:
        img_paths = img_paths[:max_images]
    
    valid_images = 0
    for img_path in tqdm(img_paths, desc=f"Streaming {os.path.basename(img_dir)}"):
        try:
            img = img_as_float(io.imread(img_path))
            # Handle potential RGBA or grayscale
            if img.ndim == 2:
                img = color.gray2rgb(img)
            elif img.shape[2] == 4:
                img = color.rgba2rgb(img)
                
            luminance, _ = compute_luminance(img)
            h, _ = np.histogram(luminance.flatten(), bins=bin_edges)
            hist_accumulator += h
            valid_images += 1
        except Exception as e:
            print(f"Skipping {img_path}: {e}")
            
    if valid_images == 0:
        raise ValueError(f"No valid images found in {img_dir}")

    # Normalize to create a probability density function
    # Density = count / (total_count * bin_width)
    bin_width = bin_edges[1] - bin_edges[0]
    total_pixels = np.sum(hist_accumulator)
    density_hist = hist_accumulator / (total_pixels * bin_width)
    
    return density_hist, bin_edges

def fit_gamma(hist_norm, hist_dark, bin_edges):
    """
    Finds the best gamma to map hist_norm to hist_dark using L2 distance.
    """
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    best_gamma = 1.0
    best_loss = float('inf')
    
    # Search range
    gammas = np.linspace(0.1, 5.0, 100)
    
    for gamma in gammas:
        # Apply gamma to the source bin centers
        mapped_centers = np.power(bin_centers, gamma)
        
        # Re-histogram the mapped data
        # We use the original probabilities (hist_norm) as weights for the new locations
        hist_mapped, _ = np.histogram(mapped_centers, bins=bin_edges, weights=hist_norm, density=True)
        
        # Compute L2 distance
        loss = np.linalg.norm(hist_mapped - hist_dark)
        
        if loss < best_loss:
            best_loss = loss
            best_gamma = gamma
            
    return best_gamma

# ---------------------- MAIN SCRIPT ----------------------

def main():
    parser = ArgumentParser()
    parser.add_argument('--normal_dir', default="input/normal", help="Path to normal image directory")
    parser.add_argument('--dark_dir', default="input/underexp", help="Path to underexposed image directory")
    parser.add_argument('--outdir', default="output/fitv2", help="Directory to save outputs")
    parser.add_argument('--max_images', type=int, default=None, help="Max images to process per set")
    parser.add_argument('--bins', type=int, default=64, help="Number of histogram bins")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1. Compute Histograms
    print("Computing histograms...")
    hist_norm, bin_edges = aggregate_histogram_streamed(args.normal_dir, args.bins, args.max_images)
    hist_dark, _ = aggregate_histogram_streamed(args.dark_dir, args.bins, args.max_images)

    # 2. Fit Gamma
    print("Fitting best gamma value...")
    best_gamma = fit_gamma(hist_norm, hist_dark, bin_edges)
    print(f"Best gamma (LAB space): {best_gamma:.2f}")

    # 3. Generate Transformed Histogram for Plotting
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    mapped_centers = np.power(bin_centers, best_gamma)
    hist_transformed, _ = np.histogram(mapped_centers, bins=bin_edges, weights=hist_norm, density=True)

    # Set matplotlib style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'font.size': 12, 'figure.dpi': 300})

    # Figure 1: Distribution Comparison
    plt.figure(figsize=(10, 6))
    
    # Reusing the exact styling from fitv1.py but adapted for pre-computed histograms
    # FitV1 used plt.hist() on raw samples. FitV2 uses precomputed density histograms.
    # We can simulate the look of plt.hist with plt.bar
    
    width = bin_edges[1] - bin_edges[0]
    
    # Source (Normal) - Blue
    plt.bar(bin_centers, hist_norm, width=width, alpha=0.5, label="Source (Normal)", color="blue", edgecolor='black', linewidth=0.5)
    
    # Target (Underexposed) - Red
    plt.bar(bin_centers, hist_dark, width=width, alpha=0.5, label="Target (Underexposed)", color="red", edgecolor='black', linewidth=0.5)
    
    # Transformed - Purple
    # Note: For transformed, we have mapped centers. To show it as a bar plot on the same bins,
    # we use the 'hist_transformed' which is re-binned to the original edges.
    plt.bar(bin_centers, hist_transformed, width=width, alpha=0.5, label=f"Transformed ($\gamma$={best_gamma:.2f})", color="purple", edgecolor='black', linewidth=0.5)
    
    plt.title("Luminance Distribution Comparison")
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

    print(f"✅ Done! Figures saved to {os.path.abspath(args.outdir)}")

if __name__ == "__main__":
    main()
