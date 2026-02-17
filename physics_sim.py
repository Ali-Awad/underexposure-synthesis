import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, img_as_float, img_as_ubyte, color
from tqdm import tqdm
from argparse import ArgumentParser
from pathlib import Path
from scipy.stats import wasserstein_distance
from scipy.optimize import minimize_scalar

# ---------------------- PHYSICS CORE ----------------------

def to_linear(img_srgb):
    """
    Convert sRGB image to Linear RGB.
    Approximation using gamma=2.2 is common, but exact sRGB is better.
    Here we use the exact sRGB inverse transfer function.
    """
    img_srgb = np.clip(img_srgb, 0, 1)
    mask = img_srgb <= 0.04045
    img_linear = np.empty_like(img_srgb)
    img_linear[mask] = img_srgb[mask] / 12.92
    img_linear[~mask] = ((img_srgb[~mask] + 0.055) / 1.055) ** 2.4
    return img_linear

def to_srgb(img_linear):
    """
    Convert Linear RGB image to sRGB.
    Uses the exact sRGB transfer function.
    """
    img_linear = np.clip(img_linear, 0, 1)
    mask = img_linear <= 0.0031308
    img_srgb = np.empty_like(img_linear)
    img_srgb[mask] = 12.92 * img_linear[mask]
    img_srgb[~mask] = 1.055 * (img_linear[~mask] ** (1/2.4)) - 0.055
    return img_srgb

def add_sensor_noise(img_linear, shot_noise_scale=1000, read_noise_sigma=0.01):
    """
    Simulate sensor noise (Shot noise + Read noise).
    
    Args:
        img_linear: Linear RGB image (0-1).
        shot_noise_scale: Related to photon count/ISO. Higher means LESS noise (more photons).
                          Simulates Full Well Capacity / Gain. 
                          Model: Poisson(img * scale) / scale.
        read_noise_sigma: Standard deviation of Gaussian read noise.
    """
    # 1. Shot Noise (Poisson)
    # We scale up to integer photon counts, apply Poisson, then scale back.
    # To avoid zero division or issues, we add a tiny epsilon.
    img_linear = np.clip(img_linear, 1e-10, 1)
    
    # Noisy signal from photons
    # np.random.poisson can be slow for large arrays. 
    # For large lambda, Poisson approximates Gaussian N(lambda, sqrt(lambda)).
    # Signal = S. Noise std = sqrt(S/scale). 
    # We'll use the Gaussian approximation for speed on large images, 
    # or actual poisson if values are small? 
    # Actually, let's use the standard approximation for efficiency:
    # Noisy = Image + N(0, sqrt(Image/Scale)) + N(0, ReadNoise)
    
    # However, to be strictly physics-based, let's try the Poisson sampling if acceptable
    # or the Gaussian approximation which is standard in ISP simulation.
    # Variance(Shot) = Signal * Gain. Here scale is 1/Gain effectively.
    
    # Implementation using Gaussian approx for speed (valid for non-black pixels):
    shot_noise = np.random.normal(0, np.sqrt(img_linear / shot_noise_scale))
    
    # 2. Read Noise (Gaussian)
    read_noise = np.random.normal(0, read_noise_sigma, img_linear.shape)
    
    noisy_img = img_linear + shot_noise + read_noise
    return noisy_img

# ---------------------- CALIBRATION & SAMPLING ----------------------

def collect_linear_samples(folder, total_samples=500_000):
    """
    Collects random pixel samples from images in the folder, 
    converted to Linear RGB space.
    """
    folder = Path(folder)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = [f for f in folder.rglob("*") if f.suffix.lower() in extensions]
    
    if not files:
        return np.array([])

    samples_per_file = max(1, total_samples // len(files))
    all_samples = []
    
    print(f"Sampling approx {samples_per_file} pixels from each of {len(files)} images in {folder} (Linear Mode)...")
    
    for file in tqdm(files):
        try:
            img = img_as_float(io.imread(str(file)))
            # Ensure RGB
            if img.ndim == 2:
                img = color.gray2rgb(img)
            elif img.shape[-1] == 4:
                img = color.rgba2rgb(img)
            
            # Convert to Linear
            img_lin = to_linear(img)
            
            # Flatten and sample
            pixels = img_lin.ravel()
            if len(pixels) > samples_per_file:
                sampled = np.random.choice(pixels, size=samples_per_file, replace=False)
            else:
                sampled = pixels
                
            all_samples.append(sampled)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            continue

    if not all_samples:
        return np.array([])
        
    return np.concatenate(all_samples)

def solve_exposure_factor(source_samples, target_samples):
    """
    Finds the scalar k such that distribution of (source_samples * k) 
    best matches target_samples using Wasserstein distance.
    """
    # We optimize k to minimize Earth Mover's Distance
    # Since we want to darken, we can bound k in (0, 1].
    
    def loss(k):
        transformed = source_samples * k
        return wasserstein_distance(transformed, target_samples)
    
    print("Optimizing exposure factor (k)...")
    res = minimize_scalar(loss, bounds=(0.001, 1.0), method='bounded')
    return res.x

# ---------------------- MAIN SCRIPT ----------------------

def main():
    parser = ArgumentParser()
    parser.add_argument('--normal_dir', default="input/normal", help="Path to normal image directory")
    parser.add_argument('--dark_dir', default="input/underexp", help="Path to underexposed image directory")
    parser.add_argument('--outdir', default="output/fitv3_physics", help="Directory to save outputs")
    parser.add_argument('--img_outdir', default="simulated_underexposed_v3", help="Directory to save synthesized images")
    parser.add_argument('--sample_size', type=int, default=1_000_000, help="Number of pixels to sample for calibration")
    
    # Noise parameters ranges (randomized per image)
    parser.add_argument('--shot_noise_range', type=float, nargs=2, default=(50.0, 500.0), 
                        help="Range for shot noise scale (Lower = More Noise). E.g. 50-500")
    parser.add_argument('--read_noise_range', type=float, nargs=2, default=(0.001, 0.02),
                        help="Range for read noise sigma. E.g. 0.001-0.02")
    
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # 1. Calibration
    # Collect samples in Linear Space
    print("Collecting samples...")
    src_samples = collect_linear_samples(args.normal_dir, args.sample_size)
    tgt_samples = collect_linear_samples(args.dark_dir, args.sample_size)
    
    if len(src_samples) == 0 or len(tgt_samples) == 0:
        print("Error: No images found.")
        return

    # Fit Exposure
    best_k = solve_exposure_factor(src_samples, tgt_samples)
    print(f"Optimal Exposure Factor k: {best_k:.4f}")
    
    # Visualize Calibration
    plt.figure(figsize=(10, 6))
    # Plot CDFs
    # Sort for CDF
    sorted_src = np.sort(src_samples)
    sorted_tgt = np.sort(tgt_samples)
    sorted_trans = np.sort(src_samples * best_k)
    
    y_vals_src = np.arange(len(sorted_src)) / float(len(sorted_src) - 1)
    y_vals_tgt = np.arange(len(sorted_tgt)) / float(len(sorted_tgt) - 1)
    
    plt.plot(sorted_src, y_vals_src, label="Source (Linear)", linestyle='--')
    plt.plot(sorted_tgt, y_vals_tgt, label="Target (Underexposed)", linewidth=2)
    plt.plot(sorted_trans, y_vals_src, label=f"Transformed (k={best_k:.3f})", linestyle=':')
    
    plt.title(f"CDF Comparison (Linear Space)\nExposure Factor k={best_k:.3f}")
    plt.xlabel("Pixel Intensity (Linear)")
    plt.ylabel("CDF")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(args.outdir, "calibration_cdf.png"))
    plt.close()
    
    # 2. Generate Images
    print(f"\nGenerating synthetic images in {args.img_outdir}...")
    out_path = Path(args.img_outdir)
    out_path.mkdir(exist_ok=True, parents=True)
    
    normal_path = Path(args.normal_dir)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = [f for f in normal_path.rglob("*") if f.suffix.lower() in extensions]
    
    for img_file in tqdm(image_files):
        try:
            # Read
            img = img_as_float(io.imread(str(img_file)))
            if img.ndim == 2: img = color.gray2rgb(img)
            if img.shape[-1] == 4: img = color.rgba2rgb(img)
            
            # Pipeline
            # A. Linearize
            img_lin = to_linear(img)
            
            # B. Expose
            img_exp = img_lin * best_k
            
            # C. Noise
            # Randomize params per image for robustness
            s_scale = np.random.uniform(*args.shot_noise_range)
            r_sigma = np.random.uniform(*args.read_noise_range)
            
            img_noisy = add_sensor_noise(img_exp, shot_noise_scale=s_scale, read_noise_sigma=r_sigma)
            
            # D. Clip (Black level / Saturation)
            img_clipped = np.clip(img_noisy, 0, 1)
            
            # E. Develop (sRGB)
            img_out = to_srgb(img_clipped)
            
            # Save
            rel_path = img_file.relative_to(normal_path)
            save_path = out_path / rel_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            io.imsave(str(save_path), img_as_ubyte(img_out))
            
        except Exception as e:
            print(f"Failed {img_file.name}: {e}")

    print("Done.")

if __name__ == "__main__":
    main()

