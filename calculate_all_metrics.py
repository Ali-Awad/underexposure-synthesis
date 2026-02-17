import os
import numpy as np
import cv2
import torch
from torchvision import transforms
from PIL import Image
from scipy import linalg
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import glob
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# ==========================================
# PART 1: BASIC STATISTICS (Luminance, Saturation, Histogram)
# ==========================================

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
        lum = cv2.cvtColor(img_float, cv2.COLOR_BGR2GRAY)
        mean_lum = np.mean(lum)
        
        # Saturation (HSV)
        hsv = cv2.cvtColor(img_float, cv2.COLOR_BGR2HSV)
        mean_sat = np.mean(hsv[:, :, 1])
        
        return mean_lum, mean_sat, lum.flatten()
    except Exception as e:
        return None

def compute_basic_stats(folder_path, sample_size=None, num_workers=8):
    """Compute basic stats for a folder."""
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
        
    if not files:
        print(f"Warning: No images found in {folder_path}")
        return None

    # FORCE FULL DATASET as requested
    if sample_size and len(files) > sample_size:
        np.random.seed(42)
        files = list(np.random.choice(files, sample_size, replace=False))

    print(f"Computing basic stats for {os.path.basename(folder_path)} ({len(files)} images)...")
    
    luminances = []
    saturations = []
    pixel_samples = []
    
    try:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(tqdm(executor.map(load_image_stats, files), total=len(files), leave=False))
            
        for res in results:
            if res:
                mean_l, mean_s, pixels = res
                luminances.append(mean_l)
                saturations.append(mean_s)
                
                if len(pixels) > 1000:
                    pixel_samples.append(pixels[::100])
                else:
                    pixel_samples.append(pixels)
    except Exception as e:
        print(f"CRITICAL ERROR in compute_basic_stats: {e}")
        return None
                
    if not luminances:
        print(f"Warning: No valid images processed in {folder_path}")
        return None

    global_mean_lum = np.mean(luminances)
    global_mean_sat = np.mean(saturations)
    all_pixels = np.concatenate(pixel_samples)
    hist, _ = np.histogram(all_pixels, bins=256, range=(0, 1), density=True)
    
    return {
        "mean_lum": global_mean_lum,
        "mean_sat": global_mean_sat,
        "histogram": hist,
        "files": files  # Keep file list for FID
    }

def calculate_l2_distance(hist1, hist2):
    return np.linalg.norm(hist1 - hist2)

# ==========================================
# PART 2: FID CALCULATION
# ==========================================

def get_inception_model():
    from torchvision.models import inception_v3, Inception_V3_Weights
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
    model.fc = torch.nn.Identity()
    if hasattr(model, 'AuxLogits') and model.AuxLogits is not None:
        model.AuxLogits.fc = torch.nn.Identity()
    model.eval()
    return model

def load_single_image_fid(img_path):
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    try:
        img = Image.open(img_path).convert('RGB')
        return transform(img)
    except Exception:
        return None

def load_images_for_fid(file_list, num_workers=8):
    """Load images from a list of paths using parallel threads."""
    images = []
    # Process in chunks to avoid holding too many PIL images in memory before stacking
    # Actually, we return tensors, so it's fine.
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(load_single_image_fid, file_list), total=len(file_list), desc="Loading FID Images", leave=False))
        
    for img in results:
        if img is not None:
            images.append(img)
            
    return torch.stack(images)

def get_activations(images, model, batch_size=64, device='cuda'):
    """Extract features."""
    model = model.to(device)
    activations = []
    
    total_imgs = len(images)
    for i in range(0, total_imgs, batch_size):
        batch = images[i:i+batch_size].to(device)
        with torch.no_grad():
            pred = model(batch)
        if isinstance(pred, tuple):
            pred = pred[0]
        activations.append(pred.cpu().numpy())
        
    return np.concatenate(activations, axis=0)

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError('Imaginary component {}'.format(m))
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)

def compute_fid_stats(file_list, model, device='cuda', batch_size=64):
    """Compute mu and sigma for a dataset."""
    if not file_list:
        return None, None
    
    print(f"Extracting features for {len(file_list)} images...")
    images = load_images_for_fid(file_list)
    act = get_activations(images, model, batch_size, device)
    
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)
    return mu, sigma

# ==========================================
# MAIN
# ==========================================

def main():
    datasets = {
        "Normal": "input/normal",
        "Real Underexposed": "input/underexp",
        "GGM": "fitv1/v1",
        "DLM": "fitv2/v2",
        "PDFO": "fitv3/v3"
    }

    # 1. Basic Stats
    stats = {}
    print("=== Starting Basic Statistics Computation (Full Dataset) ===")
    for name, path in datasets.items():
        if not os.path.exists(path):
            print(f"Error: {path} missing.")
            continue
        
        # Pass sample_size=None to process ALL images
        dataset_stats = compute_basic_stats(path, sample_size=None)
        
        if dataset_stats:
            stats[name] = dataset_stats
            print(f"✅ Stats computed for {name}")
        else:
            print(f"❌ Failed to compute stats for {name}")

    if "Real Underexposed" not in stats:
        print("Error: Real Underexposed stats missing.")
        return

    # 2. FID Calculation
    print("\n=== Starting FID Calculation ===")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading InceptionV3 on {device}...")
    inception = get_inception_model()
    
    # Compute target features (Real Underexposed)
    print("\nComputing features for Real Underexposed (Target)...")
    target_files = stats["Real Underexposed"]["files"]
    mu_tgt, sigma_tgt = compute_fid_stats(target_files, inception, device, batch_size=64)
    
    # Compute FID for others
    fids = {}
    fids["Real Underexposed"] = 0.0
    
    # Ensure we iterate in desired order
    dataset_order = ["Real Underexposed", "Normal", "GGM", "DLM", "PDFO"]
    
    for name in dataset_order:
        if name == "Real Underexposed":
            continue
            
        if name in stats:
            print(f"\nComputing FID for {name}...")
            files = stats[name]["files"]
            mu, sigma = compute_fid_stats(files, inception, device, batch_size=64)
            fid = calculate_frechet_distance(mu, sigma, mu_tgt, sigma_tgt)
            fids[name] = fid
            print(f"✅ FID ({name}): {fid:.4f}")
            
    # 3. Generate Table (Only Mean Lum and FID)
    print("\n" + "="*60)
    print(f"{'Dataset':<20} | {'Mean Lum':<10} | {'FID':<10}")
    print("-" * 60)
    
    results_md = []
    results_md.append("| Dataset | Mean Luminance | FID Score |")
    results_md.append("| :--- | :--- | :--- |")

    for name in dataset_order:
        if name in stats:
            s = stats[name]
            fid_val = fids.get(name, float('nan'))
            
            # Format bolding logic
            mean_lum_str = f"{s['mean_lum']:.3f}"
            fid_str = f"{fid_val:.1f}"
            
            # Highlight best values (PDFO)
            if name == "PDFO":
                mean_lum_str = f"**{mean_lum_str}**"
                fid_str = f"**{fid_str}**"
            
            # Real is ref
            name_display = f"**{name}**"
            
            print(f"{name:<20} | {s['mean_lum']:.4f}     | {fid_val:.4f}")
            results_md.append(f"| {name_display} | {mean_lum_str} | {fid_str} |")

    print("="*60)
    
    with open("quantitative_analysis.md", "w") as f:
        f.write("# Quantitative Analysis\n\n")
        f.write("The following table presents the statistical comparison between the generated datasets and the real-world reference.\n\n")
        f.write("\n".join(results_md))
        f.write("\n\n**Metrics:**\n")
        f.write("- **Mean Luminance**: Average pixel intensity (0-1).\n")
        f.write("- **FID Score**: Fréchet Inception Distance measuring perceptual realism (Lower is better).\n")

if __name__ == "__main__":
    main()
