import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float, img_as_ubyte
from torchvision import transforms
from PIL import Image
from scipy import linalg
from tqdm import tqdm
from argparse import ArgumentParser
import glob
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
import warnings

# Suppress color space warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*color.*')

# FID computation functions
def get_inception_model():
    from torchvision.models import inception_v3, Inception_V3_Weights
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
    model.fc = torch.nn.Identity()
    if hasattr(model, 'AuxLogits') and model.AuxLogits is not None:
        model.AuxLogits.fc = torch.nn.Identity()
    model.eval()
    return model

def load_single_image_for_fid(img_path):
    """Load a single image and convert to tensor for FID computation."""
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    try:
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img)
        return img_tensor, True
    except Exception as e:
        return None, False

def load_images_for_fid(folder_path, max_images=None, num_workers=4):
    """Load images and convert to tensors for FID computation with parallel processing."""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
    
    if max_images:
        image_paths = image_paths[:max_images]
    
    images = []
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(tqdm(
                executor.map(load_single_image_for_fid, image_paths),
                total=len(image_paths),
                desc=f"Loading images from {os.path.basename(folder_path)}"
            ))
            for img_tensor, success in results:
                if success:
                    images.append(img_tensor)
    else:
        for img_path in tqdm(image_paths, desc=f"Loading images from {os.path.basename(folder_path)}"):
            img_tensor, success = load_single_image_for_fid(img_path)
            if success:
                images.append(img_tensor)
    
    if len(images) == 0:
        raise ValueError(f"No valid images found in {folder_path}")
    
    return torch.stack(images)

def get_activations(images, model, batch_size=50, device='cuda'):
    """Extract activations from Inception model."""
    model = model.to(device)
    model.eval()
    
    activations = []
    with torch.no_grad():
        for i in tqdm(range(0, len(images), batch_size), desc="Extracting features", leave=False):
            batch = images[i:i+batch_size].to(device)
            output = model(batch)
            if isinstance(output, tuple):
                output = output[0]
            activations.append(output.cpu().numpy())
    
    return np.concatenate(activations, axis=0)

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Calculate Frechet distance between two multivariate Gaussians."""
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"
    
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

def calculate_fid(activations1, activations2):
    """Calculate FID score between two sets of activations."""
    mu1 = np.mean(activations1, axis=0)
    sigma1 = np.cov(activations1, rowvar=False)
    
    mu2 = np.mean(activations2, axis=0)
    sigma2 = np.cov(activations2, rowvar=False)
    
    fid = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    return fid

# Improved gamma transformation with better color preservation
def compute_luminance(img):
    if img.ndim == 2:
        img = color.gray2rgb(img)
    elif img.shape[2] == 4:
        img = color.rgba2rgb(img)
        
    lab = color.rgb2lab(img)
    return lab[..., 0] / 100.0, lab

def apply_gamma_to_image_improved(img, gamma, preserve_saturation=True):
    """Apply gamma with better color preservation."""
    if img.ndim == 2:
        img = color.gray2rgb(img)
    elif img.shape[2] == 4:
        img = color.rgba2rgb(img)
        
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

def transform_single_image_for_fid(args):
    """Transform a single image with gamma - for parallel processing."""
    img_path, gamma = args
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        # Load as float
        img = img_as_float(io.imread(img_path))
        # Apply gamma with improved color preservation
        transformed_img = apply_gamma_to_image_improved(img, gamma, preserve_saturation=True)
        
        # Convert directly to tensor without uint8 conversion to avoid quantization
        # Use ToPILImage for proper conversion
        from torchvision.transforms import ToPILImage
        to_pil = ToPILImage()
        # Convert to tensor (0-1 range, CHW format)
        img_tensor_01 = torch.from_numpy(transformed_img.transpose(2, 0, 1)).float()
        img_pil = to_pil(img_tensor_01)
        
        # Apply standard transform
        img_tensor = transform(img_pil)
        return img_tensor, True
    except Exception as e:
        return None, False

def transform_images_for_fid(normal_dir, gamma, max_images=None, num_workers=4):
    """Transform normal images with gamma and prepare them for FID computation with parallel processing."""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(normal_dir, ext)))
    
    if max_images:
        image_paths = image_paths[:max_images]
    
    images = []
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            args_list = [(path, gamma) for path in image_paths]
            results = list(tqdm(
                executor.map(transform_single_image_for_fid, args_list),
                total=len(image_paths),
                desc=f"Transforming images (γ={gamma:.3f})",
                leave=False
            ))
            for img_tensor, success in results:
                if success:
                    images.append(img_tensor)
    else:
        for img_path in image_paths:
            img_tensor, success = transform_single_image_for_fid((img_path, gamma))
            if success:
                images.append(img_tensor)
    
    if len(images) == 0:
        raise ValueError(f"No valid images found in {normal_dir}")
    
    return torch.stack(images)

def fit_gamma_fid(normal_dir, underexp_dir, gamma_range=(0.1, 10.0), gamma_steps=100, 
                  max_images=None, batch_size=32, device='cuda', num_workers=4, use_optimizer=False):
    """Find gamma that minimizes FID between transformed normal and underexposed images."""
    # Force GPU usage
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. GPU is required for this script.")
    
    if device != 'cuda':
        print(f"Warning: Forcing GPU usage. Requested device '{device}' ignored.")
        device = 'cuda'
    
    print(f"Using device: {device} (GPU forced)")
    
    # Load Inception model
    print("Loading Inception v3 model...")
    model = get_inception_model()
    
    # Load and extract features from underexposed images (only once)
    print(f"\nLoading underexposed images and extracting features...")
    underexp_images = load_images_for_fid(underexp_dir, max_images, num_workers)
    print(f"Loaded {len(underexp_images)} underexposed images")
    
    print("Extracting features from underexposed images...")
    underexp_activations = get_activations(underexp_images, model, batch_size, device)
    print(f"Extracted features: {underexp_activations.shape}")
    
    if use_optimizer:
        # Use scipy optimization for better search
        from scipy.optimize import minimize_scalar
        
        print(f"\nUsing scipy optimization to find best gamma...")
        
        def fid_for_gamma(gamma):
            transformed_images = transform_images_for_fid(normal_dir, gamma, max_images, num_workers)
            transformed_activations = get_activations(transformed_images, model, batch_size, device)
            fid = calculate_fid(transformed_activations, underexp_activations)
            return fid
        
        result = minimize_scalar(
            fid_for_gamma, 
            bounds=gamma_range, 
            method='bounded',
            options={'maxiter': gamma_steps, 'xatol': 0.01}
        )
        
        best_gamma = result.x
        best_fid = result.fun
        
        # Also do a grid search for plotting
        gamma_vals = np.linspace(gamma_range[0], gamma_range[1], min(gamma_steps, 50))
        fid_scores = []
        for gamma in tqdm(gamma_vals, desc="Grid search for plotting"):
            transformed_images = transform_images_for_fid(normal_dir, gamma, max_images, num_workers)
            transformed_activations = get_activations(transformed_images, model, batch_size, device)
            fid = calculate_fid(transformed_activations, underexp_activations)
            fid_scores.append(fid)
    else:
        # Grid search
        gamma_vals = np.linspace(gamma_range[0], gamma_range[1], gamma_steps)
        fid_scores = []
        
        print(f"\nTesting {len(gamma_vals)} gamma values...")
        for gamma in tqdm(gamma_vals, desc="Optimizing gamma"):
            # Transform normal images with current gamma
            transformed_images = transform_images_for_fid(normal_dir, gamma, max_images, num_workers)
            
            # Extract features from transformed images
            transformed_activations = get_activations(transformed_images, model, batch_size, device)
            
            # Calculate FID
            fid = calculate_fid(transformed_activations, underexp_activations)
            fid_scores.append(fid)
        
        # Find best gamma
        best_idx = np.argmin(fid_scores)
        best_gamma = gamma_vals[best_idx]
        best_fid = fid_scores[best_idx]
    
    return best_gamma, best_fid, gamma_vals, fid_scores

def plot_fid_optimization(gamma_vals, fid_scores, best_gamma, best_fid, out_path):
    """Plot FID scores vs gamma values."""
    # Set style to match fitv1/fitv2
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'font.size': 12, 'figure.dpi': 300})
    
    plt.figure(figsize=(8, 6))
    plt.plot(gamma_vals, fid_scores, label="FID Score", color='green', linewidth=2)
    plt.axvline(best_gamma, color='red', linestyle='--', label=f"Optimal $\gamma$ = {best_gamma:.2f} (FID={best_fid:.1f})")
    plt.xlabel("Gamma ($\gamma$)")
    plt.ylabel("FID Score")
    plt.title("FID Optimization Landscape")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_transfer_curve(gamma, out_path):
    """Plot the learned transfer curve."""
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'font.size': 12, 'figure.dpi': 300})
    
    x_vals = np.linspace(0, 1, 256)
    y_vals = np.power(x_vals, gamma)
    plt.figure(figsize=(6, 6))
    plt.plot(x_vals, x_vals, '--', color='gray', label="Identity (No Change)")
    plt.plot(x_vals, y_vals, color='purple', linewidth=2, label=f"Transfer Function ($\gamma$={gamma:.2f})")
    plt.xlabel("Input Luminance ($L_{in}$)")
    plt.ylabel("Output Luminance ($L_{out}$)")
    plt.title("Fitted Luminance Transfer Curve")
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def transform_single_image_save(args):
    """Transform and save a single image - for parallel processing."""
    img_path, output_dir, gamma = args
    try:
        fname = os.path.basename(img_path)
        img = img_as_float(io.imread(img_path))
        out_img = apply_gamma_to_image_improved(img, gamma, preserve_saturation=True)
        io.imsave(os.path.join(output_dir, fname), img_as_ubyte(out_img))
        return True
    except Exception as e:
        return False

def transform_and_save_images(input_dir, output_dir, gamma, num_workers=4):
    """Transform and save images with the given gamma using parallel processing."""
    os.makedirs(output_dir, exist_ok=True)
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            args_list = [(path, output_dir, gamma) for path in image_paths]
            results = list(tqdm(
                executor.map(transform_single_image_save, args_list),
                total=len(image_paths),
                desc=f"Applying gamma={gamma:.3f}"
            ))
    else:
        for img_path in tqdm(image_paths, desc=f"Applying gamma={gamma:.3f}"):
            transform_single_image_save((img_path, output_dir, gamma))

def main():
    parser = ArgumentParser(description='Fit gamma to minimize FID between normal and underexposed images')
    parser.add_argument('--normal_dir', required=True, help="Path to normal image directory")
    parser.add_argument('--underexp_dir', required=True, help="Path to underexposed image directory")
    parser.add_argument('--outdir', default="output/fitv3", help="Directory to save outputs")
    parser.add_argument('--max_images', type=int, default=100, 
                       help="Max images to use for optimization (default: 100, None = all)")
    parser.add_argument('--gamma_range', type=float, nargs=2, default=[0.1, 10.0],
                       help="Range of gamma values to test (default: 0.1 10.0)")
    parser.add_argument('--gamma_steps', type=int, default=100,
                       help="Number of gamma values to test (default: 100)")
    parser.add_argument('--batch_size', type=int, default=32,
                       help="Batch size for feature extraction (default: 32)")
    parser.add_argument('--num_workers', type=int, default=4,
                       help="Number of parallel workers for image processing (default: 4)")
    parser.add_argument('--use_optimizer', action='store_true',
                       help="Use scipy optimizer instead of grid search (more efficient)")
    args = parser.parse_args()
    
    # Handle None for max_images
    if args.max_images == 0:
        args.max_images = None
    
    os.makedirs(args.outdir, exist_ok=True)
    
    print("="*60)
    print("FID-based Gamma Optimization (Improved)")
    print("="*60)
    
    # Optimize gamma
    best_gamma, best_fid, gamma_vals, fid_scores = fit_gamma_fid(
        args.normal_dir,
        args.underexp_dir,
        gamma_range=tuple(args.gamma_range),
        gamma_steps=args.gamma_steps,
        max_images=args.max_images,
        batch_size=args.batch_size,
        device='cuda',  # Force GPU
        num_workers=args.num_workers,
        use_optimizer=args.use_optimizer
    )
    
    print(f"\n{'='*60}")
    print(f"Optimization Results:")
    print(f"  Best Gamma: {best_gamma:.4f}")
    print(f"  Best FID:   {best_fid:.4f}")
    print(f"{'='*60}\n")
    
    # Plot results
    plot_path = os.path.join(args.outdir, "fid_optimization.png")
    print(f"Saving optimization plot to {plot_path}...")
    plot_fid_optimization(gamma_vals, fid_scores, best_gamma, best_fid, plot_path)
    
    # Plot transfer curve
    curve_path = os.path.join(args.outdir, "luminance_transfer_curve.png")
    print(f"Saving transfer curve to {curve_path}...")
    plot_transfer_curve(best_gamma, curve_path)
    
    # Transform and save all images with best gamma
    output_dir = "simulated_underexposed_v3"
    print(f"\nTransforming and saving images with gamma={best_gamma:.4f}...")
    transform_and_save_images(args.normal_dir, output_dir, best_gamma, args.num_workers)
    
    # Save results to text file
    results_path = os.path.join(args.outdir, "results.txt")
    with open(results_path, 'w') as f:
        f.write("FID-based Gamma Optimization Results\n")
        f.write("="*60 + "\n\n")
        f.write(f"Best Gamma: {best_gamma:.6f}\n")
        f.write(f"Best FID:   {best_fid:.6f}\n\n")
        f.write(f"Gamma Range: {args.gamma_range[0]} to {args.gamma_range[1]}\n")
        f.write(f"Gamma Steps: {args.gamma_steps}\n")
        f.write(f"Max Images:  {args.max_images if args.max_images else 'All'}\n")
        f.write(f"Batch Size:  {args.batch_size}\n")
        f.write(f"Num Workers: {args.num_workers}\n")
        f.write(f"Used Optimizer: {args.use_optimizer}\n")
    
    print(f"\nResults saved to {results_path}")
    print(f"Transformed images saved to {output_dir}")

if __name__ == "__main__":
    main()
