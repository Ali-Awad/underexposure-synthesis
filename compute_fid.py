import os
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from scipy import linalg
from tqdm import tqdm
from argparse import ArgumentParser
import glob

# Load Inception v3 model for feature extraction
def get_inception_model():
    from torchvision.models import inception_v3, Inception_V3_Weights
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
    # Remove final classification layer to get features
    model.fc = torch.nn.Identity()
    # Also handle auxiliary classifier if present
    if hasattr(model, 'AuxLogits') and model.AuxLogits is not None:
        model.AuxLogits.fc = torch.nn.Identity()
    model.eval()
    return model

def load_images_from_folder(folder_path, max_images=None):
    """Load and preprocess images from a folder."""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
    
    if max_images:
        image_paths = image_paths[:max_images]
    
    transform = transforms.Compose([
        transforms.Resize((299, 299)),  # Inception v3 input size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    images = []
    for img_path in tqdm(image_paths, desc=f"Loading images from {os.path.basename(folder_path)}"):
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            images.append(img_tensor)
        except Exception as e:
            print(f"Warning: Could not load {img_path}: {e}")
            continue
    
    if len(images) == 0:
        raise ValueError(f"No valid images found in {folder_path}")
    
    return torch.stack(images), len(image_paths)

def get_activations(images, model, batch_size=50, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """Extract activations from Inception model."""
    model = model.to(device)
    model.eval()
    
    activations = []
    with torch.no_grad():
        for i in tqdm(range(0, len(images), batch_size), desc="Extracting features"):
            batch = images[i:i+batch_size].to(device)
            # Inception v3 forward pass
            # Output will be the feature vector since we replaced fc with Identity
            output = model(batch)
            # Handle tuple output (main, aux) - take main output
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
    
    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # Numerical error might give slight imaginary component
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

def main():
    parser = ArgumentParser(description='Compute FID between images in normal and underexp folders')
    parser.add_argument('--normal_dir', type=str, default='normal', 
                       help='Path to normal image directory')
    parser.add_argument('--underexp_dir', type=str, default='underexp',
                       help='Path to underexposed image directory')
    parser.add_argument('--batch_size', type=int, default=50,
                       help='Batch size for feature extraction')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum number of images to process from each folder')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu). Auto-detected if not specified')
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Load Inception model
    print("Loading Inception v3 model...")
    model = get_inception_model()
    
    # Load images
    print(f"\nLoading images from {args.normal_dir}...")
    normal_images, n_normal = load_images_from_folder(args.normal_dir, args.max_images)
    print(f"Loaded {n_normal} images from normal folder")
    
    print(f"\nLoading images from {args.underexp_dir}...")
    underexp_images, n_underexp = load_images_from_folder(args.underexp_dir, args.max_images)
    print(f"Loaded {n_underexp} images from underexp folder")
    
    # Extract features
    print("\nExtracting features from normal images...")
    normal_activations = get_activations(normal_images, model, args.batch_size, device)
    
    print("\nExtracting features from underexposed images...")
    underexp_activations = get_activations(underexp_images, model, args.batch_size, device)
    
    # Calculate FID
    print("\nCalculating FID score...")
    fid_score = calculate_fid(normal_activations, underexp_activations)
    
    print(f"\n{'='*60}")
    print(f"FID Score: {fid_score:.4f}")
    print(f"{'='*60}")
    print(f"Normal images processed: {len(normal_activations)}")
    print(f"Underexposed images processed: {len(underexp_activations)}")
    
    return fid_score

if __name__ == "__main__":
    main()

