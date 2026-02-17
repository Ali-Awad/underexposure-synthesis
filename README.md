# Transform Underexposed Images

This project contains tools for analyzing and transforming underexposed images, including gamma correction fitting, physics-based simulation, and Frechet Inception Distance (FID) computation.

## Features

- **FitV1 (RGB Gamma)**: Basic gamma correction applied to RGB channels. Uses global histogram matching of weighted RGB luminance.
- **FitV2 (LAB Gamma)**: Improved gamma correction applied to the L-channel in LAB color space to preserve chromaticity. Uses streaming histogram matching.
- **FitV3 (FID-based)**: Optimize gamma to minimize FID between transformed normal and underexposed images for better perceptual matching.
- **FitV3 Physics (Physics-Based)**: Simulation of physical camera underexposure (Linearization -> Exposure Reduction -> Shot/Read Noise -> Clipping -> Development). Calibrates exposure factor using Wasserstein distance.
- **FID Computation**: Calculate Frechet Inception Distance between image sets to measure distribution similarity.

## Documentation

- [Methodology: FitV1 (RGB Gamma Matching)](fitv1_method.md)
- [Methodology: FitV2 (LAB Gamma Matching)](fitv2_method.md)

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Physics-Based Simulation (Recommended)

**FitV3 Physics (`fitv3_physics.py`)**: Synthesize realistically underexposed images using a physics-based camera pipeline.
```bash
python fitv3_physics.py --normal_dir input/normal --dark_dir input/underexp
```
Key arguments:
- `--shot_noise_range`: Range for shot noise scale (default: 50.0 500.0).
- `--read_noise_range`: Range for read noise sigma (default: 0.001 0.02).
- `--outdir`: Directory for analysis plots (CDF comparison).
- `--img_outdir`: Directory for saving generated images.

### Compute FID Score

Compute the Frechet Inception Distance between images in the `normal` and `underexp` folders:

```bash
python compute_fid.py --normal_dir normal --underexp_dir underexp
```

Optional arguments:
- `--batch_size`: Batch size for feature extraction (default: 50)
- `--max_images`: Maximum number of images to process from each folder (default: None, processes all)
- `--device`: Device to use - 'cuda' or 'cpu' (default: auto-detect)

Example:
```bash
python compute_fid.py --normal_dir normal --underexp_dir underexp --batch_size 32 --max_images 100
```

### Gamma Correction Fitting

**FitV1 (fitv1.py)**: Basic RGB-based gamma fitting.
```bash
python fitv1.py --normal-dir normal --underexposed-dir underexp --output-dir output_v1
```

**FitV2 (fitv2.py)**: LAB-based gamma fitting (better color preservation).
```bash
python fitv2.py --normal_dir normal --dark_dir underexp --outdir gamma_results
```
Note: `--dark_dir` should point to your underexposed images directory (e.g., `underexp`).

**FitV3 (fitv3.py)**: FID-based optimization (perceptually optimal).
```bash
python fitv3.py --normal_dir normal --underexp_dir underexp --outdir fid_results
```

Optional arguments for fitv3.py:
- `--gamma_range`: Range of gamma values to test (default: 0.1 10.0)
- `--gamma_steps`: Number of gamma values to test (default: 100)
- `--max_images`: Maximum number of images to use for optimization (default: 100)
- `--batch_size`: Batch size for feature extraction (default: 32)
- `--num_workers`: Number of parallel workers for image processing (default: 4)
- `--use_optimizer`: Use scipy optimizer instead of grid search (more efficient)

### Apply Fitted Gamma to New Images

**apply_gamma.py**: Apply a previously fitted gamma value from fitv3 to new images (uses improved color preservation):

```bash
# Load gamma from fitv3 results.txt and apply to images
python apply_gamma.py --results fid_results_improved/results.txt --input_dir normal --output_dir output

# Or use a specific gamma value directly
python apply_gamma.py --gamma 10.0 --input_dir normal --output_dir output
```

Optional arguments:
- `--num_workers`: Number of parallel workers (default: 4)
- `--no_preserve_saturation`: Disable color saturation preservation (default: enabled)

**apply_gamma_v2.py**: Apply a previously fitted gamma value from fitv2 to new images (uses fitv2's transformation method):

```bash
# Load gamma from fitv2 results.txt and apply to images
python apply_gamma_v2.py --results gamma_results/results.txt --input_dir normal --output_dir output

# Or use a specific gamma value directly
python apply_gamma_v2.py --gamma 2.5 --input_dir normal --output_dir output
```

Optional arguments:
- `--num_workers`: Number of parallel workers (default: 4)

## Visualization Tools

**Generate Comparison Grid (`generate_grid.py`)**: Create a grid figure comparing random images from Normal, GGM, DLM, and PDFO.

```bash
python generate_grid.py --n_images 5 --output comparison_grid.png
```

**Generate Input Comparison (`generate_input_grid.py`)**: Create a figure comparing random unpaired images from Normal and Underexposed datasets.

```bash
python generate_input_grid.py --n_images 5 --output input_comparison_grid.png
```

## Project Structure

- `normal/`: Directory containing normal exposure images
- `underexp/`: Directory containing underexposed images
- `compute_fid.py`: Script to compute FID between image sets
- `fitv1.py`: Basic RGB gamma fitting
- `fitv2.py`: LAB-based gamma fitting
- `fitv3.py`: FID-based gamma fitting
- `fitv3_physics.py`: Physics-based simulation of underexposure
- `apply_gamma.py`: Utility to apply fitted gamma from fitv3
- `apply_gamma_v2.py`: Utility to apply fitted gamma from fitv2
- `requirements.txt`: Python dependencies
- `fitv1_method.md`: Academic description of FitV1 method
- `fitv2_method.md`: Academic description of FitV2 method
- [Data Curation Methodology](curation_method.md): WACV dataset curation details.

## FID Score

The Frechet Inception Distance (FID) measures the similarity between two sets of images by:
1. Extracting features using a pre-trained Inception v3 model
2. Computing mean and covariance statistics for each set
3. Calculating the Frechet distance between the two multivariate Gaussian distributions

Lower FID scores indicate more similar image distributions.
