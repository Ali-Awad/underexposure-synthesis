# Underexposure Synthesis

A progressive framework for synthetically generating realistic underexposed underwater imagery to bridge domain gaps in computer vision model training.

## Overview

Developing computer vision models for underwater environments is challenging due to the scarcity of high-quality annotated data, particularly for degraded conditions such as severe underexposure. In this work, we propose a progressive framework for synthetically generating realistic underexposed data to bridge this domain gap. We first introduce a rigorous multi-metric curation strategy to establish a ground-truth reference dataset of real underexposed images. We then propose three degradation modeling approaches of increasing sophistication:

- **RGB-Based Global Gamma Matching (GGM)** -- Global gamma correction applied to RGB channels, optimized via histogram alignment of weighted luminance.
- **Decorrelated Luminance Matching (DLM)** -- Gamma correction applied to the L-channel in CIELAB color space, preserving chromaticity while matching luminance distributions.
- **Perceptual Deep Feature Optimization (PDFO)** -- Optimization of gamma to minimize Frechet Inception Distance (FID) between transformed and real underexposed images using InceptionV3 features, with saturation-preserving chromaticity scaling.

The first two methods are based on histogram alignment in different color spaces, while PDFO leverages a pre-trained deep network to optimize for perceptual similarity. Qualitative and quantitative evaluations demonstrate that PDFO outperforms baseline methods, generating the closest luminance distribution to real-world data.

## Qualitative Comparison

<p align="center">
  <img src="comparison_grid_cut.png" alt="Comparison of GGM, DLM, and PDFO outputs" width="800">
</p>

*Comparison of synthesis methods. From left to right: Normal (Input), GGM, DLM, and PDFO. PDFO produces the most perceptually realistic underexposure, with natural color desaturation in low-light regions.*

## Quantitative Results

| Dataset | Mean Luminance | FID Score |
| :--- | :---: | :---: |
| **Real Underexposed** | 0.105 | 0.0 |
| Normal (no transform) | 0.543 | 196.3 |
| GGM | 0.205 | 180.5 |
| DLM | 0.152 | 165.1 |
| **PDFO** | **0.063** | **145.1** |

- **Mean Luminance**: Average pixel intensity (0--1 range).
- **FID Score**: Frechet Inception Distance measuring perceptual similarity to the real underexposed domain (lower is better).

## Installation

```bash
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- PyTorch >= 1.9.0
- torchvision >= 0.10.0
- NumPy, SciPy, Pillow, matplotlib, scikit-image, tqdm

## Usage

### 1. Data Curation (`extract_underexposed.py`)

Curate a reference set of real underexposed images using a multi-metric strategy (mean luminance, percentile, dark pixel ratio):

```bash
python extract_underexposed.py --input_dir <source_images> --output_dir input/underexp
```

### 2. Degradation Synthesis

**GGM** (`fitv1.py`) -- RGB-based global gamma matching:

```bash
python fitv1.py --normal-dir input/normal --underexposed-dir input/underexp --output-dir output/fitv1
```

**DLM** (`fitv2.py`) -- Decorrelated luminance matching in CIELAB space:

```bash
python fitv2.py --normal_dir input/normal --dark_dir input/underexp --outdir output/fitv2
```

**PDFO** (`fitv3.py`) -- Perceptual deep feature optimization (recommended):

```bash
python fitv3.py --normal_dir input/normal --underexp_dir input/underexp --outdir output/fitv3
```

Key arguments for `fitv3.py`:
- `--gamma_range`: Range of gamma values to search (default: 0.1 10.0)
- `--gamma_steps`: Number of gamma values to evaluate (default: 100)
- `--max_images`: Maximum images for optimization (default: 100)
- `--batch_size`: Batch size for InceptionV3 feature extraction (default: 32)
- `--use_optimizer`: Use scipy optimizer instead of grid search

### 3. Apply Fitted Gamma to New Images

Once a gamma value has been fitted, apply it to transform new images:

```bash
# From PDFO results
python apply_gamma.py --results output/fitv3/results.txt --input_dir input/normal --output_dir output/synthesized

# Or specify gamma directly
python apply_gamma.py --gamma 10.0 --input_dir input/normal --output_dir output/synthesized
```

For DLM-style transformation:

```bash
python apply_gamma_v2.py --results output/fitv2/results.txt --input_dir input/normal --output_dir output/synthesized
```

### 4. Compute FID Score

Evaluate the perceptual distance between two image sets:

```bash
python compute_fid.py --normal_dir input/normal --underexp_dir input/underexp --batch_size 32
```

### 5. Visualization

Generate comparison grids:

```bash
# Output comparison grid (Normal vs GGM vs DLM vs PDFO)
python generate_grid.py --n_images 5 --output comparison_grid.png

# Input comparison grid (Normal vs Underexposed)
python generate_input_grid.py --n_images 5 --output input_comparison_grid.png
```

## Methods

### GGM: RGB-Based Global Gamma Matching

Fits a global gamma parameter by minimizing the L2 distance between the luminance histogram of gamma-transformed normal images and the reference underexposed histogram. Operates directly on weighted RGB luminance. Fast but introduces color shifts.

### DLM: Decorrelated Luminance Matching

Improves upon GGM by operating in the CIELAB color space, applying gamma correction only to the L-channel while preserving the chromaticity channels (a, b). Produces more natural colors but can yield unnatural saturation in deep shadows.

### PDFO: Perceptual Deep Feature Optimization

Optimizes gamma by minimizing the Frechet Inception Distance between the deep feature distributions (InceptionV3) of synthesized and real underexposed images. Includes saturation-preserving chromaticity scaling that mimics the physical loss of color perception in low-light conditions.

| Feature | GGM | DLM | PDFO |
| :--- | :--- | :--- | :--- |
| **Optimization Space** | Pixel RGB Histogram | Pixel LAB Histogram | Deep Feature Space (InceptionV3) |
| **Transformation** | RGB Gamma | L-channel Gamma | L-channel Gamma + Chroma Scaling |
| **Color Handling** | Channel-independent | Preserves hue | Saturation-preserving |
| **Strengths** | Simple, fast | Preserves original hues | Perceptually optimized |
| **Weaknesses** | Color shifts | Oversaturated shadows | Computationally expensive |

## Documentation

- [GGM Methodology](fitv1_method.md)
- [DLM Methodology](fitv2_method.md)
- [PDFO Methodology](fitv3_method.md)
- [Combined Methods Overview](methods_combined.md)
- [Data Curation Methodology](curation_method.md)

## Project Structure

```
├── fitv1.py                  # GGM: RGB-based global gamma matching
├── fitv2.py                  # DLM: Decorrelated luminance matching
├── fitv2_1.py                # DLM variant
├── fitv3.py                  # PDFO: Perceptual deep feature optimization
├── fitv3_physics.py          # Physics-based underexposure simulation
├── apply_gamma.py            # Apply fitted gamma (PDFO-style)
├── apply_gamma_v2.py         # Apply fitted gamma (DLM-style)
├── compute_fid.py            # FID score computation
├── extract_underexposed.py   # Underexposed image curation
├── calculate_all_metrics.py  # Comprehensive metric computation
├── calculate_stats.py        # Dataset statistics
├── generate_grid.py          # Output comparison grid
├── generate_input_grid.py    # Input comparison grid
├── requirements.txt          # Python dependencies
├── fitv1_method.md           # GGM methodology
├── fitv2_method.md           # DLM methodology
├── fitv3_method.md           # PDFO methodology
├── methods_combined.md       # Combined methods overview
├── curation_method.md        # Data curation methodology
└── quantitative_analysis.md  # Quantitative results
```
