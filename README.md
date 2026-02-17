# Underexposure Synthesis

A framework for synthetically generating realistic underexposed underwater imagery. We propose three degradation models of increasing sophistication that transform normally exposed images to match the luminance distribution of real underexposed data.

<p align="center">
  <img src="comparison_grid_cut.png" alt="Comparison of GGM, DLM, and PDFO outputs" width="800">
</p>

## Histogram Matching

The core idea: fit a gamma transformation so the luminance distribution of normal images matches that of real underexposed images.

| Before | Gamma Fitting | After |
| :---: | :---: | :---: |
| ![Initial](figures/initial_histograms.png) | ![Fitting](figures/gamma_fitting.png) | ![Final](figures/final_histogram_match.png) |

## Methods

| | GGM | DLM | PDFO |
| :--- | :--- | :--- | :--- |
| **Script** | `ggm.py` | `dlm.py` | `pdfo.py` |
| **Space** | RGB | CIELAB L-channel | Deep features (InceptionV3) |
| **Approach** | Histogram matching via global gamma on weighted RGB luminance | Gamma fitting on L-channel, preserving chromaticity | Minimize FID with saturation-preserving chroma scaling |

- **GGM** (Global Gamma Matching) -- Fast baseline. Fits gamma in RGB space.
- **DLM** (Decorrelated Luminance Matching) -- Operates in CIELAB to preserve hue.
- **PDFO** (Perceptual Deep Feature Optimization) -- Optimizes for perceptual realism via FID. Recommended.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

**Curate reference underexposed images:**
```bash
python curate_dataset.py --input_dir <source> --output_dir input/underexp
```

**Fit degradation model:**
```bash
python ggm.py  --normal-dir input/normal --underexposed-dir input/underexp --output-dir output/ggm
python dlm.py  --normal_dir input/normal --dark_dir input/underexp --outdir output/dlm
python pdfo.py --normal_dir input/normal --underexp_dir input/underexp --outdir output/pdfo
```

**Apply fitted gamma to new images:**
```bash
python apply_pdfo.py --results output/pdfo/results.txt --input_dir input/normal --output_dir synthesized
python apply_dlm.py  --results output/dlm/results.txt  --input_dir input/normal --output_dir synthesized
```

**Evaluate (FID):**
```bash
python compute_fid.py --normal_dir input/normal --underexp_dir input/underexp
```

**Visualize:**
```bash
python visualize_outputs.py --n_images 5 --output comparison.png
python visualize_inputs.py  --n_images 5 --output inputs.png
```

## Documentation

- [GGM Method](ggm_method.md) -- [DLM Method](dlm_method.md) -- [PDFO Method](pdfo_method.md)
- [Combined Overview](methods_combined.md) -- [Data Curation](curation_method.md)
