# Methodology: Perceptually-Optimized Gamma Matching (FitV3)

## 1. Introduction
The third method, **FitV3**, advances the synthesis approach by optimizing for deep perceptual similarity rather than low-level pixel statistics. While FitV1 and FitV2 align 1D luminance histograms, FitV3 seeks a global transformation that minimizes the distance between the deep feature distributions of the synthetic and real underexposed domains.

## 2. Perceptual Feature Space
Instead of operating in pixel space (RGB or LAB), we map images into a high-dimensional feature space using a pre-trained InceptionV3 network. This network, trained on ImageNet, encodes semantic and textural information that correlates well with human perception of image quality.

Let $\Phi(I)$ denote the activations from the penultimate pooling layer of the InceptionV3 network for an image $I$. We extract these features for both the transformed source dataset $\mathcal{D}_{syn}$ and the target underexposed dataset $\mathcal{D}_{under}$.

## 3. Optimization Objective: Fréchet Inception Distance (FID)
We formulate the optimization problem as finding the global gamma parameter $\gamma^*$ that minimizes the **Fréchet Inception Distance (FID)** between the synthetic and target domains.

FID measures the Wasserstein distance between two multivariate Gaussian distributions fitted to the feature embeddings:

$$
\text{FID}(\mathcal{D}_{syn}, \mathcal{D}_{under}) = \| \mu_{syn} - \mu_{under} \|_2^2 + \text{Tr}(\Sigma_{syn} + \Sigma_{under} - 2(\Sigma_{syn} \Sigma_{under})^{1/2})
$$

where $(\mu_{syn}, \Sigma_{syn})$ and $(\mu_{under}, \Sigma_{under})$ are the mean vectors and covariance matrices of the feature embeddings for the synthetic and underexposed datasets, respectively.

The optimization searches for:

$$
\gamma^* = \mathop{\arg \min}_{\gamma} \text{FID}(\{T(I; \gamma) \mid I \in \mathcal{D}_{norm}\}, \mathcal{D}_{under})
$$

where $T(I; \gamma)$ is the LAB-based gamma transformation defined in FitV2, enhanced with saturation preservation.

## 4. Saturation-Preserving Transformation
To further improve realism, FitV3 employs a modified transfer function. In standard LAB gamma correction, darkening the luminance $L$ without adjusting the chromaticity components ($a, b$) can lead to unnatural oversaturation in shadows. FitV3 scales the chromaticity proportional to the luminance reduction:

$$
L'_{out} = L_{in}^\gamma
$$
$$
(a'_{out}, b'_{out}) = (a_{in}, b_{in}) \cdot \sqrt{\frac{L'_{out}}{L_{in}}}
$$

This scaling mimics the physical phenomenon where color perception diminishes in low-light conditions.

## 5. Analysis and Results

### 5.1. FID Optimization Landscape
The optimization process evaluates the perceptual realism of the synthesized images across a range of gamma values. The minimum of the curve represents the parameter that produces images statistically most similar to the real underexposed dataset in terms of deep features.

![FID Optimization Landscape](output/fitv3/fid_optimization.png)
*Figure 1: The optimization landscape showing the FID score across the gamma search space. A lower FID indicates better perceptual alignment with the target domain.*

### 5.2. Learned Transfer Function
The optimal gamma $\gamma^*$ defines the global degradation curve.

![Luminance Transfer Curve](output/fitv3/luminance_transfer_curve.png)
*Figure 2: The learned luminance transfer function optimized for perceptual similarity.*

## 6. Comparison: FitV1 vs FitV2 vs FitV3

| Feature | FitV1 | FitV2 | FitV3 |
| :--- | :--- | :--- | :--- |
| **Optimization Space** | Pixel RGB (Histogram) | Pixel LAB (Histogram) | **Deep Feature Space (InceptionV3)** |
| **Transformation Space** | RGB | CIELAB | CIELAB + Saturation Scaling |
| **Degradation Model** | RGB Gamma | L-channel Gamma | L-channel Gamma + Chroma Scaling |
| **Strengths** | Simple, fast baseline. | Preserves color hue. | **Perceptually optimized**, handles saturation. |
| **Weaknesses** | Color shifts. | Unnatural saturation in shadows. | Computationally expensive optimization. |

FitV3 represents the most sophisticated global approach, leveraging deep learning metrics to find a degradation model that "looks" most like real underexposure, rather than just having the same histogram statistics.

