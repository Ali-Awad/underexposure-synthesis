# Methodology: Color-Preserving Gamma Distribution Matching (FitV2)

## 1. Introduction
This section details the second proposed method, **FitV2**, which improves upon the baseline global fitting approach by operating in a decorrelated color space. While FitV1 applies gamma correction to RGB channels directly—often causing color shifts and saturation artifacts—FitV2 isolates luminance information to preserve the chromatic integrity of the source images.

## 2. Decorrelated Color Space Processing
To decouple brightness from chromaticity, we utilize the CIELAB ($L^*a^*b^*$) color space, which is perceptually uniform and explicitly separates luminance ($L^*$) from color information ($a^*, b^*$).

### 2.1. Color Space Transformation
Given an RGB source image $I_{src}$, we first transform it to the CIELAB space:

$$
(L, a, b) = \mathcal{T}_{RGB \to LAB}(I_{src})
$$

where $L$ represents the lightness channel normalized to $[0, 100]$. For our computations, we normalize $L$ to the range $[0, 1]$.

## 3. Optimization in LAB Space
We fit a global gamma parameter $\gamma_{lab}$ specifically for the $L$-channel. The optimization objective remains the minimization of the Mean Squared Error (MSE) between the transformed source luminance histogram and the target underexposed luminance histogram.

### 3.1. Histogram Warping
Instead of transforming every pixel during the optimization search (which is computationally expensive), we apply the transformation directly to the histogram domain. The probability mass of the source histogram is re-mapped according to the transfer function $T(L) = L^{\gamma}$:

$$
H_{trans} = \text{Rebin}(H_{norm}, T(\cdot))
$$

This efficient approximation allows for a dense grid search over the parameter space $\gamma \in [0.1, 5.0]$.

## 4. Analysis and Results
By applying the degradation only to the $L$-channel, FitV2 maintains the original hue and saturation relationships of the source image, resulting in more realistic synthesized underexposure compared to RGB-based methods.

### 4.1. Distribution Alignment
The alignment process demonstrates how the initially balanced luminance of normal images is compressed into the lower dynamic range to match the underexposed reference.

![Luminance Distribution Comparison](output/fitv2.1/distribution_comparison.png)
*Figure 1: Comparison of Luminance (L*) distributions. The source (blue) is transformed via the learned LAB gamma to create the synthetic distribution (purple), which closely aligns with the target underexposed distribution (red).*

### 4.2. Degradation Characteristics
The fitted curve for the LAB L-channel typically differs from the RGB gamma, as it accounts for perceptual lightness rather than linear intensity.

![Luminance Transfer Curve](output/fitv2.1/luminance_transfer_curve.png)
*Figure 2: The learned lightness transfer function in LAB space.*

## 5. Conclusion
FitV2 offers a significant improvement in perceptual quality by respecting color science principles. The streaming implementation ensures scalability, and the LAB-based processing prevents the "washed out" or "color-shifted" artifacts common in channel-independent RGB transformations.
