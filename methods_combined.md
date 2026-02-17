# Methodology: Progressive Global Degradation Modeling

## 1. Introduction
We propose a progressive series of methods to synthetically generate underexposed imagery from a source domain of normally exposed images. The primary objective is to model the global degradation characteristics of underexposure by aligning the statistical properties of the source domain with those of a target real-world underexposed domain. We present three iterations of our approach: **Method I (RGB-GGM)**, **Method II (DLM)**, and **Method III (PDFO)**.

## 2. Method I: RGB-Based Global Gamma Matching (RGB-GGM)
This baseline method (formerly FitV1) posits that the degradation process of underexposure can be approximated by a global non-linear power-law transformation applied to pixel intensity in RGB space.

### 2.1. Formulation
For every image $I$, we extract the scalar luminance channel $L$ as a weighted sum of the linear RGB channels:
$$
L(x, y) = 0.2126 \cdot R + 0.7152 \cdot G + 0.0722 \cdot B
$$

We seek an optimal global parameter $\gamma^*$ that minimizes the $L_2$ distance between the histogram of the transformed source luminance ($H_{norm}$) and the target reference histogram ($H_{under}$):
$$
\gamma^* = \mathop{\arg \min}_{\gamma} \| H(L_{norm}^\gamma) - H_{under} \|_2
$$

### 2.2. Analysis
While computationally efficient, applying gamma correction directly to RGB channels alters color ratios, often leading to unnatural saturation shifts and "washing out" of chromaticity.

![FitV1 Distribution](output/fitv1/distribution_comparison.png)
*Figure 1: Method I (RGB-GGM) Luminance Alignment. The source (blue) is transformed to match the target (red).*

![FitV1 Transfer Curve](output/fitv1/luminance_transfer_curve.png)
*Figure 2: Method I (RGB-GGM) Learned Transfer Function showing the non-linear mapping applied to RGB channels.*

## 3. Method II: Decorrelated Luminance Matching (DLM)
To address the color artifacts of the baseline, Method II (formerly FitV2) operates in a decorrelated color space.

### 3.1. Formulation
We utilize the CIELAB ($L^*a^*b^*$) color space to explicitly separate luminance ($L^*$) from color information ($a^*, b^*$). Given an RGB source image $I_{src}$, we transform it to CIELAB:
$$
(L, a, b) = \mathcal{T}_{RGB \to LAB}(I_{src})
$$

We fit a global gamma parameter $\gamma_{lab}$ specifically for the $L$-channel, keeping the chromaticity channels $a$ and $b$ unchanged. This ensures that the global brightness distribution matches the target domain while preserving the original hue and saturation relationships.

### 3.2. Analysis
By isolating the L-channel, this method produces more realistic results than Method I but can lead to unnatural saturation in deep shadows, as it does not account for the perceptual loss of color in low-light conditions.

![FitV2 Distribution](output/fitv2.1/distribution_comparison.png)
*Figure 3: Method II (DLM) Luminance Alignment. Note the smoother distribution compared to Method I due to decorrelated processing.*

![FitV2 Transfer Curve](output/fitv2.1/luminance_transfer_curve.png)
*Figure 4: Method II (DLM) Learned Transfer Function applied to the L-channel.*

## 4. Method III: Perceptual Deep Feature Optimization (PDFO)
Method III (formerly FitV3) advances the synthesis approach by optimizing for deep perceptual similarity rather than low-level pixel statistics.

### 4.1. Deep Feature Space Optimization
Instead of aligning 1D histograms, we map images into a high-dimensional feature space using a pre-trained InceptionV3 network. We minimize the **Fréchet Inception Distance (FID)** between the synthetic and target domains:
$$
\gamma^* = \mathop{\arg \min}_{\gamma} \text{FID}(\{T(I; \gamma) \mid I \in \mathcal{D}_{norm}\}, \mathcal{D}_{under})
$$

### 4.2. Saturation-Preserving Transformation
To further improve realism and address the saturation issues of Method II, we employ a modified transfer function that scales chromaticity proportional to the luminance reduction:
$$
(a'_{out}, b'_{out}) = (a_{in}, b_{in}) \cdot \sqrt{\frac{L'_{out}}{L_{in}}}
$$

### 4.3. Analysis
This method leverages deep learning metrics to find a degradation model that maximizes perceptual realism, rather than just statistical alignment.

![FitV3 Optimization Landscape](output/fitv3/fid_optimization.png)
*Figure 5: Method III (PDFO) Optimization Landscape. The curve shows the FID score across gamma values.*

![FitV3 Transfer Curve](output/fitv3/luminance_transfer_curve.png)
*Figure 6: Method III (PDFO) Learned Transfer Function.*

## 5. Comparative Summary

Table 1 summarizes the key distinctions between the three proposed methods.

| Feature | Method I (RGB-GGM) | Method II (DLM) | Method III (PDFO) |
| :--- | :--- | :--- | :--- |
| **Optimization Space** | Pixel RGB (Histogram) | Pixel LAB (Histogram) | **Deep Feature Space (InceptionV3)** |
| **Transformation Space** | RGB | CIELAB | CIELAB + Saturation Scaling |
| **Degradation Model** | RGB Gamma | L-channel Gamma | L-channel Gamma + Chroma Scaling |
| **Strengths** | Simple, fast computation. | Preserves original hues. | **Perceptually optimized**, handles saturation. |
| **Weaknesses** | Color shifts, unnatural saturation. | Unnatural saturation in deep shadows. | Computationally expensive optimization. |
