# Methodology: Global Gamma Distribution Matching (FitV1)

## 1. Introduction
This section details the first proposed method, denoted as **FitV1**, for synthetically generating underexposed imagery from a source domain of normally exposed images. The primary objective is to model the global degradation characteristics of underexposed photography by aligning the luminance distribution of the source domain with that of a target underexposed domain.

## 2. Global Gamma Fitting Formulation
We posit that the degradation process of underexposure can be approximated by a global non-linear power-law transformation, commonly known as gamma correction. Let $\mathcal{D}_{norm}$ be the set of normally exposed source images and $\mathcal{D}_{under}$ be the set of real-world underexposed reference images.

### 2.1. Luminance Extraction
For every image $I \in \mathcal{D}$, we first extract the luminance channel $L$ to isolate brightness information from chromaticity. The luminance $L(x, y)$ at pixel $(x, y)$ is computed as a weighted sum of the RGB channels:

$$
L(x, y) = 0.2126 \cdot R(x, y) + 0.7152 \cdot G(x, y) + 0.0722 \cdot B(x, y)
$$

where pixel values are normalized to the range $[0, 1]$.

### 2.2. Distribution Modeling
We aggregate the luminance values across the entire datasets $\mathcal{D}_{norm}$ and $\mathcal{D}_{under}$ to construct global probability density functions (PDFs). Let $H_{norm}$ and $H_{under}$ represent the normalized histograms of luminance values for the normal and underexposed datasets, respectively. These histograms serve as empirical approximations of the underlying luminance distributions $P(L_{norm})$ and $P(L_{under})$.

### 2.3. Optimization Objective
We seek an optimal global parameter $\gamma^*$ that, when applied to the source luminance distribution, minimizes the statistical divergence from the target distribution. The transformation is defined as:

$$
L'_{norm} = L_{norm}^{\gamma}
$$

The optimization problem is formulated as minimizing the $L_2$ distance (Euclidean norm) between the histogram of the transformed source luminance $H(L_{norm}^\gamma)$ and the target reference histogram $H_{under}$:

$$
\gamma^* = \mathop{\arg \min}_{\gamma \in [\gamma_{min}, \gamma_{max}]} \| H(L_{norm}^\gamma) - H_{under} \|_2
$$

where the search space for $\gamma$ is bounded by $[\gamma_{min}, \gamma_{max}]$ (defaulting to $[0.5, 4.0]$).

## 3. Analysis and Visualization
To validate the effectiveness of the proposed method, we analyze the distribution alignment and the characteristics of the learned degradation function.

### 3.1. Distribution Alignment
The core premise of our approach is that matching global luminance statistics is sufficient for synthesizing realistic exposure artifacts. We visualize this alignment by comparing three distributions:
1.  **Source (Normal)**: Typically exhibits a balanced spread across the dynamic range.
2.  **Target (Underexposed)**: Heavily skewed towards zero (shadows).
3.  **Transformed Source**: The source distribution after applying the optimal gamma correction. A successful alignment demonstrates significant overlap between this transformed distribution and the target underexposed distribution.

![Luminance Distribution Comparison](output/fitv1/distribution_comparison.png)
*Figure 1: Comparison of luminance distributions. The source (blue) is transformed via the learned gamma to create the synthetic distribution (purple), which closely aligns with the target underexposed distribution (red).*

### 3.2. Fitted Luminance Curve
The optimal parameter $\gamma^*$ defines the global transfer function $T(L) = L^{\gamma^*}$. We visualize this function to interpret the learned degradation:
-   A value of $\gamma^* > 1$ indicates a compression of mid-tones into shadows, characteristic of underexposure.
-   The curvature of the function reveals the severity of the degradation simulated by the model.

![Luminance Transfer Curve](output/fitv1/luminance_transfer_curve.png)
*Figure 2: The fitted luminance transfer function. The curve shows the non-linear mapping from input luminance to output luminance, illustrating the severe compression of brightness.*

## 4. Implementation Details
The optimization is performed via a discrete grid search over the parameter space. Once $\gamma^*$ is determined, it represents the global degradation function. This scalar transformation is then applied pixel-wise to the RGB channels of all images in the source domain $\mathcal{D}_{norm}$ to generate the synthetic dataset $\mathcal{D}_{syn}$:

$$
I_{syn}(x, y) = (I_{norm}(x, y))^{\gamma^*}
$$

FitV1 provides a baseline approach by assuming a uniform degradation model across the entire dataset. While computationally efficient, it assumes that a single global parameter can sufficiently capture the variance of exposure conditions found in real-world data.
