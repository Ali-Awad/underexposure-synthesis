# Underexposed Data Curation

To create a high-quality dataset of underexposed images for training and evaluation, we employ a multi-metric curation strategy using `extract_underexposed.py`. This tool scans a source dataset (e.g., random USGS images) and extracts images that meet strict underexposure criteria.

## Methodology

The curation process merges the results of three complementary detection methods to ensure high recall of varying underexposure types (e.g., uniformly dark vs. low contrast):

1.  **Mean Luminance**: Selects images where the average pixel intensity is below a threshold.
    $$ \text{mean}(Y) < T_{mean} $$
    *(Default: $T_{mean} = 40$)*

2.  **Percentile**: Selects images where the $N$-th percentile of luminance is below a threshold.
    $$ P_{k}(Y) < T_{pct} $$
    *(Default: $k=10$, $T_{pct}=30$)*

3.  **Dark Pixel Ratio**: Selects images where a significant fraction of pixels are below a "dark" level.
    $$ \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}(Y_i < T_{dark}) > T_{ratio} $$
    *(Default: $T_{dark}=50$, $T_{ratio}=0.6$)*

By running the extractor in all three modes and merging the outputs, we construct a robust dataset. For our WACV submission, we curated **218 underexposed images** from a diverse set of random USGS imagery.

## Visualization

![Underexposed Curation Process](underexposed%20_curation.png)

*Figure: Visualization of the curation process. The plot illustrates the distribution of luminance properties in the source dataset and highlights the decision boundaries for the three detection metrics.*






