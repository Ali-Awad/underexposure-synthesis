# Quantitative Analysis

The following table presents the statistical comparison between the generated datasets and the real-world reference.

| Dataset | Mean Luminance | FID Score |
| :--- | :--- | :--- |
| **Real Underexposed** | 0.105 | 0.0 |
| **Normal** | 0.543 | 196.3 |
| **GGM** | 0.205 | 180.5 |
| **DLM** | 0.152 | 165.1 |
| **PDFO** | **0.063** | **145.1** |

**Metrics:**
- **Mean Luminance**: Average pixel intensity (0-1).
- **FID Score**: Fréchet Inception Distance measuring perceptual realism (Lower is better).
