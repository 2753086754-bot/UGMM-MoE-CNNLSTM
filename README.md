# Selected model components and figure scripts for the Mollisol topsoil SOC stock mapping study

This repository provides selected source modules for inspection of the manuscript's model structure and scripts for selected manuscript and supplementary figures. See [the figure index](figures/README.md) for plotting inputs and dependencies.

## Source modules for inspection

| File | Scope |
| --- | --- |
| `src/module5_model.py` | The Spatial CNN, bidirectional LSTM, temporal attention, and surface prediction head. Inspect `predict_surface_only` for the surface-stock output. The study selected 27 spatial channels on a 5 × 5 patch and supplied a 12 × 6 climate tensor; the generic constructor defaults are not the final study settings. The legacy deep-output branch in this shared class was not used in the study's topsoil prediction. |
| `src/ablation_e3_enriched_climate.py` | Derivation of six monthly climate channels from temperature and precipitation, plus the dataset adapter and optional log target transformation. The fixed climatology tensors are prepared upstream. |
| `src/module4_dataset.py` | Shared dataset and channel-wise scaling utilities. The generic dataset and split helpers are not the final experiment driver. |
| `src/module9_evaluation.py` | Basic metrics and SOC-band summaries. `compute_cv_uncertainty` summarizes fold-wise scores; it does not calculate the pixel-wise ten-fold prediction SD in the manuscript. Other legacy helpers are not evidence of additional reported analyses. |

These modules are for code inspection; this is not an end-to-end reproduction package. Some internal dependencies and the raster inference scripts are not included. The plotting scripts take prepared summaries, model outputs, or aligned rasters. They do not train the model, generate the seven 30-m maps, or reproduce the validation experiments from raw inputs.

[`Raw_data.csv`](Raw_data.csv) contains 4,046 sample records with three columns: `X` (longitude), `Y` (latitude), and `SOCD (MgC/ha)` (0–20 cm SOC stock). Coordinates are in decimal degrees (WGS 84). The stock values are the calculated L0 baseline labels described in manuscript Section 2.2 and Supplementary Table S7, not direct stock measurements. Sampling dates, period labels, region labels, sample IDs, and modeling-pool/hold-out indicators are not included. The CSV alone cannot reproduce time-matched analyses or the sample split shown in Fig. S23.

Other input datasets, model checkpoints, and SOC raster products are not included.
