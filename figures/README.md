# Figure scripts and inputs

From the repository root, install the plotting dependencies:

```bash
python -m pip install -r figures/requirements-figures.txt
python -X utf8 figures/fig_s02_landsat_counts.py --help
```

Use Times New Roman for layout closest to the paper. For Fig. S24, pass the bold font file via `--bold-font` if it is not found automatically. The plotting scripts require prepared inputs. The repository includes [`Raw_data.csv`](../Raw_data.csv), but does not include study rasters or intermediate plotting data. `CN` and `US` refer to NEC and NA in the input files.

| Final figure | Script | Input and output scope |
| --- | --- | --- |
| Fig. 6 | `fig06_partition_selection.py` | Draws the four structural-feasibility panels using the reported aggregate values. |
| Fig. 8 | `fig08_partition_accuracy.py` | Draws partition-level R² and RMSE using the six rows of prepared model and baseline metrics. Does not train or reroute models. |
| Fig. 13 | `fig13_soc_profiles_and_boxes.py` | For each region, a 2016–2020 profile CSV and seven-period box statistics. Draws the latitude and longitude profiles and the box plots, not the GIS map panels. Box statistics use the seven-period common valid cropland mask. |
| Fig. 14 | `fig14_soc_change_bars.py` | Regional summary JSON with `loss_pct`, `gain_pct`, `mean_change`, and seven `bin_pct` values. Bins are left-closed and right-open with cut points −10, −5, −2, 2, 5, and 10 Mg C ha⁻¹. Use endpoint differences on the seven-period common valid cropland mask. Draws the bar panels, not the GIS maps. |
| Fig. 15 | `fig15_uncertainty_histogram.py` | Final regional 2016–2020 inter-fold SD GeoTIFF. Draws each regional histogram, not the GIS maps. |
| Fig. 18 | `fig18_soc_uncertainty.py` | Prepared 2016–2020 paired sampled pixel SOC stocks and inter-fold SD. Draws the eight-panel plot before manuscript cropping. |
| Fig. S2 | `fig_s02_landsat_counts.py` | Yearly counts of selected Landsat scenes and OLI scenes. |
| Fig. S19 | `fig_s19_terrain_distance.py` | Sampled pixel slope, nearest training-sample distance, and inter-fold SD. Draws the two panel pairs before page assembly. |
| Fig. S20 | `fig_s20_slope_threshold.py` | JSON `convergence`: each region maps to `[rows, region_label]`; a row is `[threshold_label, count, r_slope, r_distance, r_SOC]`. |
| Fig. S21 | `fig_s21_distance_bins.py` | JSON `binned`: each region maps to `[bin_labels, counts, means, SDs, region_label]`. |
| Fig. S23 | `fig_s23_sampling_density.py` | Prepared sample coordinates and split indicator, final partition rasters, and regional boundary layers. Uses the study's reported partition densities. |
| Fig. S24 | `fig_s24_holdout_variability.py` | Held-out measured SOC stock and its inter-fold prediction SD. |
| Fig. S25 | `fig_s25_external_profiles.py` | External matched observed/predicted stocks and locations, plus regional boundaries and mask rasters. |
| Fig. S26 | `fig_s26_literature_validation.py` | Literature and map-derived stock and change pair CSVs. Redraws (a) and (c); requires the original plate for the unchanged Hailun panel (b). |
| Fig. S27 | `fig_s27_map_panels.py`, `fig_s27_trajectories.py` | Draws (a)–(l) from an aligned four-window stack ordered as UGMM-MoE-CNNLSTM (2016–2020), ML-CNN (2017–2021), and static SoilGrids 2.0. Draws (m)–(p) from seven-period summaries for the central 2 × 2 km cores; `mean_fold_SD` is the mean of the pixel-level ten-fold prediction SD, not the SD of the core-mean prediction across folds. Does not assemble the final composite plate. |

Run a script with `--help` for the command syntax and column names. Use `python -X utf8` on Windows if the console encoding cannot display the scientific symbols. Font and rendering-library versions can affect text metrics and PNG dimensions.
