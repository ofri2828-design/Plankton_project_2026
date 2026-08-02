# Plankton_project_2026
Analysis pipeline for *"Spatio-temporal variability of phytoplankton and zooplankton off the coast of Michmoret"* — a study comparing coastal and offshore plankton communities across winter and spring, using EcoTaxa (automated image classification), traditional microscopy, and flow cytometry.
## Contents

| Script | Role |
|---|---|
| `comprehensive_plankton_analysis.py` | Core data-prep + stats library (manual microscopy) |
| `ecotaxa_comprehensive_analysis.py` | Core data-prep + stats library (EcoTaxa) |
| `combined_community_models.py` | NMDS ordination + PERMANOVA combining both methods → **Figure 6** |
| `comparative_visualizations_small_fraction.py` | EcoTaxa vs. manual comparison, 64–200 µm fraction → **Figures 4 & 5** |
| `comparative_visualizations.py` | EcoTaxa vs. manual comparison, full dataset (exploratory / supporting) |
| `fcm_chla_dual_axis_chart__1_.py` | Flow cytometry + chlorophyll *a* dual-axis chart → **Figure 2** |

## How the pieces fit together

`comprehensive_plankton_analysis.py` and `ecotaxa_comprehensive_analysis.py` are shared libraries — they hold the data-loading and statistics functions (`_prepare_data`, `_prepare_ecotaxa_data`, `robust_permanova`, `robust_permdisp`) that the other scripts import rather than reimplement.

```
comprehensive_plankton_analysis.py  ─┐
ecotaxa_comprehensive_analysis.py   ─┼─► combined_community_models.py
```

`combined_community_models.py` is the only script that models **Station, Method, and Season/Date together** in one ordination — it produces the PERMANOVA numbers reported in the paper (season 73.0%, date 83.8%, method 2.7% n.s., station 0.3% n.s.).

`comparative_visualizations_small_fraction.py` and `comparative_visualizations.py` are independent of the two library files above — each contains its own data loaders (`load_ecotaxa`, `load_manual`). The `_small_fraction` version restricts manual counts to the 64–200 µm fraction (matching the EcoTaxa size range) and adds the paired Wilcoxon signed-rank test described in Methods 2.4 — that's the version the paper's Figures 4 and 5 come from. The non-restricted version compares the two methods across the full size range and was used to sanity-check that pattern beyond the matched fraction.

`fcm_chla_dual_axis_chart__1_.py` is standalone.

## Script details

### `comprehensive_plankton_analysis.py`
Loads the manual microscopy counts (`Count_RawData` sheet), collapses raw taxon labels into coarser groups (e.g. all diatom morphotypes → `Diatomaceae`), and provides:
- `_prepare_data()` — cleaning, taxon grouping, size-fraction/date/station parsing
- `robust_permanova()` / `robust_permdisp()` — permutation-based PERMANOVA and dispersion test on Bray-Curtis distances
- Relative-abundance and diversity-index (Shannon / ENS) plotting
- Per-day PERMANOVA (`analyze_population_difference_per_day`)

**Input:** `data entry sheet (for VScode).xlsx`, sheet `Count_RawData`
**Output:** `output/` — relative abundance plots, diversity plots, PERMANOVA summary CSVs

### `ecotaxa_comprehensive_analysis.py`
Same role as above, for EcoTaxa exports (CSV/TSV). Renames EcoTaxa's native column names (`acq_id`, `object_annotation_category`, etc.) to a common schema and pivots to a wide taxon-by-sample table.

**Input:** `combined_plankton_data.csv` (or `.tsv`), sheet `Sheet1`
**Output:** consumed by `combined_community_models.py` and `ecotaxa_community_models.py` (not included here)

### `combined_community_models.py`
Loads both sources via the two library files above, aligns their taxa columns, computes Bray-Curtis dissimilarities on relative abundances, and runs NMDS. Two entry points:
- `run_combined_ordination_by_season()` — colors points by Winter/Spring
- `run_combined_ordination_by_date()` — colors points by exact sampling date

Both report one-way PERMANOVA (999 permutations) for Station, Method, and Season/Date as separate factors.

**Input:** `combined_plankton_data.csv` (EcoTaxa) + `data entry sheet (for VScode).xlsx` (manual)
**Output:** `output_combined/` — `combined_nmds_plot*.png` (**Figure 6**), ordination coordinates, PERMANOVA summary CSVs

### `comparative_visualizations_small_fraction.py`
Restricts manual counts to the 64–200 µm fraction (the range covered by EcoTaxa/PlanktoScope imaging), then:
- `plot_comparative_relative_abundance()` — side-by-side EcoTaxa vs. manual bar charts (**Figure 4**)
- `plot_comparative_ens()` — ENS comparison between methods (**Figure 5**)
- `plot_comparative_relative_abundance_by_station()` — same, split coastal (dashed) vs. offshore (solid)
- `plot_bray_curtis_similarity()` — per-sample similarity between the two methods
- Paired Wilcoxon signed-rank test on relative abundance profiles (Methods 2.4)

**Input:** `export__ABO_*.xlsx` (EcoTaxa, sheet `Sheet1`) + `data entry sheet (for VScode).xlsx` (manual)
**Output:** `all_outputs/*_small_fraction.png/.csv/.xlsx`

### `comparative_visualizations.py`
Same structure as above but without the size-fraction restriction, station split, Bray-Curtis similarity, or Wilcoxon test — an earlier/broader comparison kept for reference alongside the restricted version.

**Input:** same as above
**Output:** `all_outputs/comparative_relative_abundance_side_by_side.png`, `comparative_ens_by_source.png`

### `fcm_chla_dual_axis_chart__1_.py`
Two-panel figure (coastal / offshore): stacked bars of flow cytometry cell concentrations (*Synechococcus*, *Prochlorococcus*, small/large eukaryotes) on the primary axis, chlorophyll *a* line plot on the secondary axis, faceted by sampling date.

**Input:** `all data small and chla.csv`
**Output:** `all_outputs/fcm_counts_chla_dual_axis.png` (**Figure 2**)

## Requirements

```
pandas
numpy
matplotlib
scipy
scikit-learn
openpyxl
```

## Notes

- File paths are currently hardcoded to local Windows directories in each script's `if __name__ == "__main__":` block — update these to your own data locations before running.
- EcoTaxa data appears in two different source formats across these scripts: a raw CSV/TSV export (`combined_plankton_data.csv`, used by `ecotaxa_comprehensive_analysis.py` and `combined_community_models.py`) and a pre-aggregated Excel workbook (`export__ABO_*.xlsx`, used by both `comparative_visualizations*.py` scripts). Keep both on hand if re-running the full pipeline.
