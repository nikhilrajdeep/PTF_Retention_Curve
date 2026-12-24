# Inverse-PTF Explorer

**Soil-water retention, hydraulic conductivity and plant-available water from physics-constrained deep-ensemble pedotransfer functions — for a single soil or any area of Florida.**

[![tests](https://github.com/nikhilrajdeep/PTF_Retention_Curve/actions/workflows/tests.yml/badge.svg)](https://github.com/nikhilrajdeep/PTF_Retention_Curve/actions/workflows/tests.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Models: CC BY 4.0](https://img.shields.io/badge/models%20%26%20data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)

The app runs in any modern browser — phone, tablet or laptop. Give it sand, silt and clay (and, optionally, bulk density and organic carbon) and it returns the full soil-water retention curve (SWRC), the unsaturated hydraulic conductivity curve K(θ), saturated hydraulic conductivity (Ksat), field capacity (FC), permanent wilting point (PWP) and plant-available water (PAW), each with an uncertainty band. On the map tab it does the same for every 100 m pixel of a county, a drawn area or a single point, using the SOLUS soil-property maps.

| Raster Prediction tab (laptop) | Phone |
|---|---|
| ![maps](docs/screenshot_maps.jpg) | ![phone](docs/screenshot_phone.jpg) |

---

## What the app does

| Tab | Input | Output |
|---|---|---|
| **Single soil** | Sand, silt, clay (%), and bulk density (g cm⁻³) and/or organic carbon (%) when the chosen model uses them, plus depth | SWRC and K(θ) curves with an ensemble band, FC, PWP, PAW, Ksat, and the table of fitted hydraulic parameters (θr, θs, α, n, Ksat, and τ or ω, λ). CSV download. |
| **Raster Prediction** | A county, a drawn polygon/rectangle, a clicked point, or a latitude/longitude; one of five depths (5, 15, 30, 60, 100 cm) | Maps of FC, PWP, PAW and Ksat, uncertainty maps (ensemble SD) for PAW and log₁₀Ksat, area-averaged SWRC and K(θ) with PAW shaded, and an AOI summary table. GeoTIFF (zip) and CSV downloads. |
| **Models & method** | — | A short description of the models and the independent test-set accuracy of all 16 ensembles. |

The user chooses an **input set** and a **model family**; the app loads the matching ensemble and asks only for the inputs that model was trained on.

## Models

The pedotransfer functions are *inverse*: a neural network predicts the **parameters** of a closed-form soil hydraulic model, and the physical equations then generate the curves. Every predicted curve is therefore smooth, monotonic and physically bounded.

| Family | Retention θ(h) | Conductivity K(h) | Predicted parameters |
|---|---|---|---|
| **Classic VG** | van Genuchten (1980), m = 1 − 1/n | van Genuchten–Mualem | θr, θs, α, n, Ksat, τ |
| **Enhanced VG** | van Genuchten with a dry-end correction, so that water content reaches zero at pF 6.8 | van Genuchten–Mualem | θr, θs, α, n, Ksat, τ |
| **PDI** | Peters–Durner–Iden: capillary + adsorbed (film) water | capillary + film flow | θr, θs, α, n, Ksat, ω, λ |
| **IVG** | Improved van Genuchten (Ghorbani et al., 2025): θ = θs·A + θr·ln(h₀/h)·(1 − A), with A = [1 + (αh)ⁿ]⁻ᵐ and pF(h₀) = 6.8 | Mualem integral of the IVG curve, solved numerically with τ = 0.5 | θr (< θs/20), θs, α, n, Ksat |

Each family is trained with four input sets — **SSC** (sand, silt, clay), **SSCBD** (+ bulk density), **SSCOC** (+ organic carbon) and **SSCBDOC** (+ both) — giving **16 ensembles of 10 networks**. Depth is an input to every model.

**Independent test-set accuracy** (point estimates; 95 % cluster-bootstrap intervals are in each `models/ptf_model_bundle/<RUN>/test_bootstrap_metric_CIs.csv` and in the app):

| Model | Inputs | θ RMSE (cm³ cm⁻³) | θ R² | log₁₀K(h) RMSE | log₁₀Ksat RMSE | log₁₀Ksat R² |
|---|---|---|---|---|---|---|
| Classic VG | SSC | 0.073 | 0.78 | 0.61 | 0.56 | 0.26 |
| Classic VG | SSCBD | 0.054 | 0.87 | 0.54 | 0.53 | 0.35 |
| Classic VG | SSCOC | 0.057 | 0.86 | 0.59 | 0.54 | 0.28 |
| Classic VG | SSCBDOC | 0.052 | 0.89 | 0.53 | 0.51 | 0.35 |
| Enhanced VG | SSC | 0.072 | 0.78 | 0.79 | 0.50 | 0.37 |
| Enhanced VG | SSCBD | 0.053 | 0.88 | 0.62 | 0.48 | 0.44 |
| Enhanced VG | SSCOC | 0.057 | 0.86 | 0.65 | 0.53 | 0.29 |
| Enhanced VG | SSCBDOC | 0.050 | 0.90 | 0.65 | 0.49 | 0.39 |
| PDI | SSC | 0.071 | 0.79 | 0.66 | 0.50 | 0.37 |
| PDI | SSCBD | 0.053 | 0.88 | 0.65 | 0.45 | 0.49 |
| PDI | SSCOC | 0.056 | 0.87 | 0.65 | 0.48 | 0.39 |
| PDI | SSCBDOC | 0.051 | 0.89 | 0.65 | 0.43 | 0.52 |
| IVG | SSC | 0.070 | 0.79 | 0.76 | 0.50 | 0.37 |
| IVG | SSCBD | 0.054 | 0.87 | 0.60 | 0.51 | 0.40 |
| IVG | SSCOC | 0.057 | 0.86 | 0.67 | 0.51 | 0.33 |
| IVG | SSCBDOC | 0.052 | 0.89 | 0.57 | 0.49 | 0.40 |

## Methodology (brief)

1. **Training data.** Measured soil-water retention and hydraulic conductivity data were split into development and independent test sets by `Group_ID` (a grouped split), and all test metrics are computed on the held-out groups.
2. **Network.** A fully connected network (2–4 hidden layers; ReLU or tanh; width, depth, learning rate and loss weights tuned with Optuna) maps min–max-scaled inputs to raw outputs. Each raw output passes through a scaled sigmoid onto its physical range (for example, θs is kept above θr + a minimum gap, and Ksat is bounded in log space; in IVG, θr is kept below θs/20). The network cannot produce a non-physical parameter set.
3. **Physics layer.** The bounded parameters feed the retention and conductivity equations of the chosen family, evaluated in log space for numerical stability. The loss is computed on the curves (θ on the SWRC, log₁₀K on K(h), and log₁₀Ksat), with a Huber penalty, extra weight on the dry end, and a mix of point-wise and curve-wise normalisation. A weak prior towards curve-fitted parameters controls equifinality where it is used.
4. **Uncertainty.** Ten networks with different random seeds form a deep ensemble. The app shows the ensemble mean ± 1 SD (about 68 %); this is model (epistemic) spread, not a calibrated predictive interval. Test metrics use a 1000-repetition cluster bootstrap over `Group_ID`.
5. **Inputs at prediction time.** Sand, silt and clay are rescaled to sum to 100 % per soil/pixel (the models were trained on closed compositions; SOLUS layers are not). The app reports what fraction of an area falls outside the training range of each input.
6. **Derived quantities.** FC is θ at pF 2.0 (sandy soils, default) or pF 2.54; PWP is θ at pF 4.2 (adjustable); PAW = FC − PWP. Uncertainty maps show, for every pixel, the SD of PAW and of log₁₀Ksat across the 10 ensemble members.

## Spatial data

SOLUS 100 m soil-property maps for Florida (Nauman et al., 2024) — sand, silt, clay, bulk density and soil organic carbon at 5, 15, 30, 60 and 100 cm — are stored in [`data/solus_cog/`](data/solus_cog) as **Cloud-Optimized GeoTIFFs** (COGs):

* all 25 layers snapped to **one** 100 m grid (EPSG:5070). The source layers already share pixel size and their origins differ by whole pixels, so this is an exact integer-offset copy with no resampling;
* native integer storage, 512 × 512 internal tiles, DEFLATE compression, internal overviews;
* the physical scale factor is written into each band's metadata (BD × 0.01 → g cm⁻³, SOC × 0.001 → %) and listed in `catalog.json`, so it never has to be guessed.

`tools/build_cogs.py` rebuilds them from the original GeoTIFFs and leaves those untouched.

## Repository layout

```
app.py                       Streamlit app (3 tabs, responsive layout)
ptf_engine/
  core.py                    networks in NumPy, physics (NumPy + Numba), ensemble predictor
  raster.py                  COG windowed reads, AOI masks, exact de-duplication, GeoTIFF export
  plots.py                   Plotly figures (SWRC, K(θ), maps)
models/ptf_model_bundle/     16 ensembles: original .pt checkpoints + exported weights.npz/engine.json,
                             scalers, configs, test metrics
data/solus_cog/              25 SOLUS COGs (5 variables × 5 depths) + catalog.json
data/counties/               Florida county boundaries (EPSG:5070 for masks, WGS84 for display)
tools/build_cogs.py          original GeoTIFFs → aligned COGs
tools/export_models.py       PyTorch checkpoints → torch-free weights
tools/benchmark.py           timing + pixel-by-pixel comparison with the original app
tests/                       equivalence tests against the original PyTorch code
legacy/                      the original ptf_core.py and Streamlit app, kept for reference/tests
```

## Citation

If you use the app, the code or the trained models, please cite this repository (see [`CITATION.cff`](CITATION.cff) — GitHub shows a *Cite this repository* button) and the SOLUS data:

> Deep, N., Babaeian, E., & Grunwald, S. (2026) High-Resolution Mapping of Soil Water Retention Curves across Florida Using Physics-Guided Deep Learning Pedotransfer Functions [Abstract]. CANVAS 2026, Portland, OR. https://scisoc.confex.com/scisoc/2026am/meetingapp.cgi/Paper/175058

The IVG models use the retention model of:

> Ghorbani, A., Babaeian, E., Sadeghi, M., Durner, W., Jones, S. B., & van Genuchten, M. Th. (2025). An improved van Genuchten soil water characteristic model to account for surface adsorptive forces. *Journal of Hydrology*, 661, 133692.

## Licence

* **Code** — [MIT](LICENSE).
* **Trained models** — [CC BY 4.0](LICENSE-DATA.md): free to use and adapt with credit.
* **SOLUS data** — public domain (USDA); repackaged as COGs with values unchanged.

## Author

**Nikhil Raj Deep** — PhD candidate, Soil, Water, and Ecosystem Sciences, University of Florida.
Questions and issues: please open a [GitHub issue](https://github.com/nikhilrajdeep/PTF_Retention_Curve/issues).
