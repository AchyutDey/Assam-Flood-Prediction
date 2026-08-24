# Assam Flood Extent Prediction — Graph & Sequence Models over Real River Network Topology

Predicting next-day flood extent across 121 real sub-basins of the Brahmaputra
river system in Assam, India, using satellite-observed flood data, rainfall,
and meteorological reanalysis — compared across a graph neural network, a
recurrent neural network, and a classical baseline.

## Overview

Flooding in the Brahmaputra basin is a recurring, high-impact seasonal event.
This project asks: **does explicitly modeling the river's real drainage
network structure improve short-term flood extent prediction, compared to
treating each sub-basin independently?**

Each of 121 real sub-basins (delineated via [HydroBASINS](https://www.hydrosheds.org/products/hydrobasins))
is a node in a directed graph, connected by real upstream–downstream drainage
edges. For each node and day, the models predict tomorrow's flood fraction
(from Sentinel-1 SAR observations) given today's flood state, rainfall
(CHIRPS), and meteorological conditions (ERA5-Land: pressure, temperature,
wind, soil moisture).

## Results

| Model | NSE | PBIAS (%) |
|---|---|---|
| LSTM (per-basin, 7-day lookback) | 0.962 | -0.64 |
| KNN Regressor (baseline) | 0.957 | -2.28 |
| GAT (Graph Attention Network) | 0.812 | 4.17 |

*(NSE = Nash-Sutcliffe Efficiency, the standard hydrology metric; >0.75 is
considered "very good" per Moriasi et al. 2007. PBIAS = percent bias,
measuring systematic over/under-prediction.)*

**Test set: 2026 (held out entirely from training).** Train: 2020,
Validation: 2021 — a genuine out-of-year evaluation, not a random split.

### Key finding

The LSTM outperforms the GAT on this task. This isn't a contradiction of
"graphs are useful" — it's a specific, mechanistic result: flood extent is
strongly **self-persistent** day-to-day (today's flood state is the single
strongest predictor of tomorrow's). An LSTM's gating mechanism is naturally
suited to carrying state forward with minimal change; a GAT's core mechanism
— mixing every node's features with its neighbors' on every pass — actively
works against a persistence-dominated signal. Graph structure is expected to
matter more on tasks where a node's near-term future genuinely depends on
its neighbors' current state (e.g. upstream rainfall accumulation), not on
tasks dominated by a variable's own recent history.

## Data Sources

| Source | Variable | Coverage |
|---|---|---|
| [Sentinel-1 SAR](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) (via Earth Engine) | Flood extent (backscatter thresholding) | 2020, 2021, 2026 |
| [CHIRPS](https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHG_CHIRPS_DAILY) | Daily rainfall | 2020–2026 |
| [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR) | Pressure, temperature, wind, soil moisture | 2020–2026 |
| [HydroBASINS](https://developers.google.com/earth-engine/datasets/catalog/WWF_HydroSHEDS_v1_Basins_hybas_7) | Sub-basin boundaries & drainage topology (level 7) | Static |
| [JRC Global Surface Water](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_GlobalSurfaceWater) | Permanent water mask (for flood detection) | Static |

All satellite/reanalysis data extracted via Google Earth Engine.

## Repository Structure

```
├── data/
│   ├── raw/              # Extracted per-basin CSVs (flood, rainfall, ERA5) + graph topology
│   └── processed/        # Aligned graph + feature matrices, ready for training
├── notebooks/
│   ├── 01_data_extraction.ipynb          # Earth Engine extraction (requires GEE account)
│   ├── 02_graph_and_features.ipynb       # Graph construction + feature alignment
│   ├── 03_model_training_and_evaluation.ipynb  # KNN, LSTM, GAT training + comparison
│   └── metrics_utils.py                  # NSE, KGE, and other hydrology metrics
├── models/
│   ├── knn_baseline.joblib
│   ├── lstm_flood.pt
│   └── gat_flood.pt
├── outputs/
│   ├── figures/           # Model comparison chart
│   └── comparisons/       # Metrics tables (CSV)
└── requirements.txt
```

## Methodology Notes

- **Train/val/test split by year** (2020/2021/2026), not randomly — avoids
  leaking near-identical consecutive days across splits, and tests genuine
  generalization to an unseen year.
- **Flood extent** is interpolated to daily resolution from real Sentinel-1
  overpasses, respecting real observation gaps (no interpolation across
  multi-year gaps in satellite coverage).
- **All model comparisons use the same feature set and the same
  train/val/test split** for fairness.
- Full drainage topology (`NEXT_DOWN` attribute) is sourced directly from
  HydroBASINS — a peer-reviewed, published dataset — rather than derived
  in-house, for reproducibility.

## Setup

```bash
pip install -r requirements.txt
```

Data extraction (`01_data_extraction.ipynb`) requires a
[Google Earth Engine](https://earthengine.google.com/) account and project.
Graph construction and model training (`02`, `03`) run entirely on the data
already included in `data/`.

## Limitations & Future Work

- Flood observations are only available for 3 years (2020, 2021, 2026) due
  to satellite revisit constraints — a longer observational record would
  strengthen generalization claims.
- The GAT's underperformance relative to LSTM is task-specific (see Key
  Finding above); a hybrid architecture applying graph attention to an
  LSTM's *final* representation (rather than at every timestep) is a
  promising direction not yet tested here.
- Extending to real numerical weather *forecasts* (rather than historical
  reanalysis) would be needed for genuine multi-day-ahead early warning.
