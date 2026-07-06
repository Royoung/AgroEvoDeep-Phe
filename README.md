# ArgoEvoDeep-Phe

Minimal code release for reproducing the model structure and training workflow of **ArgoEvoDeep-Phe**, a differentiable wheat phenology prediction model.

## Overview

The workflow contains three components:

1. **Daily TT Emulation Module** (`01_daily_tt_emulation.py`)  
   Trains a small MLP that maps daily maximum/minimum temperature to daily thermal-time increments.

2. **Knowledge Base initialization** (`02_initialize_tt_thresholds.py`)  
   Uses globally optimal one-dimensional k-medians to initialize grouped VGP and RGP thermal-time thresholds.

3. **Joint differentiable phenology model** (`03_train_joint_argoevodeep_phe_model.py`)  
   Freezes the Daily TT Emulation Module, trains the Daily TT Adjustment Module, and updates grouped VGP/RGP thresholds with a differentiable date loss.

The scripts contain the full model architecture and training loops. Data and trained checkpoints are not included in this repository.

## Installation

This code release was tested in the following environment:

| Package | Version |
| --- | --- |
| Python | 3.11.11 |
| PyTorch | 2.5.0+cu124 |
| CUDA used by PyTorch | 12.4 |
| NumPy | 1.23.5 |
| pandas | 2.2.3 |

Conda installation:

```bash
conda env create -f environment.yml
conda activate argoevodeep-phe
```

Pip installation:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The `requirements.txt` file pins the tested CUDA 12.4 PyTorch wheel. For CPU-only systems or a different CUDA version, install the matching PyTorch build first and then install the remaining packages.

## Expected Data Layout

The default paths assume the following local directory structure:

```text
.
+-- data/
|   +-- pretraining/
|   |   +-- processed_climate_output_selected.csv
|   +-- field/
|   |   +-- 01_TT_Calculated.csv
|   |   +-- Field_data.csv
|   |   +-- Province_station.csv
|   |   +-- climate/
|   |       +-- <StationA>.csv
|   |       +-- <StationB>.csv
|   +-- simulations/
|       +-- 03_2X2_Simulation/
|       |   +-- 01_Initial_TT_Target.csv
|       +-- 04_2X3_Simulation/
|       |   +-- 01_Initial_TT_Target.csv
|       +-- 05_3X3_Simulation/
|       |   +-- 01_Initial_TT_Target.csv
|       +-- 06_3X4_Simulation/
|       |   +-- 01_Initial_TT_Target.csv
|       +-- 07_4X4_Simulation/
|           +-- 01_Initial_TT_Target.csv
+-- outputs/
```

All paths can also be supplied explicitly through command-line arguments.

## Required CSV Columns

### `processed_climate_output_selected.csv`

| Column | Meaning |
| --- | --- |
| `MID_year` | Sequence identifier, ending with year, e.g. `Station_2001` |
| `MaxT` | Daily maximum temperature |
| `MinT` | Daily minimum temperature |
| `DeltaTT` | Target daily thermal-time increment |

### `01_TT_Calculated.csv`

| Column | Meaning |
| --- | --- |
| `Station` | Station identifier |
| `year` | Observation year |
| `VGP_TT` | VGP thermal-time value |
| `RGP_TT` | RGP thermal-time value |

### `Province_station.csv`

| Column | Meaning |
| --- | --- |
| `Station` | Station identifier |
| `Kind` | Spatial split flag; `Kind == 0` is treated as OOD-space |

### `Field_data.csv`

| Column | Meaning |
| --- | --- |
| `Station` | Station identifier |
| `year` | Observation year |
| `V3` | V3 date/day index |
| `HE` | Heading date/day index |
| `MA` | Maturity date/day index |

### Per-station climate files in `data/field/climate/`

Each file should be named `<Station>.csv`.

| Column | Meaning |
| --- | --- |
| `year` | Year |
| `maxt` | Daily maximum temperature |
| `mint` | Daily minimum temperature |
| `radn` | Daily solar radiation |
| `rain` | Daily precipitation |

### `01_Initial_TT_Target.csv`

| Column | Meaning |
| --- | --- |
| `Station_year` | Sample key, e.g. `Station_2001` |
| `VGP_target` | Initial VGP TT threshold |
| `RGP_target` | Initial RGP TT threshold |

## Reproduction Commands

### 1. Train the Daily TT Emulation Module

```bash
python 01_daily_tt_emulation.py \
  --csv-path data/pretraining/processed_climate_output_selected.csv \
  --output-dir outputs/pretraining \
  --model-name ArgoEvoDeep-Phe_model_pretrain.pth
```

Outputs:

- `outputs/pretraining/ArgoEvoDeep-Phe_model_pretrain.pth`
- `outputs/pretraining/train_predictions.csv`
- `outputs/pretraining/test_predictions.csv`

### 2. Initialize VGP/RGP TT thresholds

```bash
python 02_initialize_tt_thresholds.py \
  --value-csv data/field/01_TT_Calculated.csv \
  --station-map-csv data/field/Province_station.csv \
  --columns VGP_TT RGP_TT \
  --k 4 \
  --heldout-year 2022 \
  --output-csv outputs/tt_threshold_centers.csv
```

### 3. Train the joint ArgoEvoDeep-Phe model

```bash
python 03_train_joint_argoevodeep_phe_model.py \
  --feat-dir data/field/climate \
  --label-csv data/field/Field_data.csv \
  --station-map-csv data/field/Province_station.csv \
  --pretrained-mlp outputs/pretraining/ArgoEvoDeep-Phe_model_pretrain.pth \
  --simulation-dirs \
    data/simulations/03_2X2_Simulation \
    data/simulations/04_2X3_Simulation \
    data/simulations/05_3X3_Simulation \
    data/simulations/06_3X4_Simulation \
    data/simulations/07_4X4_Simulation
```

Each simulation directory receives a `11_JointModel_Output/` folder containing best fold checkpoints, stage-level prediction files, and summary metrics.

## Split Protocol

The joint model uses the following evaluation protocol:

- `Kind == 0` stations in `Province_station.csv` are held out as OOD-space.
- Samples with `year >= 2022` are held out as OOD-year.
- Remaining samples are used for 5-fold in-domain cross-validation.

## Release Notes

- The repository contains source code only.
- Generated outputs and checkpoints are ignored by `.gitignore`.
