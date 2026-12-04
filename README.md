# AgroEvoDeep-Phe

AgroEvoDeep-Phe simulates maize phenology by accumulating daily thermal time (TT). This release contains the model architecture, Knowledge Base initialization, and joint field training used for the primary evaluation in Northeast China.

| Script | Role |
| --- | --- |
| `01_daily_tt_emulation.py` | Train the Daily TT Emulation Module to reproduce APSIM-derived daily TT from maximum and minimum temperature. The split uses complete APSIM run–year sequences (`MID_year`), with 75% for training and 25% for testing (seed 2026). |
| `02_initialize_tt_thresholds.py` | Estimate initial cultivar thermal thresholds separately for the vegetative growth period (VGP) and reproductive growth period (RGP), or assign an existing VGP–RGP threshold pair to each station-year. |
| `03_train_joint_argoevodeep_phe_model.py` | Freeze the Daily TT Emulation Module. Train the two phase-specific GRUs of the Daily TT Adjustment Module jointly with the VGP and RGP cultivar thermal thresholds in the Knowledge Base. |

## Installation

Use `conda env create -f environment.yml`, followed by `conda activate argoevodeep-phe`, or install `requirements.txt` in a Python 3.11 environment. The requirements file specifies PyTorch 2.5.0 with CUDA 12.4. For a CPU installation, use the corresponding PyTorch CPU build. The original training script filename and default checkpoint filename are retained for compatibility.

## Inputs

Observations, weather records and trained checkpoints are supplied separately. The example commands below use these paths.

| File | Required columns or layout |
| --- | --- |
| `data/pretraining/Final_climate_output.csv` | `MID_year, MaxT, MinT, DeltaTT`. One row per sampled daily APSIM record. |
| `data/field/01_TT_Calculated.csv` | `Station, year, VGP_TT, RGP_TT`. Empirical cumulative TT over each observed phase window, in °C·d. |
| `data/field/01_TT_Calculated_heat_ood.csv` | `Station_year`, e.g. `50673_1999`. Supply the **selected heat holdout**, not the entire candidate pool. The field experiment sampled 179 of 358 candidate station-years before training, using pandas `sample(n=179, random_state=42)` on the unique keys in their original order. Both scripts 02 and 03 exclude these keys. |
| `data/field/Province_station.csv` | `Station, Kind`. Include every field station. `Kind == 0` identifies Liaoning. |
| `data/field/coord.xlsx` | `Station, Lon, Lat` in geographic degrees. A CSV with these columns can also be passed with `--station-coords`. |
| `data/field/Field_data.csv` | `Station, year, V3, HE, MA` as day of year. Observed VGP duration is `HE - V3 + 1` and full growing cycle (FGC) duration is `MA - V3 + 1`. |
| `data/field/climate/<Station>.csv` | `year, maxt, mint, radn, rain`. Supply daily rows in chronological order within each station-year. For the seven-day window the first row is six days before V3, so the first window ends on V3. |

## Run the model

**1. Train the Daily TT Emulation Module**, or pass an existing compatible checkpoint to script 03.

```bash
python 01_daily_tt_emulation.py --model-name Emulation_module.pth
```

**2. Initialize the Knowledge Base and assign threshold pairs.** For the manuscript evaluation, use the initial cultivar thermal thresholds reported in Table 1 (°C·d).

| Phase | 2 groups | 3 groups | 4 groups |
| --- | --- | --- | --- |
| VGP | 810, 940 | 790, 890, 980 | 740, 830, 910, 1000 |
| RGP | 610, 740 | 580, 680, 780 | 560, 650, 720, 800 |

For the 3 × 3 evaluation, pass the three VGP centres and the three RGP centres from Table 1 directly to script 02. This creates the station-year assignment file used by script 03. For other settings, select the group count separately for each phase.

```bash
python 02_initialize_tt_thresholds.py --vgp-centres 790 890 980 --rgp-centres 580 680 780 --target-csv data/simulations/05_3X3_Simulation/01_Initial_TT_Target.csv
```

For each remaining station-year, script 02 matches its empirical VGP and RGP thermal requirements independently to the nearest initial centres. Columns `VGP_target` and `RGP_target` store that pair; ties select the lower centre. A precomputed table with `Station_year, VGP_target, RGP_target` can also be used directly.

**Optional: estimate candidate centres from input data.** Script 02 can also run a one-dimensional k-medians search separately for VGP and RGP. With the default study split, it uses pre-2022 station-years outside Liaoning after excluding the heat holdout. The output CSV records the estimated centres and their values rounded to the nearest 10 °C·d. These estimates depend on the input records and can differ from Table 1. The assignment command above uses the Table 1 values explicitly.

```bash
python 02_initialize_tt_thresholds.py --k 3 --output-csv outputs/centres_3.csv
```

**3. Train the Daily TT Adjustment Module and optimize the Knowledge Base thresholds.**

```bash
python 03_train_joint_argoevodeep_phe_model.py --simulation-dirs data/simulations/05_3X3_Simulation --pretrained-mlp outputs/pretraining/Emulation_module.pth
```

The heat holdout is removed first. All remaining Liaoning station-years form the spatial holdout. Remaining records from 2022 onward form the temporal holdout (2022 in the study). For spatial fivefold cross-validation, the script clusters the remaining stations by k-means on unit-sphere coordinates derived from longitude and latitude, with 20 initializations and seed 2026. All years at a station stay in one spatial fold.

The spatial folds share the initial regional centres and station-year group assignments. In each fold, the training stations update the GRUs and the threshold adjustments through the same differentiable loss on VGP and FGC duration. Threshold adjustments are bounded to ±50 °C·d around their initial values. The validation stations are used for checkpoint selection and early stopping. Each simulation directory receives a `11_JointModel_Output/` folder containing the fold checkpoints, per-station-year predictions and summary metrics.

The primary evaluation uses observed target-year phenology to assign the threshold pair, including on the temporal and spatial holdouts. Its errors describe performance conditional on that assignment. The separate historical evaluation in the manuscript uses earlier records to infer an early-, medium- or late-maturing **maturity class**. That class groups several VGP–RGP threshold pairs and is distinct from the phase-specific **thermal-threshold group** used by the training code.

