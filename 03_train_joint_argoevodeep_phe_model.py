"""Train AgroEvoDeep-Phe for daily-scale maize phenology simulation.

During knowledge-guided training, the Daily TT Emulation Module remains frozen.
The Daily TT Adjustment Module and the VGP and RGP thermal thresholds in the
Knowledge Base are jointly optimized using a differentiable loss on VGP and FGC durations.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parent


@dataclass
class TrainConfig:
    feat_dir: Path
    label_csv: Path
    station_map_csv: Path
    pretrained_mlp: Path
    simulation_dirs: list[Path]
    batch_size: int = 128
    epochs: int = 200
    window: int = 7
    n_splits: int = 5
    seed: int = 2026
    hidden_size: int = 48
    learning_rate_main: float = 1e-3
    learning_rate_tt: float = 1e-2
    patience: int = 30
    tt_reg_lambda: float = 3e-2
    station_coords: Path = REPO_ROOT / "data" / "field" / "coord.xlsx"
    heat_holdout_csv: Path = REPO_ROOT / "data" / "field" / "01_TT_Calculated_heat_ood.csv"


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_key_station_year(key: str):
    if not isinstance(key, str) or "_" not in key:
        return None, None
    station, year = key.rsplit("_", 1)
    try:
        return station.strip(), int(year)
    except ValueError:
        return station.strip(), None


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    nrmse = rmse / (float(np.mean(y_true)) + 1e-12)
    return rmse, r2, nrmse


def read_station_kinds(station_map_csv):
    df = pd.read_csv(station_map_csv, dtype={"Station": str})
    required = {"Station", "Kind"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Station map missing columns: {sorted(missing)}")
    df["Station"] = df["Station"].str.strip()
    kinds = pd.to_numeric(df["Kind"], errors="raise")
    if kinds.isna().any() or df["Station"].isna().any() or df["Station"].duplicated().any():
        raise ValueError(f"Expected one valid Kind per station in {station_map_csv}")
    return dict(zip(df["Station"], kinds))


def spatial_fold_split(keys, station_coords, n_splits=5, seed=2026):
    """Cluster stations by their coordinates and hold out one spatial cluster per fold.

    All years from a given station stay in the same fold.
    """
    if n_splits < 2:
        raise ValueError("At least two spatial folds are required.")
    keys = list(keys)
    key_stations = [parse_key_station_year(key)[0] for key in keys]
    stations = sorted(set(key_stations))
    coords = station_coords.loc[station_coords["Station"].isin(stations), ["Station", "Lon", "Lat"]].drop_duplicates()

    duplicate_stations = coords.loc[coords["Station"].duplicated(), "Station"].tolist()
    if duplicate_stations:
        raise ValueError(f"站点坐标表 中这些域内站点有多组坐标: {duplicate_stations}")

    coords = coords.set_index("Station").reindex(stations)
    lon = pd.to_numeric(coords["Lon"], errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(coords["Lat"], errors="coerce").to_numpy(dtype=float)
    invalid = (~np.isfinite(lon)) | (~np.isfinite(lat)) | (np.abs(lon) > 180) | (np.abs(lat) > 90)
    if invalid.any():
        invalid_stations = coords.index[invalid].tolist()
        raise ValueError(f"站点坐标表 缺少有效经纬度的域内站点: {invalid_stations}")
    if len(np.unique(np.column_stack([lon, lat]), axis=0)) < n_splits:
        raise ValueError(f"域内不同的站点坐标少于 {n_splits} 组，无法划分空间折")

    # Cluster stations on the unit sphere to account for the change in east-west distance with latitude.
    lon = np.deg2rad(lon)
    lat = np.deg2rad(lat)
    points = np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])
    labels = KMeans(n_clusters=n_splits, random_state=seed, n_init=20).fit_predict(points)
    if len(np.unique(labels)) != n_splits:
        raise ValueError(f"K-means 未能生成 {n_splits} 个非空空间簇")

    station_to_fold = dict(zip(stations, labels))
    folds = []
    for fold in range(n_splits):
        train_keys = []
        val_keys = []
        for key, station in zip(keys, key_stations):
            if station_to_fold[station] == fold:
                val_keys.append(key)
            else:
                train_keys.append(key)
        val_station_count = int(np.sum(labels == fold))
        print(f"空间折 {fold + 1}/{n_splits} | 验证站点: {val_station_count} | "
              f"训练样本: {len(train_keys)} | 验证样本: {len(val_keys)}")
        folds.append((train_keys, val_keys))
    return folds


def normalize_features(df):
    features = df[["maxt", "mint", "radn", "rain"]].copy()
    features["maxt"] = features["maxt"] / 36.0
    features["mint"] = features["mint"] / 36.0
    features["radn"] = features["radn"] / 30.0
    features["rain"] = np.log(features["rain"].to_numpy() + 1.0)
    return features


def read_targets(source):
    if isinstance(source, pd.DataFrame):
        return source
    return pd.read_csv(source)


def load_labels_and_targets(label_csv: Path, target_csv):
    labels = pd.read_csv(label_csv, dtype={"Station": str})
    required_labels = {"Station", "year", "V3", "HE", "MA"}
    missing_labels = required_labels - set(labels.columns)
    if missing_labels:
        raise ValueError(f"Label CSV missing columns: {sorted(missing_labels)}")

    pheno_map = {}
    for _, row in labels.iterrows():
        station = str(row["Station"]).strip()
        year = int(row["year"])
        pheno_map[(station, year)] = (int(row["V3"]), int(row["HE"]), int(row["MA"]))

    targets = read_targets(target_csv)
    required_targets = {"Station_year", "VGP_target", "RGP_target"}
    missing_targets = required_targets - set(targets.columns)
    if missing_targets:
        raise ValueError(f"Target CSV missing columns: {sorted(missing_targets)}")

    target_map = {}
    for _, row in targets.iterrows():
        key = str(row["Station_year"]).strip()
        target_map[key] = {
            "VGP_target": float(row["VGP_target"]),
            "RGP_target": float(row["RGP_target"]),
        }
    return pheno_map, target_map


def build_tt_levels(target_csv, max_levels: int = 15, pad_value: float = 9999.0):
    targets = read_targets(target_csv)
    key_col = "Station_year" if "Station_year" in targets.columns else "key"
    vgp_col = "VGP_target" if "VGP_target" in targets.columns else "VGP_TT"
    rgp_col = "RGP_target" if "RGP_target" in targets.columns else "RGP_TT"
    required = {key_col, vgp_col, rgp_col}
    missing = required - set(targets.columns)
    if missing:
        raise ValueError(f"Target CSV missing columns: {sorted(missing)}")

    vgp_levels = np.unique(targets[vgp_col].astype(float).dropna().to_numpy())
    rgp_levels = np.unique(targets[rgp_col].astype(float).dropna().to_numpy())
    vgp_levels.sort()
    rgp_levels.sort()
    if len(vgp_levels) > max_levels or len(rgp_levels) > max_levels:
        raise ValueError(
            f"TT level count exceeds max_levels={max_levels}: "
            f"VGP={len(vgp_levels)}, RGP={len(rgp_levels)}"
        )

    vgp_to_id = {float(value): index for index, value in enumerate(vgp_levels.tolist())}
    rgp_to_id = {float(value): index for index, value in enumerate(rgp_levels.tolist())}
    key_to_vgp_id = {}
    key_to_rgp_id = {}
    for _, row in targets.iterrows():
        key = str(row[key_col]).strip()
        vgp_value = float(row[vgp_col])
        rgp_value = float(row[rgp_col])
        if np.isnan(vgp_value) or np.isnan(rgp_value):
            raise ValueError(f"NaN TT target found for key={key}")
        key_to_vgp_id[key] = vgp_to_id[vgp_value]
        key_to_rgp_id[key] = rgp_to_id[rgp_value]

    init_vgp = np.full(max_levels, pad_value, dtype=float)
    init_rgp = np.full(max_levels, pad_value, dtype=float)
    init_vgp[: len(vgp_levels)] = vgp_levels
    init_rgp[: len(rgp_levels)] = rgp_levels
    return (
        key_to_vgp_id,
        key_to_rgp_id,
        torch.tensor(init_vgp, dtype=torch.float32),
        torch.tensor(init_rgp, dtype=torch.float32),
        max_levels,
        max_levels,
    )


class PhenologyDatasetJoint(Dataset):
    """Field station-years with daily weather, observed VGP and FGC durations, and assigned VGP–RGP threshold pairs."""

    def __init__(
        self,
        feat_dir: Path,
        label_csv: Path,
        target_csv,
        window: int,
        include_keys=None,
    ):
        self.samples = []
        self.keys = []
        self.window = int(window)
        self.offset = self.window - 1

        pheno_map, target_map = load_labels_and_targets(label_csv, target_csv)
        key_to_vgp_id, key_to_rgp_id, _, _, _, _ = build_tt_levels(target_csv)
        include_keys = set(include_keys) if include_keys is not None else None

        skipped = {
            "short_season": 0,
            "missing_target": 0,
            "missing_group": 0,
            "short_climate": 0,
        }

        for feat_path in sorted(feat_dir.glob("*.csv")):
            station = feat_path.stem.strip()
            climate = pd.read_csv(feat_path)
            required_climate = {"year", "maxt", "mint", "radn", "rain"}
            missing_climate = required_climate - set(climate.columns)
            if missing_climate:
                raise ValueError(f"{feat_path} missing columns: {sorted(missing_climate)}")

            for year, group in climate.groupby("year"):
                year = int(year)
                if (station, year) not in pheno_map:
                    continue

                key = f"{station}_{year}"
                if include_keys is not None and key not in include_keys:
                    continue
                if key not in target_map:
                    skipped["missing_target"] += 1
                    continue
                if key not in key_to_vgp_id or key not in key_to_rgp_id:
                    skipped["missing_group"] += 1
                    continue

                v3, he, ma = pheno_map[(station, year)]
                d1 = int(he - v3 + 1)
                d_total = int(ma - v3 + 1)
                if d_total < self.window:
                    skipped["short_season"] += 1
                    continue

                x_full = torch.tensor(normalize_features(group).to_numpy(), dtype=torch.float32)
                if x_full.size(0) < d_total + self.offset:
                    skipped["short_climate"] += 1
                    continue

                y = torch.tensor([d1, d_total], dtype=torch.float32)
                self.samples.append(
                    (
                        x_full,
                        y,
                        int(key_to_vgp_id[key]),
                        int(key_to_rgp_id[key]),
                        key,
                    )
                )
                self.keys.append(key)

        skipped = {name: count for name, count in skipped.items() if count > 0}
        if skipped:
            print(f"Skipped samples: {skipped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_joint(batch):
    sequences, ys, vgp_ids, rgp_ids, keys = zip(*batch)
    lengths = [sequence.size(0) for sequence in sequences]
    x = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    y = torch.stack(ys, dim=0)
    vgp_id = torch.tensor(vgp_ids, dtype=torch.long)
    rgp_id = torch.tensor(rgp_ids, dtype=torch.long)
    return x, y, vgp_id, rgp_id, keys, lengths


class MLPModel(nn.Module):
    """Daily TT Emulation Module with the architecture used during pretraining."""

    def __init__(self, input_size: int = 2, hidden_size: int = 32, output_size: int = 1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        return self.mlp(x.reshape(batch_size * seq_len, -1)).reshape(batch_size, seq_len)


class WindowGRUScale(nn.Module):
    """Daily TT Adjustment Module and phase-specific cultivar thermal thresholds in the Knowledge Base."""

    def __init__(
        self,
        mlp_model,
        nv,
        nr,
        init_vgp,
        init_rgp,
        input_size: int = 4,
        hidden_size: int = 48,
        window: int = 7,
        tt_range_vgp: float = 50.0,
        tt_range_rgp: float = 50.0,
        tt_reg_lambda: float = 1e-4,
        tau: float = 22.0,
    ):
        super().__init__()
        self.window = int(window)
        self.hidden_size = int(hidden_size)
        self.tau = float(tau)
        self.tt_reg_lambda = float(tt_reg_lambda)
        self.tt_range_vgp = float(tt_range_vgp)
        self.tt_range_rgp = float(tt_range_rgp)

        # Freeze the Daily TT Emulation Module to preserve the APSIM-derived temperature response.
        self.base_mlp = mlp_model.mlp
        for parameter in self.base_mlp.parameters():
            parameter.requires_grad = False

        self.gru_vgp = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.gru_rgp = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc_vgp = nn.Linear(hidden_size, 1)
        self.fc_rgp = nn.Linear(hidden_size, 1)
        self.fc_act = nn.Tanh()

        self.vgp_delta = nn.Embedding(nv, 1)
        self.rgp_delta = nn.Embedding(nr, 1)
        nn.init.zeros_(self.vgp_delta.weight)
        nn.init.zeros_(self.rgp_delta.weight)

        self.register_buffer("vgp_init", init_vgp.clone().float().view(-1, 1))
        self.register_buffer("rgp_init", init_rgp.clone().float().view(-1, 1))

    def forward(self, x, vgp_id, rgp_id):
        batch_size, seq_len, feature_dim = x.shape
        window = self.window
        if seq_len < window:
            raise ValueError(f"Sequence length {seq_len} is shorter than window={window}.")

        vgp_id = vgp_id.long()
        rgp_id = rgp_id.long()
        # Keep thermal-threshold group IDs fixed. Each fold learns threshold adjustments bounded by ±50 °C·d by default.
        vgp_delta = self.vgp_delta(vgp_id)
        rgp_delta = self.rgp_delta(rgp_id)
        tt_vgp = self.vgp_init[vgp_id] + self.tt_range_vgp * torch.tanh(vgp_delta)
        tt_rgp = self.rgp_init[rgp_id] + self.tt_range_rgp * torch.tanh(rgp_delta)

        windows = x.unfold(dimension=1, size=window, step=1)
        if windows.size(-1) == window and windows.size(-2) == feature_dim:
            windows = windows.permute(0, 1, 3, 2).contiguous()
        n_windows = windows.size(1)

        last_day = windows[:, :, -1, :]
        mlp_input = last_day[:, :, :2].contiguous().view(batch_size * n_windows, 2)
        base_tt = torch.relu(self.base_mlp(mlp_input).squeeze(-1).view(batch_size, n_windows))

        window_sequence = windows.contiguous().view(batch_size * n_windows, window, feature_dim)
        h0 = torch.zeros(
            1,
            batch_size * n_windows,
            self.hidden_size,
            device=x.device,
            dtype=x.dtype,
        )

        _, h_vgp = self.gru_vgp(window_sequence, h0)
        h_vgp = h_vgp.squeeze(0).view(batch_size, n_windows, self.hidden_size)
        w_vgp = self.fc_act(self.fc_vgp(h_vgp).squeeze(-1))
        seq_out_vgp = (1.0 + w_vgp) * base_tt

        _, h_rgp = self.gru_rgp(window_sequence, h0)
        h_rgp = h_rgp.squeeze(0).view(batch_size, n_windows, self.hidden_size)
        w_rgp = self.fc_act(self.fc_rgp(h_rgp).squeeze(-1))
        seq_out_rgp = (1.0 + w_rgp) * base_tt

        vgp_cumsum = seq_out_vgp.cumsum(dim=1)
        before_he = torch.sigmoid((tt_vgp - vgp_cumsum) / self.tau)
        after_he = torch.sigmoid((vgp_cumsum - tt_vgp) / self.tau)

        phase_tt = seq_out_vgp * before_he + seq_out_rgp * after_he
        phase_cumsum = phase_tt.cumsum(dim=1)
        before_ma = torch.sigmoid((tt_vgp + tt_rgp - phase_cumsum) / self.tau)

        seq_out = seq_out_vgp * before_he * before_ma + seq_out_rgp * after_he * before_ma
        id_vgp = before_he
        id_rgp = after_he * before_ma
        tt_regularization = self.tt_reg_lambda * (
            (vgp_delta**2).mean() + (rgp_delta**2).mean()
        )
        adjusted_tt = torch.cat([tt_vgp, tt_rgp], dim=1)
        return seq_out, id_vgp, id_rgp, adjusted_tt, tt_regularization


def expected_day_from_cumulative_probability(cumulative_probability, mask, eps: float = 1e-8):
    cumulative_probability = torch.clamp(cumulative_probability, 0.0, 1.0)
    cumulative_probability = torch.cummax(cumulative_probability, dim=1).values

    batch_size, length = cumulative_probability.shape
    zero = torch.zeros(batch_size, 1, device=cumulative_probability.device)
    padded = torch.cat([zero, cumulative_probability], dim=1)
    probability = (padded[:, 1:] - padded[:, :-1]) * mask.to(cumulative_probability.dtype)
    probability = probability / (probability.sum(dim=1, keepdim=True) + eps)

    day = torch.arange(
        1,
        length + 1,
        device=cumulative_probability.device,
        dtype=cumulative_probability.dtype,
    ).view(1, length)
    return (day * probability).sum(dim=1)


def date_loss_from_ids(id_vgp, id_rgp, mask_win, d1_true, dtotal_true):
    # Compute expected VGP and FGC durations in days from the probabilities that each period has ended.
    d1_hat = expected_day_from_cumulative_probability(1.0 - id_vgp, mask_win)
    dtotal_hat = expected_day_from_cumulative_probability(1.0 - (id_vgp + id_rgp), mask_win)
    loss = torch.mean((d1_hat - d1_true) ** 2) + torch.mean((dtotal_hat - dtotal_true) ** 2)
    return loss, d1_hat, dtotal_hat


def build_window_mask(lengths, window: int, padded_length: int, device):
    n_windows = padded_length - (window - 1)
    mask = torch.zeros(len(lengths), n_windows, device=device, dtype=torch.bool)
    for index, length in enumerate(lengths):
        valid_windows = max(length - (window - 1), 0)
        if valid_windows > 0:
            mask[index, :valid_windows] = True
    return mask


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_main = 0.0
    total_reg = 0.0
    for x, y, vgp_id, rgp_id, _, lengths in loader:
        x = x.to(device)
        y = y.to(device)
        vgp_id = vgp_id.to(device)
        rgp_id = rgp_id.to(device)

        optimizer.zero_grad()
        _, id_vgp, id_rgp, _, tt_reg = model(x, vgp_id, rgp_id)
        mask_win = build_window_mask(lengths, model.window, x.size(1), device)
        main_loss, _, _ = date_loss_from_ids(id_vgp, id_rgp, mask_win, y[:, 0], y[:, 1])
        loss = main_loss + tt_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item())
        total_main += float(main_loss.item())
        total_reg += float(tt_reg.item())

    n = max(len(loader), 1)
    return {"loss": total_loss / n, "main": total_main / n, "tt_reg": total_reg / n}


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_main = 0.0
    total_reg = 0.0
    for x, y, vgp_id, rgp_id, _, lengths in loader:
        x = x.to(device)
        y = y.to(device)
        vgp_id = vgp_id.to(device)
        rgp_id = rgp_id.to(device)

        _, id_vgp, id_rgp, _, tt_reg = model(x, vgp_id, rgp_id)
        mask_win = build_window_mask(lengths, model.window, x.size(1), device)
        main_loss, _, _ = date_loss_from_ids(id_vgp, id_rgp, mask_win, y[:, 0], y[:, 1])
        loss = main_loss + tt_reg

        total_loss += float(loss.item())
        total_main += float(main_loss.item())
        total_reg += float(tt_reg.item())

    n = max(len(loader), 1)
    return {"loss": total_loss / n, "main": total_main / n, "tt_reg": total_reg / n}


@torch.no_grad()
def infer_stage_rows(model, loader, device):
    model.eval()
    rows = []
    for x, y, vgp_id, rgp_id, keys, lengths in loader:
        x = x.to(device)
        y = y.to(device)
        vgp_id = vgp_id.to(device)
        rgp_id = rgp_id.to(device)

        _, id_vgp, id_rgp, adjusted_tt, _ = model(x, vgp_id, rgp_id)
        mask_win = build_window_mask(lengths, model.window, x.size(1), device)
        _, d1_hat, dtotal_hat = date_loss_from_ids(id_vgp, id_rgp, mask_win, y[:, 0], y[:, 1])

        d1_pred = torch.round(d1_hat).clamp(min=1).to(torch.long).cpu().numpy()
        dtotal_pred = torch.round(dtotal_hat).clamp(min=1).to(torch.long).cpu().numpy()
        d2_pred = (dtotal_pred - d1_pred).clip(min=0)
        d1_true = y[:, 0].cpu().numpy()
        dtotal_true = y[:, 1].cpu().numpy()
        d2_true = (dtotal_true - d1_true).clip(min=0)
        adjusted_tt = adjusted_tt.detach().cpu().numpy()

        for index, key in enumerate(keys):
            rows.append(
                {
                    "key": key,
                    "d1_pred": int(d1_pred[index]),
                    "d2_pred": int(d2_pred[index]),
                    "d_total_pred": int(dtotal_pred[index]),
                    "d1_true": float(d1_true[index]),
                    "d2_true": float(d2_true[index]),
                    "d_total_true": float(dtotal_true[index]),
                    "TT_vgp": float(adjusted_tt[index, 0]),
                    "TT_rgp": float(adjusted_tt[index, 1]),
                    "vgp_id": int(vgp_id[index].item()),
                    "rgp_id": int(rgp_id[index].item()),
                }
            )
    return rows


def compute_stage_metrics(stage_rows):
    if not stage_rows:
        return None
    df = pd.DataFrame(stage_rows)
    return (
        calc_metrics(df["d1_true"], df["d1_pred"]),
        calc_metrics(df["d2_true"], df["d2_pred"]),
        calc_metrics(df["d_total_true"], df["d_total_pred"]),
    )


def summarize_metrics(metrics_pack, set_name: str):
    if not metrics_pack:
        return None
    arr = np.array([metrics for _, metrics in metrics_pack], dtype=float)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)

    rows = []
    for stage_index, stage in enumerate(["d1", "d2", "d_total"]):
        for metric_index, metric in enumerate(["RMSE", "R2", "NRMSE"]):
            rows.append(
                {
                    "set": set_name,
                    "stage": stage,
                    "metric": metric,
                    "mean": float(mean[stage_index, metric_index]),
                    "std": float(std[stage_index, metric_index]),
                    "n_folds": int(arr.shape[0]),
                }
            )
    return pd.DataFrame(rows)


def load_pretrained_mlp(mlp_model, checkpoint_path: Path):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Pretrained MLP checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("mlp_state_dict")
            or checkpoint.get("state_dict")
            or checkpoint.get("model_state_dict")
            or checkpoint
        )
    else:
        state_dict = checkpoint
    mlp_model.load_state_dict(state_dict, strict=True)


def make_loader(dataset, batch_size: int, shuffle: bool):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_joint,
        drop_last=False,
    )


def split_keys(all_keys, station_map_csv: Path):
    station_kinds = read_station_kinds(station_map_csv)
    keys_ood_space = []
    keys_ood_year = []
    keys_in_domain = []
    for key in all_keys:
        station, year = parse_key_station_year(key)
        if year is None or station not in station_kinds:
            raise ValueError(f"Invalid year or unmapped station for {key} in {station_map_csv}")
        if station_kinds[station] == 0:
            keys_ood_space.append(key)
        elif year >= 2022:
            keys_ood_year.append(key)
        else:
            keys_in_domain.append(key)
    return sorted(keys_in_domain), sorted(keys_ood_space), sorted(keys_ood_year)


def build_model(config: TrainConfig, init_vgp, init_rgp, nv, nr, device):
    mlp_model = MLPModel(input_size=2, hidden_size=32, output_size=1)
    load_pretrained_mlp(mlp_model, config.pretrained_mlp)
    model = WindowGRUScale(
        mlp_model=mlp_model,
        nv=nv,
        nr=nr,
        init_vgp=init_vgp,
        init_rgp=init_rgp,
        input_size=4,
        hidden_size=config.hidden_size,
        window=config.window,
        tt_reg_lambda=config.tt_reg_lambda,
    ).to(device)
    return model


def build_optimizer(model, config: TrainConfig):
    main_params = []
    tt_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "vgp_delta" in name or "rgp_delta" in name:
            tt_params.append(parameter)
        else:
            main_params.append(parameter)
    return torch.optim.Adam(
        [
            {"params": main_params, "lr": config.learning_rate_main},
            {"params": tt_params, "lr": config.learning_rate_tt},
        ]
    )


def run_fold(
    config: TrainConfig,
    target_csv,
    output_dir: Path,
    train_keys,
    val_keys,
    fold_id: int,
    init_vgp,
    init_rgp,
    nv,
    nr,
    device,
):
    train_dataset = PhenologyDatasetJoint(
        config.feat_dir, config.label_csv, target_csv, config.window, include_keys=train_keys
    )
    val_dataset = PhenologyDatasetJoint(
        config.feat_dir, config.label_csv, target_csv, config.window, include_keys=val_keys
    )
    train_loader = make_loader(train_dataset, config.batch_size, shuffle=True)
    val_loader = make_loader(val_dataset, config.batch_size, shuffle=False)

    model = build_model(config, init_vgp, init_rgp, nv, nr, device)
    optimizer = build_optimizer(model, config)
    best_val = float("inf")
    best_path = output_dir / f"best_fold{fold_id}.pth"
    bad_epochs = 0

    for epoch in range(1, config.epochs + 1):
        train_stats = train_epoch(model, train_loader, optimizer, device)
        val_stats = eval_epoch(model, val_loader, device)
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Fold {fold_id} epoch {epoch:03d}: "
                f"train={train_stats['loss']:.5f}, val={val_stats['loss']:.5f}, "
                f"val_main={val_stats['main']:.5f}, val_reg={val_stats['tt_reg']:.5f}"
            )

        if val_stats["loss"] < best_val - 1e-6:
            best_val = val_stats["loss"]
            bad_epochs = 0
            torch.save({"model": model.state_dict()}, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                print(f"Fold {fold_id}: early stopping at epoch {epoch}.")
                break

    if not np.isfinite(best_val):
        raise ValueError(f"Fold {fold_id} did not produce a finite validation loss.")
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, val_loader, best_val


def evaluate_key_set(config: TrainConfig, target_csv, keys, model, device):
    if not keys:
        return []
    dataset = PhenologyDatasetJoint(
        config.feat_dir, config.label_csv, target_csv, config.window, include_keys=keys
    )
    loader = make_loader(dataset, config.batch_size, shuffle=False)
    return infer_stage_rows(model, loader, device)


def run_simulation(config: TrainConfig, sim_dir: Path, device):
    target_csv = sim_dir / "01_Initial_TT_Target.csv"
    if not target_csv.exists():
        print(f"Missing target file, skipped: {target_csv}")
        return

    # Exclude heat holdout station-years before fitting the thresholds and adjustment module or selecting checkpoints.
    heat_keys = pd.read_csv(config.heat_holdout_csv, usecols=["Station_year"], dtype=str)["Station_year"].str.strip()
    targets = pd.read_csv(target_csv)
    targets["Station_year"] = targets["Station_year"].astype(str).str.strip()
    targets = targets.loc[~targets["Station_year"].isin(heat_keys)].copy()
    if targets.empty or targets["Station_year"].duplicated().any():
        raise ValueError(f"Expected one target row per remaining station-year in {target_csv}")

    output_dir = sim_dir / "11_JointModel_Output"
    stage_dir = output_dir / "stage"
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    key_to_vgp_id, key_to_rgp_id, init_vgp, init_rgp, nv, nr = build_tt_levels(targets)
    dataset_all = PhenologyDatasetJoint(
        config.feat_dir, config.label_csv, targets, config.window, include_keys=None
    )
    keys_in_domain, keys_ood_space, keys_ood_year = split_keys(
        dataset_all.keys, config.station_map_csv
    )
    print(
        f"Simulation={sim_dir.name}; samples={len(dataset_all)}; "
        f"TT groups={len(set(key_to_vgp_id.values()))}x{len(set(key_to_rgp_id.values()))}; "
        f"in-domain={len(keys_in_domain)}, OOD-space={len(keys_ood_space)}, "
        f"OOD-year={len(keys_ood_year)}"
    )
    if not keys_in_domain:
        print(f"No in-domain keys available, skipped: {sim_dir}")
        return

    read_coords = pd.read_excel if Path(config.station_coords).suffix.lower() == ".xlsx" else pd.read_csv
    coords = read_coords(config.station_coords, usecols=["Station", "Lon", "Lat"], dtype={"Station": str})
    coords["Station"] = coords["Station"].str.strip()
    folds = spatial_fold_split(keys_in_domain, coords, n_splits=config.n_splits, seed=config.seed)
    cv_metrics = []
    ood_space_metrics = []
    ood_year_metrics = []
    all_stage_rows = []

    for fold_id, (train_keys, val_keys) in enumerate(folds, start=1):
        model, val_loader, best_val = run_fold(
            config,
            targets,
            output_dir,
            train_keys,
            val_keys,
            fold_id,
            init_vgp,
            init_rgp,
            nv,
            nr,
            device,
        )
        print(f"Fold {fold_id}: best validation loss={best_val:.6f}")

        val_rows = infer_stage_rows(model, val_loader, device)
        for row in val_rows:
            row["set"] = "CV_VAL"
            row["fold"] = fold_id
        pd.DataFrame(val_rows).to_csv(
            stage_dir / f"stage_fold{fold_id}_CV_VAL.csv", index=False, encoding="utf-8-sig"
        )
        metric = compute_stage_metrics(val_rows)
        if metric is not None:
            cv_metrics.append((fold_id, metric))
        all_stage_rows.extend(val_rows)

        ood_space_rows = evaluate_key_set(config, targets, keys_ood_space, model, device)
        for row in ood_space_rows:
            row["set"] = "OOD_SPACE"
            row["fold"] = fold_id
        if ood_space_rows:
            pd.DataFrame(ood_space_rows).to_csv(
                stage_dir / f"stage_fold{fold_id}_OOD_SPACE.csv",
                index=False,
                encoding="utf-8-sig",
            )
            metric = compute_stage_metrics(ood_space_rows)
            if metric is not None:
                ood_space_metrics.append((fold_id, metric))
            all_stage_rows.extend(ood_space_rows)

        ood_year_rows = evaluate_key_set(config, targets, keys_ood_year, model, device)
        for row in ood_year_rows:
            row["set"] = "OOD_YEAR"
            row["fold"] = fold_id
        if ood_year_rows:
            pd.DataFrame(ood_year_rows).to_csv(
                stage_dir / f"stage_fold{fold_id}_OOD_YEAR.csv",
                index=False,
                encoding="utf-8-sig",
            )
            metric = compute_stage_metrics(ood_year_rows)
            if metric is not None:
                ood_year_metrics.append((fold_id, metric))
            all_stage_rows.extend(ood_year_rows)

    summary_items = [
        (summarize_metrics(cv_metrics, "CV_VAL"), "summary_CV_VAL_mean_std.csv"),
        (summarize_metrics(ood_space_metrics, "OOD_SPACE"), "summary_OOD_SPACE_mean_std.csv"),
        (summarize_metrics(ood_year_metrics, "OOD_YEAR"), "summary_OOD_YEAR_mean_std.csv"),
    ]
    for summary, filename in summary_items:
        if summary is not None:
            summary.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")

    if all_stage_rows:
        pd.DataFrame(all_stage_rows).to_csv(
            output_dir / "all_stage_rows.csv", index=False, encoding="utf-8-sig"
        )
    print(f"Finished simulation: {sim_dir}")


def parse_args():
    data_dir = REPO_ROOT / "data"
    field_dir = data_dir / "field"
    simulation_dir = data_dir / "simulations"
    parser = ArgumentParser(description="Train AgroEvoDeep-Phe for daily-scale maize phenology simulation.")
    parser.add_argument(
        "--feat-dir",
        type=Path,
        default=field_dir / "climate",
    )
    parser.add_argument(
        "--label-csv",
        type=Path,
        default=field_dir / "Field_data.csv",
    )
    parser.add_argument(
        "--station-map-csv",
        type=Path,
        default=field_dir / "Province_station.csv",
    )
    parser.add_argument(
        "--pretrained-mlp",
        type=Path,
        default=REPO_ROOT / "outputs" / "pretraining" / "ArgoEvoDeep-Phe_model_pretrain.pth",
    )
    parser.add_argument(
        "--simulation-dirs",
        type=Path,
        nargs="+",
        default=[
            simulation_dir / "03_2X2_Simulation",
            simulation_dir / "04_2X3_Simulation",
            simulation_dir / "05_3X3_Simulation",
            simulation_dir / "06_3X4_Simulation",
            simulation_dir / "07_4X4_Simulation",
        ],
    )
    parser.add_argument("--station-coords", type=Path, default=field_dir / "coord.xlsx",
                        help="Station, Lon and Lat for spatial fivefold cross-validation (.xlsx or .csv).")
    parser.add_argument("--heat-holdout-csv", type=Path, default=field_dir / "01_TT_Calculated_heat_ood.csv",
                        help="Station_year keys reserved for the heat holdout set.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--learning-rate-main", type=float, default=1e-3)
    parser.add_argument("--learning-rate-tt", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--tt-reg-lambda", type=float, default=3e-2)
    return parser.parse_args()


def main():
    args = parse_args()
    config = TrainConfig(
        feat_dir=args.feat_dir,
        label_csv=args.label_csv,
        station_map_csv=args.station_map_csv,
        pretrained_mlp=args.pretrained_mlp,
        simulation_dirs=args.simulation_dirs,
        station_coords=args.station_coords,
        heat_holdout_csv=args.heat_holdout_csv,
        batch_size=args.batch_size,
        epochs=args.epochs,
        window=args.window,
        n_splits=args.n_splits,
        seed=args.seed,
        hidden_size=args.hidden_size,
        learning_rate_main=args.learning_rate_main,
        learning_rate_tt=args.learning_rate_tt,
        patience=args.patience,
        tt_reg_lambda=args.tt_reg_lambda,
    )
    seed_all(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    for sim_dir in config.simulation_dirs:
        run_simulation(config, sim_dir, device)


if __name__ == "__main__":
    main()
