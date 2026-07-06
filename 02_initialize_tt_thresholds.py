"""Initialize phenological thermal-time thresholds with 1D k-medians.

The script estimates representative VGP and RGP thermal-time thresholds from
field observations after excluding spatial OOD stations and held-out years.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent


def k_medians_1d(values: np.ndarray, k: int):
    """Solve the globally optimal 1D k-medians objective by dynamic programming."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        raise ValueError("No valid values were provided.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if k > x.size:
        raise ValueError(f"k={k} is larger than the valid sample size n={x.size}.")

    x.sort()
    n = x.size
    prefix = np.zeros(n + 1, dtype=float)
    prefix[1:] = np.cumsum(x)

    def segment_cost(i: int, j: int) -> float:
        median_index = (i + j) // 2
        median = x[median_index]
        left_sum = prefix[median_index + 1] - prefix[i]
        right_sum = prefix[j + 1] - prefix[median_index + 1]
        left_cost = median * (median_index - i + 1) - left_sum
        right_cost = right_sum - median * (j - median_index)
        return float(left_cost + right_cost)

    cost = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            cost[i, j] = segment_cost(i, j)

    inf = 1e100
    dp = np.full((k + 1, n), inf, dtype=float)
    parent = np.full((k + 1, n), -1, dtype=int)

    for j in range(n):
        dp[1, j] = cost[0, j]
        parent[1, j] = 0

    for t in range(2, k + 1):
        for j in range(t - 1, n):
            for p in range(t - 1, j + 1):
                value = dp[t - 1, p - 1] + cost[p, j]
                if value < dp[t, j]:
                    dp[t, j] = value
                    parent[t, j] = p

    centers = []
    t = k
    j = n - 1
    while t >= 1:
        i = parent[t, j]
        median_index = (i + j) // 2
        centers.append(float(x[median_index]))
        j = i - 1
        t -= 1

    centers.sort()
    return centers, float(dp[k, n - 1])


def load_training_values(
    value_csv: Path,
    station_map_csv: Path,
    column: str,
    heldout_year: int,
):
    values_df = pd.read_csv(value_csv)
    required = {"Station", "year", column}
    missing = required - set(values_df.columns)
    if missing:
        raise ValueError(f"Value CSV missing columns: {sorted(missing)}")

    station_df = pd.read_csv(station_map_csv)
    required_station = {"Station", "Kind"}
    missing_station = required_station - set(station_df.columns)
    if missing_station:
        raise ValueError(f"Station map missing columns: {sorted(missing_station)}")

    station_df["Kind"] = pd.to_numeric(station_df["Kind"], errors="coerce")
    valid_stations = (
        station_df.loc[station_df["Kind"].fillna(0) != 0, "Station"]
        .astype(str)
        .str.strip()
        .unique()
    )

    values_df["Station"] = values_df["Station"].astype(str).str.strip()
    values_df["year"] = pd.to_numeric(values_df["year"], errors="coerce")
    selected = values_df.loc[
        values_df["Station"].isin(valid_stations)
        & values_df["year"].notna()
        & (values_df["year"] < heldout_year),
        column,
    ]
    if selected.empty:
        raise ValueError("No samples remain after station and year filtering.")

    return pd.to_numeric(selected, errors="coerce").to_numpy()


def parse_args():
    parser = ArgumentParser(description="Initialize TT thresholds with 1D k-medians.")
    parser.add_argument(
        "--value-csv",
        type=Path,
        default=REPO_ROOT / "data" / "field" / "01_TT_Calculated.csv",
    )
    parser.add_argument(
        "--station-map-csv",
        type=Path,
        default=REPO_ROOT / "data" / "field" / "Province_station.csv",
    )
    parser.add_argument("--columns", nargs="+", default=["VGP_TT", "RGP_TT"])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--heldout-year", type=int, default=2022)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for column in args.columns:
        values = load_training_values(
            args.value_csv,
            args.station_map_csv,
            column=column,
            heldout_year=args.heldout_year,
        )
        centers, objective = k_medians_1d(values, k=args.k)
        valid_n = int(np.sum(~np.isnan(values.astype(float))))
        print(f"{column}: n={valid_n}, k={args.k}, objective={objective:.6f}")
        for index, center in enumerate(centers, start=1):
            print(f"  center_{index}: {center:.6f}")
            rows.append(
                {
                    "column": column,
                    "center_index": index,
                    "center": center,
                    "objective": objective,
                    "n": valid_n,
                }
            )

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output_csv, index=False)
        print(f"Saved threshold centers to: {args.output_csv}")


if __name__ == "__main__":
    main()
