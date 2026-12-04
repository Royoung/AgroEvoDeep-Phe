"""Estimate initial cultivar thermal thresholds using one-dimensional k-medians.

The script estimates representative VGP and RGP thermal-time thresholds from
in-domain observations after excluding heat, spatial and temporal holdouts.
It can also assign fixed initial threshold pairs for the primary evaluation.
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


def read_thermal_requirements(value_csv, heat_holdout_csv):
    data = pd.read_csv(value_csv, dtype={"Station": str})
    data["Station"] = data["Station"].str.strip()
    years = pd.to_numeric(data["year"], errors="raise")
    if years.isna().any() or (years % 1 != 0).any() or data["Station"].isna().any():
        raise ValueError(f"Invalid station or year in {value_csv}")
    data["year"] = years.astype(int)
    data["Station_year"] = data["Station"] + "_" + data["year"].astype(str)
    if data["Station_year"].duplicated().any():
        raise ValueError(f"Duplicate station-years in {value_csv}")
    heat_keys = pd.read_csv(heat_holdout_csv, usecols=["Station_year"], dtype=str)
    return data.loc[~data["Station_year"].isin(heat_keys["Station_year"].str.strip())].copy()


def assign_targets(data, vgp_centres, rgp_centres, output):
    # For each observed target-year phase window, match cumulative TT to the nearest initial centre for that phase.
    for phase, centres in [("VGP", vgp_centres), ("RGP", rgp_centres)]:
        centres = np.sort(np.asarray(centres, dtype=float))
        values = data[phase + "_TT"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(centres).all():
            raise ValueError(f"Non-finite thermal requirement or initial centre for {phase}")
        if len(np.unique(centres)) != len(centres):
            raise ValueError(f"Duplicate initial centres for {phase}")
        distances = np.abs(values[:, None] - centres)
        data[phase + "_target"] = centres[distances.argmin(axis=1)]
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)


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
    parser.add_argument("--heat-holdout-csv", type=Path,
                        default=REPO_ROOT / "data" / "field" / "01_TT_Calculated_heat_ood.csv")
    parser.add_argument("--target-csv", type=Path, help="Write station-year assignments using both supplied centre lists.")
    parser.add_argument("--vgp-centres", nargs="+", type=float)
    parser.add_argument("--rgp-centres", nargs="+", type=float)
    parser.add_argument("--columns", nargs="+", default=["VGP_TT", "RGP_TT"])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--heldout-year", type=int, default=2022)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    data = read_thermal_requirements(args.value_csv, args.heat_holdout_csv)
    if any([args.target_csv, args.vgp_centres, args.rgp_centres]):
        if not all([args.target_csv, args.vgp_centres, args.rgp_centres]) or args.output_csv:
            raise ValueError("For assignment, supply --target-csv, --vgp-centres and --rgp-centres together, without --output-csv.")
        assign_targets(data, args.vgp_centres, args.rgp_centres, args.target_csv)
        print(f"Saved {len(data)} assigned station-years to {args.target_csv}")
        return

    stations = pd.read_csv(args.station_map_csv, dtype={"Station": str})
    kinds = pd.to_numeric(stations["Kind"], errors="raise")
    stations["Station"] = stations["Station"].str.strip()
    if kinds.isna().any() or stations["Station"].isna().any() or stations["Station"].duplicated().any():
        raise ValueError(f"Expected one valid Kind per station in {args.station_map_csv}")
    missing = sorted(set(data["Station"]) - set(stations["Station"]))
    if missing:
        raise ValueError(f"Stations missing from {args.station_map_csv}: {missing}")
    in_domain = stations.loc[kinds.ne(0), "Station"].str.strip()
    training = data.loc[data["Station"].isin(in_domain) & (data["year"] < args.heldout_year)]
    rows = []
    for column in args.columns:
        values = pd.to_numeric(training[column], errors="raise").to_numpy(dtype=float)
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
                    "rounded_center": round(center / 10) * 10,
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
