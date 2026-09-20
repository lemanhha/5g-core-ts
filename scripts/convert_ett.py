"""Convert the raw ETT CSV files into the flat schema expected by
benchmark_5gc_forecasting.py, SPLIT by sampling frequency.

Why split
---------
PRICAI Reviewer 4 pointed out that ETTh (hourly) and ETTm (15-minute) have
different sampling frequencies, so using the same seasonal period P=24 for
both is wrong: P=24 is one day for ETTh, but only 6 hours for ETTm. A daily
seasonal period for ETTm should be P=96 (24h * 4 steps/hour).

This script therefore writes TWO output CSVs instead of one:
  - ett-small-hourly.csv  (ETTh1 + ETTh2, 14 series) -> run with --seasonal-period 24
  - ett-small-15min.csv   (ETTm1 + ETTm2, 14 series) -> run with --seasonal-period 96

Each of the 4 raw files (ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv) has
columns: date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT. Each of the 7 value
columns is exploded into its own series (series_id = "<file_stem>_<column>"),
matching the paper's "28 series" claim (4 files x 7 columns), now split
14/14 across the two frequency groups.

Usage:
    python scripts/convert_ett.py --raw-dir data/ett_raw --output-dir data
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Tuple

VALUE_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]

# file stem -> (frequency group, output filename)
FILE_GROUPS: Dict[str, Tuple[str, str]] = {
    "ETTh1": ("hourly", "ett-small-hourly.csv"),
    "ETTh2": ("hourly", "ett-small-hourly.csv"),
    "ETTm1": ("15min", "ett-small-15min.csv"),
    "ETTm2": ("15min", "ett-small-15min.csv"),
}

# Recommended --seasonal-period for benchmark_5gc_forecasting.py per group.
SEASONAL_PERIOD = {"hourly": 24, "15min": 96}


def convert(raw_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    rows_by_output: Dict[str, List[List[str]]] = {}

    for stem, (group, out_name) in FILE_GROUPS.items():
        raw_path = os.path.join(raw_dir, f"{stem}.csv")
        if not os.path.exists(raw_path):
            print(f"WARNING: {raw_path} not found, skipping.")
            continue
        with open(raw_path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                print(f"WARNING: {raw_path} has no header, skipping.")
                continue
            date_col = "date" if "date" in reader.fieldnames else reader.fieldnames[0]
            rows = list(reader)

        out_rows = rows_by_output.setdefault(out_name, [])
        for column in VALUE_COLUMNS:
            series_id = f"{stem}_{column}"
            for row in rows:
                timestamp = row[date_col]
                value = row.get(column, "")
                if value == "":
                    continue
                out_rows.append([timestamp, series_id, value])

        print(f"{stem}: {len(rows)} rows x {len(VALUE_COLUMNS)} columns -> group '{group}' ({out_name})")

    for out_name, out_rows in rows_by_output.items():
        out_path = os.path.join(output_dir, out_name)
        with open(out_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "series_id", "target"])
            writer.writerows(out_rows)
        series_count = len({r[1] for r in out_rows})
        print(f"Wrote {out_path}: {series_count} series, {len(out_rows)} rows")

    print()
    print("Recommended benchmark commands:")
    print(
        "  python benchmark_5gc_forecasting.py --input-csv data/ett-small-hourly.csv "
        f"--seasonal-period {SEASONAL_PERIOD['hourly']} --horizon 12 --stride 12 --train-ratio 0.7 "
        "--include-calibrated --calibrated-preset fast --include-global-best --include-simple-ensemble "
        "--output-dir results/ett-small-hourly"
    )
    print(
        "  python benchmark_5gc_forecasting.py --input-csv data/ett-small-15min.csv "
        f"--seasonal-period {SEASONAL_PERIOD['15min']} --horizon 12 --stride 12 --train-ratio 0.7 "
        "--include-calibrated --calibrated-preset fast --include-global-best --include-simple-ensemble "
        "--output-dir results/ett-small-15min"
    )
    print(
        "Report both groups' tables separately in the paper (or a weighted-average combined "
        "row), and note in Reproducibility why the seasonal period differs by group."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/ett_raw", help="Directory containing ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv.")
    parser.add_argument("--output-dir", default="data", help="Directory to write the converted CSVs into.")
    args = parser.parse_args()
    convert(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()