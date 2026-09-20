"""Convert the Datadog BOOM dataset (HuggingFace: Datadog/BOOM) into the flat
CSV schema expected by benchmark_5gc_forecasting.py, at VARIATE granularity.

Why this version is different from the original convert_boom.py
------------------------------------------------------------------
BOOM is organized as 2,807 series folders named "ds-<id>-<freq>". Each
folder's arrow file can contain ONE OR MORE rows ("variates") — the
official BOOM release totals 32,887 variates across those 2,807 series
(see https://huggingface.co/datasets/Datadog/BOOM). The earlier version of
this script only read row 0 of each folder (`ds[0]`), silently discarding
any additional variates in multivariate series folders, so it could reach
at most 2,807 distinct series regardless of --num-series.

This version reads EVERY row of every scanned folder's arrow file and
treats each row as its own forecastable series (series_id), the same way
convert_ett.py explodes each raw ETT column into its own series. It also
supports drawing several independent, still-deterministic subsets of the
same size (--subset-index) so BOOM-mini/BOOM-medium can be replaced by one
unified "BOOM benchmark" that reports mean +/- CI across subset draws,
instead of two arbitrarily-sized one-off experiments.

Usage
-----
    # Single canonical subset of 32 variates (reproduces old BOOM-medium-32 role)
    python scripts/convert_boom.py --num-variates 32 --output data/boom-32.csv

    # A second, independent 32-variate subset for confidence-interval reporting
    python scripts/convert_boom.py --num-variates 32 --subset-index 1 --output data/boom-32-run2.csv

    # A larger subset, scanning only the first 500 folders for speed while testing
    python scripts/convert_boom.py --num-variates 128 --max-folders-scan 500 --output data/boom-128.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterator, List, Optional

from datasets import Dataset
from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "Datadog/BOOM"
REPO_TYPE = "dataset"

# BOOM freq strings are pandas-style aliases, e.g. "T" (1 min), "5T", "10S", "H".
_UNIT_TO_TIMEDELTA = {
    "S": timedelta(seconds=1),
    "T": timedelta(minutes=1),
    "MIN": timedelta(minutes=1),
    "H": timedelta(hours=1),
    "D": timedelta(days=1),
    "W": timedelta(weeks=1),
}


def freq_to_timedelta(freq: str) -> timedelta:
    freq = freq.strip()
    i = 0
    while i < len(freq) and freq[i].isdigit():
        i += 1
    num = int(freq[:i]) if i > 0 else 1
    unit = freq[i:].upper()
    if unit not in _UNIT_TO_TIMEDELTA:
        raise ValueError(f"Unsupported BOOM frequency unit: {freq!r}")
    return num * _UNIT_TO_TIMEDELTA[unit]


@dataclass
class Variate:
    series_id: str
    start: str
    freq: str
    target: List[float]


def list_series_folders() -> List[str]:
    files = list_repo_files(REPO_ID, repo_type=REPO_TYPE)
    folders = sorted({f.split("/")[0] for f in files if f.startswith("ds-") and f.endswith(".arrow")})
    return folders


def load_folder_variates(folder: str) -> List[Variate]:
    """Load every row (variate) of one BOOM series folder."""
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        filename=f"{folder}/data-00000-of-00001.arrow",
    )
    ds = Dataset.from_file(local_path)
    variates: List[Variate] = []
    n_rows = len(ds)
    for row_idx in range(n_rows):
        row = ds[row_idx]
        item_id = row.get("item_id") or f"{folder}-v{row_idx}"
        # Only disambiguate the series_id with the row index/item_id when the
        # folder actually holds more than one variate, so single-variate
        # folders keep the same series_id as before (no unnecessary churn).
        series_id = f"{folder}__{item_id}" if n_rows > 1 else folder
        variates.append(
            Variate(
                series_id=series_id,
                start=row["start"],
                freq=row["freq"],
                target=list(row["target"]),
            )
        )
    return variates


def iter_eligible_variates(
    folders: List[str],
    min_length: int,
    max_folders_scan: Optional[int],
) -> Iterator[Variate]:
    """Scan folders in deterministic sorted order, yielding every variate
    with at least min_length points. Reports multivariate folders as they
    are found so you can see how much extra data this recovers versus the
    old ds[0]-only approach."""
    scanned = 0
    multivariate_folders = 0
    for folder in folders:
        if max_folders_scan is not None and scanned >= max_folders_scan:
            break
        scanned += 1
        try:
            variates = load_folder_variates(folder)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {folder}: load error ({exc})", file=sys.stderr)
            continue
        if len(variates) > 1:
            multivariate_folders += 1
            print(f"  {folder}: {len(variates)} variates (multivariate)", file=sys.stderr)
        for variate in variates:
            if len(variate.target) < min_length:
                continue
            yield variate
        if scanned % 50 == 0:
            print(f"  ...scanned {scanned} folders so far ({multivariate_folders} multivariate)", file=sys.stderr)


def _evenly_spaced_indices(n: int, k: int) -> List[int]:
    """Pick k indices out of range(n), spread evenly (systematic sampling),
    used both for the top-level block split and for sampling within a
    block."""
    if k <= 0 or n <= k:
        return list(range(n))
    step = n / float(k)
    indices = []
    used = set()
    for i in range(k):
        idx = int(round(i * step))
        while idx in used and idx + 1 < n:
            idx += 1
        if idx not in used:
            used.add(idx)
            indices.append(idx)
    return sorted(indices)[:k]


def select_subset(
    variates: List[Variate],
    num_variates: int,
    subset_index: int,
    num_draws: int = 3,
) -> List[Variate]:
    """Deterministic, reproducible selection of num_variates out of variates,
    sorted by series_id (same ordering principle as the router's own
    select_series_subset).

    Draws num_draws NON-OVERLAPPING blocks from the full sorted candidate
    list first (subset_index picks which block), then samples num_variates
    evenly-spaced items WITHIN that block. This replaces an earlier version
    that only phase-shifted an evenly-spaced stride across the whole list --
    the shift was too small relative to the stride, so the resulting subsets
    overlapped too much to serve as independent draws for confidence-interval
    reporting. Blocks give disjoint subsets (like the "chunks of 32" idea);
    within-block even sampling still avoids clustering on whatever the
    series_id sort order happens to correlate with.

    NOTE: series_id sort order is alphabetical over BOOM folder/item names --
    it carries no timing/periodicity meaning, so this only affects WHICH
    series enter the benchmark, not anything about seasonal period.
    """
    ordered = sorted(variates, key=lambda v: v.series_id)
    n = len(ordered)
    if num_variates <= 0 or n <= num_variates:
        return ordered

    num_draws = max(1, num_draws)
    subset_index = subset_index % num_draws
    block_size = n // num_draws
    block_start = subset_index * block_size
    block_end = n if subset_index == num_draws - 1 else block_start + block_size
    block = ordered[block_start:block_end]

    if num_variates >= len(block):
        return block
    indices = _evenly_spaced_indices(len(block), num_variates)
    return [block[i] for i in indices]


def summarize_frequencies(variates: List[Variate], label: str) -> None:
    counts: Dict[str, int] = {}
    for v in variates:
        counts[v.freq] = counts.get(v.freq, 0) + 1
    print(f"Frequency distribution in {label} ({len(variates)} variates):", file=sys.stderr)
    for freq, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"    {freq:>6}: {count}", file=sys.stderr)


def group_by_freq(variates: List[Variate]) -> Dict[str, List[Variate]]:
    groups: Dict[str, List[Variate]] = {}
    for v in variates:
        groups.setdefault(v.freq, []).append(v)
    return groups


def recommended_seasonal_period(freq: str) -> int:
    """Steps per day for this BOOM frequency, e.g. 5T -> 288, matching the
    paper's own "seasonal period 288 = daily cycle at 5-minute granularity"
    convention. Use this as --seasonal-period when benchmarking this
    frequency group."""
    seconds = freq_to_timedelta(freq).total_seconds()
    return max(1, round(86400.0 / seconds))


def _insert_suffix_before_ext(path: str, suffix: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}_{suffix}{ext or '.csv'}"


def load_cache(path: str) -> List[Variate]:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def save_cache(path: str, variates: List[Variate]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(variates, handle)


def write_csv(variates: List[Variate], output_path: str) -> None:
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "series_id", "target"])
        for variate in variates:
            step = freq_to_timedelta(variate.freq)
            start = datetime.fromisoformat(variate.start.replace("Z", "+00:00"))
            for i, value in enumerate(variate.target):
                ts = start + i * step
                writer.writerow([ts.isoformat(), variate.series_id, value])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-variates", type=int, required=True,
                         help="Number of variates to include in the output CSV.")
    parser.add_argument("--min-length", type=int, default=400,
                         help="Skip variates shorter than this many points (default: 400).")
    parser.add_argument("--max-folders-scan", type=int, default=None,
                         help="Stop after scanning this many series folders (safety valve; "
                              "omit to scan all 2,807 folders).")
    parser.add_argument("--subset-index", type=int, default=0,
                         help="Which of the --num-draws non-overlapping blocks to draw from "
                              "(0-indexed). Use 0, 1, 2, ... up to num-draws-1 to draw "
                              "disjoint, independent subsets of the SAME size for "
                              "confidence-interval reporting across BOOM sample draws.")
    parser.add_argument("--num-draws", type=int, default=3,
                         help="Number of non-overlapping blocks the eligible candidate list is "
                              "split into before sampling (default: 3, matching --subset-index "
                              "0/1/2). Must be the SAME value across all draws of a given size "
                              "for the blocks to line up.")
    parser.add_argument("--freq-filter", default="",
                         help="Optional: only keep variates with this exact BOOM freq string "
                              "(e.g. '5T'). Mutually exclusive with --auto-freq-group.")
    parser.add_argument("--auto-freq-group", action="store_true",
                         help="Instead of one mixed-frequency CSV, group eligible variates by "
                              "BOOM freq and write ONE CSV PER FREQUENCY (subset selection "
                              "applied independently within each frequency group), plus the "
                              "recommended --seasonal-period for each. This avoids mixing "
                              "frequencies under one fixed seasonal period -- the same class "
                              "of issue PRICAI Reviewer 4 flagged for ETTh/ETTm -- without "
                              "forcing you to pick a single frequency via --freq-filter. "
                              "--output is used as a base path; each group's file is named "
                              "'<base>_<freq>.csv'.")
    parser.add_argument("--top-freqs", type=int, default=0,
                         help="With --auto-freq-group: only keep the N most abundant "
                              "frequencies (by eligible-variate count), instead of every "
                              "frequency found. Use the SAME value and the SAME --cache-file "
                              "for your --num-variates 32 and --num-variates 128 runs so both "
                              "sizes end up covering the exact same N frequencies (same N "
                              "distinct seasonal periods, one file per frequency per size). "
                              "0 (default) keeps all frequencies with enough eligible variates.")
    parser.add_argument("--cache-file", default="",
                         help="Path to cache the scanned eligible-variate list (pickle). If the "
                              "file exists, it is loaded instead of re-scanning HuggingFace "
                              "(no network calls). If it doesn't exist, this run scans as "
                              "usual and then writes the cache. Reuse the SAME --cache-file "
                              "across your --num-variates 32 and 128 runs so both are drawn "
                              "from the identical scanned population and only need to hit the "
                              "network once in total.")
    parser.add_argument("--output", required=True, help="Output CSV path (base path when --auto-freq-group is set).")
    args = parser.parse_args()
    if args.freq_filter and args.auto_freq_group:
        raise SystemExit("--freq-filter and --auto-freq-group are mutually exclusive.")

    if args.cache_file and os.path.exists(args.cache_file):
        print(f"Loading cached eligible-variate scan from {args.cache_file} (no network calls)...")
        candidates = load_cache(args.cache_file)
        print(f"Loaded {len(candidates)} eligible variates from cache.")
    else:
        print("Listing BOOM series folders on HuggingFace...")
        folders = list_series_folders()
        print(f"Found {len(folders)} series folders (official BOOM release: 2,807 series, 32,887 variates).")

        print(f"Scanning folders for variates with >= {args.min_length} points"
              + (f" (up to {args.max_folders_scan} folders)" if args.max_folders_scan else " (all folders)")
              + " ...")
        candidates = list(iter_eligible_variates(folders, args.min_length, args.max_folders_scan))
        print(f"Collected {len(candidates)} eligible variates from scanned folders.")
        if args.cache_file:
            save_cache(args.cache_file, candidates)
            print(f"Saved scan cache to {args.cache_file} (reuse it for your next run, e.g. --num-variates 128).")
    summarize_frequencies(candidates, "eligible candidates (before subset selection)")

    if args.freq_filter:
        before = len(candidates)
        candidates = [v for v in candidates if v.freq == args.freq_filter]
        print(f"--freq-filter={args.freq_filter!r}: kept {len(candidates)}/{before} variates.", file=sys.stderr)

    if args.auto_freq_group:
        groups = group_by_freq(candidates)
        # Only frequencies with enough eligible variates for THIS run's
        # --num-variates are even usable; rank those by abundance so
        # --top-freqs picks the same winners regardless of --num-variates
        # (32 vs 128), as long as --cache-file/--max-folders-scan are equal.
        usable_freqs = [f for f in groups if len(groups[f]) >= args.num_variates]
        usable_freqs.sort(key=lambda f: -len(groups[f]))
        if args.top_freqs > 0:
            chosen_freqs = usable_freqs[: args.top_freqs]
            if len(chosen_freqs) < args.top_freqs:
                print(f"WARNING: only {len(chosen_freqs)} frequencies have >= {args.num_variates} "
                      f"eligible variates, fewer than --top-freqs={args.top_freqs}. Increase "
                      f"--max-folders-scan (or rebuild --cache-file) to find more.", file=sys.stderr)
        else:
            chosen_freqs = usable_freqs

        print()
        print("Auto-freq-group: writing one CSV per BOOM frequency.")
        print(f"{'freq':>8}  {'eligible':>8}  {'selected':>8}  {'recommended --seasonal-period':>30}  output")
        skipped = [f for f in groups if f not in chosen_freqs]
        for freq in chosen_freqs:
            group_variates = groups[freq]
            selected = select_subset(group_variates, args.num_variates, args.subset_index, args.num_draws)
            out_path = _insert_suffix_before_ext(args.output, freq)
            write_csv(selected, out_path)
            period = recommended_seasonal_period(freq)
            print(f"{freq:>8}  {len(group_variates):>8}  {len(selected):>8}  {period:>30}  {out_path}")
        for freq in skipped:
            reason = "not in top-freqs" if len(groups[freq]) >= args.num_variates else "fewer eligible than --num-variates"
            print(f"{freq:>8}  {len(groups[freq]):>8}  {'skip':>8}  ({reason})")
        return

    if len(candidates) < args.num_variates:
        print(f"WARNING: only {len(candidates)} eligible variates found, fewer than the "
              f"requested {args.num_variates}. Increase --max-folders-scan, lower "
              f"--min-length / --num-variates, or drop --freq-filter.", file=sys.stderr)

    selected = select_subset(candidates, args.num_variates, args.subset_index, args.num_draws)
    print(f"Selected {len(selected)} variates (requested {args.num_variates}, "
          f"subset-index {args.subset_index}/{args.num_draws}).")
    summarize_frequencies(selected, "final selected subset")
    if not args.freq_filter and len({v.freq for v in selected}) > 1:
        print("NOTE: selected subset mixes multiple BOOM frequencies under one fixed "
              "--seasonal-period downstream in the benchmark -- same class of issue as the "
              "ETTh/ETTm seasonal-period mismatch PRICAI Reviewer 4 flagged. Rerun with "
              "--auto-freq-group to split by frequency automatically, or --freq-filter to "
              "keep just one.", file=sys.stderr)

    write_csv(selected, args.output)
    print(f"Wrote {args.output}")
    print(f"Variates written: {len(selected)}")


if __name__ == "__main__":
    main()