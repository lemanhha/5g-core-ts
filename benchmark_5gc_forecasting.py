#!/usr/bin/env python
"""Benchmark event-aware time-series forecasting for 5G Core KPIs.

This script is intentionally dependency-free so it can run on a clean Python
installation. It compares simple baselines with a feasible 5G Core improvement:
lag-based forecasting augmented with known operational covariates such as
deploy, autoscale, failover/maintenance windows, and traffic-load forecasts.

Changes in this revision (addressing PRICAI reviewer feedback)
----------------------------------------------------------------
1. Toto2Forecast no longer clips predictions to nonnegative values. The BOOM
   CSV contains signed normalized targets, and clipping only Toto's output
   while every router candidate preserves sign was an unfair comparison
   (flagged by all four PRICAI reviewers).
2. EventAwareRidge is now ALSO available as a candidate inside
   ValidationRouterForecast (as "SignedEventAwareRidge"), activated only when
   covariate_names is non-empty. Previously it was claimed as an integrated
   component in the paper's Contributions but was never actually reachable
   by the router (PRICAI reviewers 1 and 4). It remains available as a
   separate standalone baseline too, for backward comparability.
3. Two new baselines share the router's own candidate library
   (_router_candidate_factories) so all three "routing-family" models are
   directly comparable:
     - GlobalBestForecast: picks ONE candidate for the WHOLE dataset (by
       aggregate validation MAE across all series), then uses it everywhere.
       Tests whether V5G-Core-TS's per-series routing beats one fixed model
       for everyone.
     - SimpleEnsembleForecast: fits every candidate per series and blends
       their forecasts (uniform average or 1/ValMAE-weighted average)
       instead of selecting a single winner. Tests whether routing's
       argmin selection beats simply blending the same candidates.
   Both were explicitly requested by PRICAI reviewers 1 and 4.
4. Per-series rows for the router now record which candidate was selected
   (MetricRow.extra), and a candidate-selection-frequency table is written
   alongside the usual outputs, so readers can see what the router is
   actually doing instead of only the aggregate MAE (PRICAI reviewers 1, 3,
   and 4 all asked for this).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
from collections import Counter

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


EPS = 1e-9


@dataclass
class SeriesData:
    series_id: str
    timestamps: List[datetime]
    y: List[float]
    covariates: Dict[str, List[float]]


@dataclass
class MetricRow:
    model: str
    series_id: str
    n_predictions: int
    mae: float
    rmse: float
    smape: float
    mase: float
    extra: str = ""  # for router-family models: which candidate was selected/used


def parse_timestamp(value: str) -> datetime:
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                pass
    raise ValueError(f"Unsupported timestamp format: {value!r}")


def iso_no_tz(ts: datetime) -> str:
    return ts.replace(tzinfo=None).isoformat(sep=" ")


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def build_event_window(points: int, starts: Iterable[int], duration: int) -> List[float]:
    values = [0.0] * points
    for start in starts:
        for idx in range(max(0, start), min(points, start + duration)):
            values[idx] = 1.0
    return values


def generate_synthetic_5gc(
    points: int,
    freq_minutes: int,
    seed: int,
) -> List[SeriesData]:
    rng = random.Random(seed)
    start_ts = datetime(2026, 1, 1)
    timestamps = [start_ts + timedelta(minutes=freq_minutes * i) for i in range(points)]
    steps_per_day = max(1, int(round(24 * 60 / freq_minutes)))
    steps_per_week = steps_per_day * 7

    planned_deploys = [int(points * p) for p in (0.22, 0.48, 0.74)]
    scale_events = [int(points * p) for p in (0.18, 0.36, 0.58, 0.83)]
    failovers = [int(points * p) for p in (0.41, 0.69)]
    maintenance = [int(points * p) for p in (0.31, 0.62)]

    deploy_window = build_event_window(points, planned_deploys, max(6, steps_per_day // 18))
    scale_window = build_event_window(points, scale_events, max(8, steps_per_day // 12))
    failover_window = build_event_window(points, failovers, max(4, steps_per_day // 36))
    maintenance_window = build_event_window(points, maintenance, max(10, steps_per_day // 10))

    traffic_load: List[float] = []
    for i in range(points):
        daily = 0.55 + 0.28 * math.sin(2 * math.pi * (i % steps_per_day) / steps_per_day - 1.0)
        weekly = 0.08 * math.sin(2 * math.pi * (i % steps_per_week) / steps_per_week + 0.4)
        event_bump = 0.20 if maintenance_window[i] else 0.0
        noise = rng.gauss(0.0, 0.025)
        traffic_load.append(min(1.25, max(0.05, daily + weekly + event_bump + noise)))

    common_covariates = {
        "traffic_load": traffic_load,
        "deploy_window": deploy_window,
        "scale_window": scale_window,
        "failover_window": failover_window,
        "maintenance_window": maintenance_window,
    }

    specs = [
        {
            "series_id": "amf_registration_latency_ms",
            "base": 22.0,
            "daily_amp": 5.0,
            "traffic_coef": 18.0,
            "deploy_impact": 16.0,
            "scale_impact": -5.0,
            "failover_impact": 45.0,
            "maintenance_impact": 10.0,
            "noise": 2.6,
            "floor": 1.0,
        },
        {
            "series_id": "smf_pdu_session_failure_rate",
            "base": 0.18,
            "daily_amp": 0.10,
            "traffic_coef": 0.55,
            "deploy_impact": 1.10,
            "scale_impact": 0.18,
            "failover_impact": 2.30,
            "maintenance_impact": 0.42,
            "noise": 0.08,
            "floor": 0.0,
        },
        {
            "series_id": "upf_downlink_throughput_gbps",
            "base": 70.0,
            "daily_amp": 12.0,
            "traffic_coef": 150.0,
            "deploy_impact": -8.0,
            "scale_impact": 18.0,
            "failover_impact": -32.0,
            "maintenance_impact": 10.0,
            "noise": 6.0,
            "floor": 0.0,
        },
        {
            "series_id": "nrf_discovery_error_rate",
            "base": 0.05,
            "daily_amp": 0.03,
            "traffic_coef": 0.18,
            "deploy_impact": 0.62,
            "scale_impact": 0.06,
            "failover_impact": 1.25,
            "maintenance_impact": 0.22,
            "noise": 0.05,
            "floor": 0.0,
        },
    ]

    series_list: List[SeriesData] = []
    for spec in specs:
        values: List[float] = []
        prev = float(spec["base"])
        for i in range(points):
            daily = float(spec["daily_amp"]) * math.sin(
                2 * math.pi * (i % steps_per_day) / steps_per_day - 0.5
            )
            level = (
                float(spec["base"])
                + daily
                + float(spec["traffic_coef"]) * traffic_load[i]
                + float(spec["deploy_impact"]) * deploy_window[i]
                + float(spec["scale_impact"]) * scale_window[i]
                + float(spec["failover_impact"]) * failover_window[i]
                + float(spec["maintenance_impact"]) * maintenance_window[i]
            )
            # A mild autoregressive component makes lag information useful while
            # preserving event-driven jumps that need covariates.
            level = 0.72 * level + 0.28 * prev
            if "error_rate" in str(spec["series_id"]) or "failure_rate" in str(spec["series_id"]):
                if rng.random() < 0.025 and not (deploy_window[i] or failover_window[i]):
                    level += rng.uniform(0.2, 0.9)
                if rng.random() < 0.12 and level < 0.35:
                    level *= rng.uniform(0.0, 0.35)
            noisy = level + rng.gauss(0.0, float(spec["noise"]))
            value = max(float(spec["floor"]), noisy)
            values.append(value)
            prev = value
        covariates = {name: vals[:] for name, vals in common_covariates.items()}
        series_list.append(
            SeriesData(
                series_id=str(spec["series_id"]),
                timestamps=timestamps[:],
                y=values,
                covariates=covariates,
            )
        )

    return series_list


def load_series_from_csv(
    path: str,
    timestamp_col: str,
    series_col: str,
    target_col: str,
    covariates_arg: str,
) -> Tuple[List[SeriesData], List[str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row.")
        fieldnames = reader.fieldnames
        required = {timestamp_col, target_col}
        missing = [name for name in required if name not in fieldnames]
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")
        has_series_col = series_col in fieldnames
        if covariates_arg:
            covariate_names = [name.strip() for name in covariates_arg.split(",") if name.strip()]
        else:
            excluded = {timestamp_col, target_col}
            if has_series_col:
                excluded.add(series_col)
            covariate_names = [name for name in fieldnames if name not in excluded]

        grouped: Dict[str, List[Tuple[datetime, float, Dict[str, float]]]] = {}
        for row_idx, row in enumerate(reader, start=2):
            try:
                ts = parse_timestamp(row[timestamp_col])
                y = float(row[target_col])
            except Exception as exc:
                raise ValueError(f"Invalid timestamp/target at CSV row {row_idx}: {exc}") from exc
            sid = row[series_col] if has_series_col else "series"
            covs: Dict[str, float] = {}
            for name in covariate_names:
                raw = row.get(name, "")
                try:
                    covs[name] = float(raw) if raw != "" else 0.0
                except ValueError:
                    covs[name] = 0.0
            grouped.setdefault(sid, []).append((ts, y, covs))

    series_list: List[SeriesData] = []
    for sid, rows in grouped.items():
        rows.sort(key=lambda item: item[0])
        timestamps = [item[0] for item in rows]
        values = [item[1] for item in rows]
        covariates = {name: [] for name in covariate_names}
        for _, _, covs in rows:
            for name in covariate_names:
                covariates[name].append(covs.get(name, 0.0))
        series_list.append(SeriesData(series_id=sid, timestamps=timestamps, y=values, covariates=covariates))

    return series_list, covariate_names


def write_series_csv(series_list: Sequence[SeriesData], path: str) -> None:
    covariate_names = sorted({name for series in series_list for name in series.covariates})
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "series_id", "target"] + covariate_names)
        for series in series_list:
            for i, ts in enumerate(series.timestamps):
                writer.writerow(
                    [iso_no_tz(ts), series.series_id, f"{series.y[i]:.8f}"]
                    + [f"{series.covariates.get(name, [0.0] * len(series.y))[i]:.8f}" for name in covariate_names]
                )


class StandardizedRidge:
    """Standardized ridge regression: z-score features, then solve the
    regularized normal equations (Z'Z + diag(EPS, alpha, alpha, ...)) beta =
    Z'y, where Z = [1, standardized features]. This mirrors the original
    hand-rolled Gaussian-elimination version's math exactly (same
    standardization, same regularization pattern -- intercept regularized
    only by EPS for numerical stability, every other coefficient by alpha),
    but delegates standardization and the linear solve to NumPy's BLAS-backed
    routines instead of pure-Python loops. This is the actual bottleneck fix
    for training speed: per-series/per-candidate matrices here are small
    (tens of features), so a GPU would not meaningfully help (transfer
    overhead per tiny matrix can exceed the compute saved) -- vectorized CPU
    BLAS via NumPy is the right lever, and it works identically whether the
    benchmark runs locally or on a Colab CPU/GPU runtime (NumPy needs no
    GPU). Toto2Forecast remains the only genuinely GPU-accelerated model.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.mean_: Optional["np.ndarray"] = None
        self.std_: Optional["np.ndarray"] = None
        self.beta_: Optional["np.ndarray"] = None
        self.fallback = 0.0

    def fit(self, x_rows: Sequence[Sequence[float]], y_values: Sequence[float]) -> None:
        if not x_rows or not y_values:
            self.fallback = 0.0
            self.beta_ = None
            return
        x = np.asarray(x_rows, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        self.fallback = float(y.mean())

        variance = x.var(axis=0)  # population variance, matches mean((v - mean)^2)
        self.std_ = np.sqrt(np.maximum(variance, EPS))
        self.mean_ = x.mean(axis=0)

        z = np.hstack([np.ones((x.shape[0], 1)), (x - self.mean_) / self.std_])
        n_features_plus1 = z.shape[1]
        reg_diag = np.empty(n_features_plus1, dtype=np.float64)
        reg_diag[0] = EPS  # intercept: tiny ridge for numerical stability only
        reg_diag[1:] = self.alpha  # every real feature: full ridge penalty

        xtx = z.T @ z + np.diag(reg_diag)
        xty = z.T @ y
        try:
            self.beta_ = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            self.beta_ = None

    def predict(self, row: Sequence[float]) -> float:
        if self.beta_ is None:
            return self.fallback
        r = np.asarray(row, dtype=np.float64)
        z = np.concatenate(([1.0], (r - self.mean_) / self.std_))
        return float(z @ self.beta_)


class ForecastModel:
    name = "base"

    def fit(self, series: SeriesData, train_end: int, horizon: int) -> None:
        return None

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        raise NotImplementedError


class NaiveForecast(ForecastModel):
    name = "Naive"

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        return [max(0.0, series.y[origin])] * horizon


class SeasonalNaiveForecast(ForecastModel):
    name = "SeasonalNaive"

    def __init__(self, seasonal_period: int) -> None:
        self.seasonal_period = seasonal_period

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        values = []
        for h in range(1, horizon + 1):
            seasonal_idx = origin + h - self.seasonal_period
            if seasonal_idx >= 0:
                values.append(max(0.0, series.y[seasonal_idx]))
            else:
                values.append(max(0.0, series.y[origin]))
        return values


class DirectRidgeForecast(ForecastModel):
    def __init__(
        self,
        name: str,
        lags: Sequence[int],
        seasonal_period: int,
        covariate_names: Sequence[str],
        use_covariates: bool,
        alpha: float,
    ) -> None:
        self.name = name
        self.lags = sorted(set(max(1, lag) for lag in lags))
        self.seasonal_period = seasonal_period
        self.covariate_names = list(covariate_names)
        self.use_covariates = use_covariates
        self.alpha = alpha
        self.models: List[StandardizedRidge] = []

    def fit(self, series: SeriesData, train_end: int, horizon: int) -> None:
        self.models = []
        min_origin = max(self.lags) - 1
        min_origin = max(min_origin, self.seasonal_period - horizon)
        for h in range(1, horizon + 1):
            x_rows: List[List[float]] = []
            y_values: List[float] = []
            for origin in range(min_origin, train_end - h):
                x_rows.append(self._features(series, origin, h))
                y_values.append(series.y[origin + h])
            model = StandardizedRidge(alpha=self.alpha)
            model.fit(x_rows, y_values)
            self.models.append(model)

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        values: List[float] = []
        for h in range(1, horizon + 1):
            if h - 1 >= len(self.models):
                values.append(max(0.0, series.y[origin]))
                continue
            pred = self.models[h - 1].predict(self._features(series, origin, h))
            values.append(max(0.0, pred))
        return values

    def _features(self, series: SeriesData, origin: int, horizon_step: int) -> List[float]:
        target_idx = origin + horizon_step
        values = series.y
        features: List[float] = []

        for lag in self.lags:
            idx = max(0, origin - lag + 1)
            features.append(values[idx])

        for window in (3, 12, 24):
            start = max(0, origin - window + 1)
            recent = values[start : origin + 1]
            features.append(mean(recent))
        delta_idx = max(0, origin - 12 + 1)
        features.append(values[origin] - values[delta_idx])

        seasonal_idx = target_idx - self.seasonal_period
        features.append(values[seasonal_idx] if seasonal_idx >= 0 else values[origin])

        ts = series.timestamps[target_idx]
        minute_of_day = ts.hour * 60 + ts.minute
        day_angle = 2 * math.pi * minute_of_day / (24 * 60)
        week_angle = 2 * math.pi * ts.weekday() / 7
        features.extend(
            [
                math.sin(day_angle),
                math.cos(day_angle),
                math.sin(week_angle),
                math.cos(week_angle),
                horizon_step,
            ]
        )

        if self.use_covariates:
            for name in self.covariate_names:
                values_for_name = series.covariates.get(name)
                if values_for_name is None or target_idx >= len(values_for_name):
                    features.append(0.0)
                else:
                    features.append(values_for_name[target_idx])

        return features


class SimpleStatForecast(ForecastModel):
    def __init__(self, name: str, kind: str, window: int, seasonal_period: int) -> None:
        self.name = name
        self.kind = kind
        self.window = window
        self.seasonal_period = seasonal_period

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        values = series.y
        if self.kind == "zero":
            return [0.0] * horizon
        if self.kind == "last":
            return [values[origin]] * horizon
        if self.kind in {"mean", "median"}:
            start = max(0, origin - self.window + 1)
            recent = values[start : origin + 1]
            if self.kind == "mean":
                value = mean(recent)
            else:
                ordered = sorted(recent)
                mid = len(ordered) // 2
                value = ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])
            return [value] * horizon
        if self.kind == "seasonal":
            preds = []
            for h in range(1, horizon + 1):
                idx = origin + h - self.seasonal_period
                preds.append(values[idx] if idx >= 0 else values[origin])
            return preds
        if self.kind == "seasonal_mean":
            preds = []
            for h in range(1, horizon + 1):
                samples = []
                idx = origin + h - self.seasonal_period
                while idx >= 0 and len(samples) < max(1, self.window):
                    samples.append(values[idx])
                    idx -= self.seasonal_period
                preds.append(mean(samples) if samples else values[origin])
            return preds
        raise ValueError(f"Unknown simple forecast kind: {self.kind}")


class DenseSignedRidgeForecast(ForecastModel):
    def __init__(self, name: str, lags: Sequence[int], seasonal_period: int, alpha: float) -> None:
        self.name = name
        self.lags = sorted(set(max(1, lag) for lag in lags))
        self.seasonal_period = seasonal_period
        self.alpha = alpha
        self.models: List[StandardizedRidge] = []

    def fit(self, series: SeriesData, train_end: int, horizon: int) -> None:
        self.models = []
        min_origin = max(max(self.lags) - 1, self.seasonal_period - horizon, 1)
        for h in range(1, horizon + 1):
            x_rows: List[List[float]] = []
            y_values: List[float] = []
            for origin in range(min_origin, train_end - h):
                x_rows.append(self._features(series, origin, h))
                y_values.append(series.y[origin + h])
            model = StandardizedRidge(alpha=self.alpha)
            model.fit(x_rows, y_values)
            self.models.append(model)

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        preds: List[float] = []
        for h in range(1, horizon + 1):
            if h - 1 >= len(self.models):
                preds.append(series.y[origin])
            else:
                preds.append(self.models[h - 1].predict(self._features(series, origin, h)))
        return preds

    def _features(self, series: SeriesData, origin: int, horizon_step: int) -> List[float]:
        values = series.y
        target_idx = origin + horizon_step
        features: List[float] = []
        for lag in self.lags:
            features.append(values[max(0, origin - lag + 1)])
        for window in (3, 6, 12, 24, 48, 96, 288):
            start = max(0, origin - window + 1)
            recent = values[start : origin + 1]
            features.append(mean(recent))
            ordered = sorted(recent)
            mid = len(ordered) // 2
            features.append(ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid]))
            features.append(values[origin] - recent[0])
        seasonal_idx = target_idx - self.seasonal_period
        features.append(values[seasonal_idx] if seasonal_idx >= 0 else values[origin])
        ts = series.timestamps[target_idx]
        minute_of_day = ts.hour * 60 + ts.minute
        day_angle = 2 * math.pi * minute_of_day / (24 * 60)
        week_angle = 2 * math.pi * ts.weekday() / 7
        features.extend([math.sin(day_angle), math.cos(day_angle), math.sin(week_angle), math.cos(week_angle), horizon_step])
        return features


def _router_candidate_factories(
    seasonal_period: int,
    preset: str,
    covariate_names: Sequence[str] = (),
    alpha: float = 2.0,
) -> List[Tuple[str, callable]]:
    """Shared candidate library used by ValidationRouterForecast,
    GlobalBestForecast, and SimpleEnsembleForecast, so all three
    routing-family models draw candidates from the exact same pool and are
    directly comparable.

    SignedEventAwareRidge is only added when covariate_names is non-empty
    (i.e. only for the synthetic 5G Core dataset today, since BOOM/ETT do not
    carry operational covariates). This is what makes EventAwareRidge an
    actual router candidate instead of only a standalone baseline.
    """
    dense_lags = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 36, 48, 72, 96, 144, seasonal_period]
    long_lags = [1, 2, 3, 6, 12, 24, seasonal_period, seasonal_period * 2, seasonal_period * 3]
    factories: List[Tuple[str, callable]] = [
        ("SignedLast", lambda: SimpleStatForecast("SignedLast", "last", 1, seasonal_period)),
        ("SignedZero", lambda: SimpleStatForecast("SignedZero", "zero", 1, seasonal_period)),
        ("SignedSeasonal", lambda: SimpleStatForecast("SignedSeasonal", "seasonal", 1, seasonal_period)),
        ("SignedSeasonalMean2", lambda: SimpleStatForecast("SignedSeasonalMean2", "seasonal_mean", 2, seasonal_period)),
    ]
    for window in (3, 6, 12, 24, 48, 96, 288):
        factories.append((f"SignedMean{window}", lambda w=window: SimpleStatForecast(f"SignedMean{w}", "mean", w, seasonal_period)))
        factories.append((f"SignedMedian{window}", lambda w=window: SimpleStatForecast(f"SignedMedian{w}", "median", w, seasonal_period)))
    if preset != "fast":
        for a in (0.1, 1.0, 10.0, 50.0):
            factories.append((f"DenseSignedRidge{a:g}", lambda av=a: DenseSignedRidgeForecast(f"DenseSignedRidge{av:g}", dense_lags, seasonal_period, av)))
        for a in (0.1, 1.0, 10.0, 50.0):
            factories.append((f"LongSignedRidge{a:g}", lambda av=a: DenseSignedRidgeForecast(f"LongSignedRidge{av:g}", long_lags, seasonal_period, av)))
    if covariate_names:
        factories.append(
            (
                "SignedEventAwareRidge",
                lambda: DirectRidgeForecast(
                    name="SignedEventAwareRidge",
                    lags=dense_lags,
                    seasonal_period=seasonal_period,
                    covariate_names=covariate_names,
                    use_covariates=True,
                    alpha=alpha,
                ),
            )
        )
    return factories


def _candidate_validation_mae(model: ForecastModel, series: SeriesData, start: int, end: int, horizon: int) -> float:
    errors: List[float] = []
    stride = max(1, horizon)
    for origin in range(start, end - horizon, stride):
        forecast = model.forecast(series, origin, horizon)
        for h in range(1, horizon + 1):
            errors.append(abs(forecast[h - 1] - series.y[origin + h]))
    return mean(errors) if errors else float("inf")


def _router_validation_split(train_end: int, horizon: int, validation_ratio: float) -> Tuple[int, int]:
    """Shared fit_end/validation_start computation used by every routing-family
    model, matching the formulas described in the paper (V, t_fit)."""
    val_size = max(horizon * 8, int(train_end * validation_ratio))
    fit_end = max(horizon * 4, train_end - val_size)
    fit_end = min(fit_end, train_end - horizon - 1)
    validation_start = max(fit_end - 1, 0)
    return fit_end, validation_start


class ValidationRouterForecast(ForecastModel):
    name = "V5G-Core-TS"

    def __init__(
        self,
        seasonal_period: int,
        alpha: float,
        validation_ratio: float = 0.25,
        preset: str = "full",
        covariate_names: Sequence[str] = (),
    ) -> None:
        self.seasonal_period = seasonal_period
        self.alpha = alpha
        self.validation_ratio = validation_ratio
        self.preset = preset
        self.covariate_names = list(covariate_names)
        self.selected_name = ""
        self.selected_model: Optional[ForecastModel] = None

    def fit(self, series: SeriesData, train_end: int, horizon: int) -> None:
        fit_end, validation_start = _router_validation_split(train_end, horizon, self.validation_ratio)
        factories = self._candidate_factories()
        best_name = ""
        best_mae = float("inf")
        for name, factory in factories:
            model = factory()
            model.fit(series, fit_end, horizon)
            mae = _candidate_validation_mae(model, series, validation_start, train_end, horizon)
            if mae < best_mae:
                best_mae = mae
                best_name = name
        if not best_name:
            best_name = factories[0][0]
        self.selected_name = best_name
        self.selected_model = dict((name, factory) for name, factory in factories)[best_name]()
        self.selected_model.fit(series, train_end, horizon)

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        if self.selected_model is None:
            return [series.y[origin]] * horizon
        return self.selected_model.forecast(series, origin, horizon)

    def _candidate_factories(self) -> List[Tuple[str, callable]]:
        return _router_candidate_factories(self.seasonal_period, self.preset, self.covariate_names, self.alpha)


class GlobalBestForecast(ForecastModel):
    """Selects ONE candidate for the ENTIRE dataset (not per series), chosen
    by aggregate validation MAE across all series (see
    select_global_best_candidate). Directly tests whether V5G-Core-TS's
    per-series routing beats using one fixed model for every series --
    requested by PRICAI reviewers 1 and 4.

    The dataset-wide choice must be computed once, before per-series
    fitting, via select_global_best_candidate(); set_global_choice() then
    injects that choice into every per-series instance.
    """

    name = "GlobalBest"

    def __init__(
        self,
        seasonal_period: int,
        alpha: float,
        preset: str = "full",
        covariate_names: Sequence[str] = (),
    ) -> None:
        self.seasonal_period = seasonal_period
        self.alpha = alpha
        self.preset = preset
        self.covariate_names = list(covariate_names)
        self.chosen_name: Optional[str] = None
        self.selected_model: Optional[ForecastModel] = None

    def set_global_choice(self, chosen_name: str) -> None:
        self.chosen_name = chosen_name

    def fit(self, series: SeriesData, train_end: int, horizon: int) -> None:
        if self.chosen_name is None:
            raise RuntimeError("GlobalBestForecast requires set_global_choice() before fit().")
        factories = dict(_router_candidate_factories(self.seasonal_period, self.preset, self.covariate_names, self.alpha))
        self.selected_model = factories[self.chosen_name]()
        self.selected_model.fit(series, train_end, horizon)

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        if self.selected_model is None:
            return [series.y[origin]] * horizon
        return self.selected_model.forecast(series, origin, horizon)


def select_global_best_candidate(
    series_list: Sequence[SeriesData],
    seasonal_period: int,
    alpha: float,
    preset: str,
    covariate_names: Sequence[str],
    validation_ratio: float,
    horizon: int,
    train_ratio: float,
) -> str:
    """Aggregate validation MAE per candidate across ALL series (weighted by
    number of validation predictions), then return the single best
    candidate name -- the "one model for everyone" baseline against
    per-series routing."""
    factories = _router_candidate_factories(seasonal_period, preset, covariate_names, alpha)
    total_error: Dict[str, float] = {name: 0.0 for name, _ in factories}
    total_count: Dict[str, int] = {name: 0 for name, _ in factories}

    for series in series_list:
        n = len(series.y)
        train_end = int(n * train_ratio)
        if train_end <= seasonal_period + horizon:
            continue
        fit_end, validation_start = _router_validation_split(train_end, horizon, validation_ratio)
        if fit_end <= 0:
            continue
        for name, factory in factories:
            model = factory()
            try:
                model.fit(series, fit_end, horizon)
            except Exception:
                continue
            stride = max(1, horizon)
            for origin in range(validation_start, train_end - horizon, stride):
                try:
                    forecast = model.forecast(series, origin, horizon)
                except Exception:
                    continue
                for h in range(1, horizon + 1):
                    total_error[name] += abs(forecast[h - 1] - series.y[origin + h])
                    total_count[name] += 1

    best_name = ""
    best_mae = float("inf")
    for name in total_count:
        if total_count[name] == 0:
            continue
        mae = total_error[name] / total_count[name]
        if mae < best_mae:
            best_mae = mae
            best_name = name
    if not best_name:
        best_name = factories[0][0]
    return best_name


class SimpleEnsembleForecast(ForecastModel):
    """Fits every candidate in the router's own candidate library per series,
    then BLENDS their forecasts instead of selecting a single winner.
    weighting="uniform" averages all candidates equally; weighting=
    "inverse_mae" weights each candidate by 1/ValMAE (candidates that
    validated better on this series count more). Tests whether routing's
    per-series argmin selection actually beats simply blending the same
    candidate pool -- requested by PRICAI reviewers 1 and 4.
    """

    def __init__(
        self,
        seasonal_period: int,
        alpha: float,
        validation_ratio: float = 0.25,
        preset: str = "full",
        covariate_names: Sequence[str] = (),
        weighting: str = "inverse_mae",
    ) -> None:
        self.seasonal_period = seasonal_period
        self.alpha = alpha
        self.validation_ratio = validation_ratio
        self.preset = preset
        self.covariate_names = list(covariate_names)
        self.weighting = weighting
        self.name = "SimpleEnsembleUniform" if weighting == "uniform" else "SimpleEnsembleWeighted"
        self.fitted_models: List[ForecastModel] = []
        self.weights: List[float] = []

    def fit(self, series: SeriesData, train_end: int, horizon: int) -> None:
        fit_end, validation_start = _router_validation_split(train_end, horizon, self.validation_ratio)
        factories = _router_candidate_factories(self.seasonal_period, self.preset, self.covariate_names, self.alpha)

        val_maes: List[float] = []
        for _, factory in factories:
            val_model = factory()
            val_model.fit(series, fit_end, horizon)
            val_maes.append(_candidate_validation_mae(val_model, series, validation_start, train_end, horizon))

        if self.weighting == "uniform":
            weights = [1.0 for _ in val_maes]
        else:
            weights = [1.0 / max(m, EPS) if math.isfinite(m) else 0.0 for m in val_maes]
        total_weight = sum(weights) or 1.0
        self.weights = [w / total_weight for w in weights]

        self.fitted_models = []
        for _, factory in factories:
            model = factory()
            model.fit(series, train_end, horizon)
            self.fitted_models.append(model)

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        if not self.fitted_models:
            return [series.y[origin]] * horizon
        all_preds = [model.forecast(series, origin, horizon) for model in self.fitted_models]
        combined: List[float] = []
        for h in range(horizon):
            combined.append(sum(w * preds[h] for w, preds in zip(self.weights, all_preds)))
        return combined


class Toto2Forecast(ForecastModel):
    name = "Toto-2.0-4m"
    _model_cache: Dict[Tuple[str, str], object] = {}

    def __init__(
        self,
        model_id: str,
        context_length: int,
        decode_block_size: Optional[int],
        device_name: str,
    ) -> None:
        self.model_id = model_id
        self.context_length = context_length
        self.decode_block_size = decode_block_size
        self.device_name = device_name
        if model_id.rsplit("/", 1)[-1]:
            self.name = model_id.rsplit("/", 1)[-1]

    def fit(self, series: SeriesData, train_end: int, horizon: int) -> None:
        self._ensure_model()

    def forecast(self, series: SeriesData, origin: int, horizon: int) -> List[float]:
        torch, model, device = self._ensure_model()
        start = max(0, origin - self.context_length + 1)
        context = series.y[start : origin + 1]
        if not context:
            context = [0.0]
        target = torch.tensor(context, dtype=torch.float32, device=device).reshape(1, 1, -1)
        target_mask = torch.ones_like(target, dtype=torch.bool)
        series_ids = torch.zeros(1, 1, dtype=torch.long, device=device)
        with torch.inference_mode():
            quantiles = model.forecast(
                {"target": target, "target_mask": target_mask, "series_ids": series_ids},
                horizon=horizon,
                decode_block_size=self.decode_block_size,
                has_missing_values=False,
            )
        median_idx = 4 if getattr(quantiles, "shape", [0])[0] > 4 else 0
        predictions = quantiles[median_idx, 0, 0, :horizon].detach().cpu().tolist()
        # NOTE: no longer clipped to nonnegative. BOOM/synthetic targets are
        # signed normalized values; clipping only Toto's output while every
        # router candidate preserves sign was an unfair comparison flagged
        # by all four PRICAI reviewers.
        return [float(value) for value in predictions]

    def _ensure_model(self) -> Tuple[object, object, object]:
        try:
            import torch
            from toto2 import Toto2Model
        except Exception as exc:
            raise RuntimeError(
                "Toto 2.0 dependencies are missing. Install `toto-models` "
                "with Python 3.12+ and PyTorch 2.5+."
            ) from exc

        if self.device_name:
            device = torch.device(self.device_name)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cache_key = (self.model_id, str(device))
        model = self._model_cache.get(cache_key)
        if model is None:
            model = Toto2Model.from_pretrained(self.model_id)
            model = model.to(device).eval()
            self._model_cache[cache_key] = model
        return torch, model, device


def mase_denominator(y_train: Sequence[float], seasonal_period: int) -> float:
    if len(y_train) > seasonal_period:
        diffs = [abs(y_train[i] - y_train[i - seasonal_period]) for i in range(seasonal_period, len(y_train))]
    else:
        diffs = [abs(y_train[i] - y_train[i - 1]) for i in range(1, len(y_train))]
    return max(mean(diffs), EPS)


def compute_metrics(
    model_name: str,
    series_id: str,
    actuals: Sequence[float],
    predictions: Sequence[float],
    y_train: Sequence[float],
    seasonal_period: int,
    extra: str = "",
) -> MetricRow:
    errors = [pred - actual for pred, actual in zip(predictions, actuals)]
    abs_errors = [abs(error) for error in errors]
    squared_errors = [error * error for error in errors]
    smape_terms = [
        200.0 * abs(pred - actual) / max(abs(pred) + abs(actual), EPS)
        for pred, actual in zip(predictions, actuals)
    ]
    denom = mase_denominator(y_train, seasonal_period)
    return MetricRow(
        model=model_name,
        series_id=series_id,
        n_predictions=len(actuals),
        mae=mean(abs_errors),
        rmse=math.sqrt(mean(squared_errors)),
        smape=mean(smape_terms),
        mase=mean(abs_errors) / denom,
        extra=extra,
    )


def aggregate_metrics(rows: Sequence[MetricRow]) -> List[MetricRow]:
    by_model: Dict[str, List[MetricRow]] = {}
    for row in rows:
        by_model.setdefault(row.model, []).append(row)
    aggregated: List[MetricRow] = []
    for model, model_rows in by_model.items():
        total_n = sum(row.n_predictions for row in model_rows)
        if total_n <= 0:
            continue
        aggregated.append(
            MetricRow(
                model=model,
                series_id="__aggregate__",
                n_predictions=total_n,
                mae=sum(row.mae * row.n_predictions for row in model_rows) / total_n,
                rmse=sum(row.rmse * row.n_predictions for row in model_rows) / total_n,
                smape=sum(row.smape * row.n_predictions for row in model_rows) / total_n,
                mase=sum(row.mase * row.n_predictions for row in model_rows) / total_n,
            )
        )
    aggregated.sort(key=lambda row: row.mae)
    return aggregated


def candidate_selection_frequency(rows: Sequence[MetricRow], model_name: str) -> List[Tuple[str, int, float]]:
    """Tabulate how often each candidate was selected/used by a router-family
    model (identified via MetricRow.extra), across all per-series rows for
    that model. Returns (candidate_name, count, percentage) sorted by count
    descending."""
    counts = Counter(row.extra for row in rows if row.model == model_name and row.extra)
    total = sum(counts.values())
    if total == 0:
        return []
    return [(name, count, 100.0 * count / total) for name, count in counts.most_common()]


def write_candidate_frequency_csv(rows: Sequence[MetricRow], model_names: Sequence[str], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "candidate", "count", "percentage"])
        for model_name in model_names:
            for candidate, count, pct in candidate_selection_frequency(rows, model_name):
                writer.writerow([model_name, candidate, count, f"{pct:.2f}"])


def benchmark_series(
    series: SeriesData,
    model_factories: Sequence[Tuple[str, callable]],
    train_ratio: float,
    horizon: int,
    stride: int,
    seasonal_period: int,
) -> List[MetricRow]:
    n = len(series.y)
    train_end = int(n * train_ratio)
    min_required = max(seasonal_period + horizon + 2, horizon * 4)
    if n < min_required:
        raise ValueError(
            f"Series {series.series_id!r} has {n} points, needs at least {min_required} "
            "for the selected seasonal period/horizon."
        )
    if train_end <= seasonal_period + horizon:
        raise ValueError(
            f"Series {series.series_id!r} train split is too short. "
            "Increase --train-ratio or reduce --seasonal-period/--horizon."
        )

    rows: List[MetricRow] = []
    for _, factory in model_factories:
        model: ForecastModel = factory()
        model.fit(series, train_end, horizon)
        actuals: List[float] = []
        predictions: List[float] = []
        for origin in range(train_end - 1, n - horizon, stride):
            forecast = model.forecast(series, origin, horizon)
            for h in range(1, horizon + 1):
                actuals.append(series.y[origin + h])
                predictions.append(forecast[h - 1])
        # Router-family models expose which candidate they selected/used per
        # series, for the candidate-selection-frequency table.
        extra = getattr(model, "selected_name", "") or getattr(model, "chosen_name", "") or ""
        rows.append(
            compute_metrics(
                model_name=model.name,
                series_id=series.series_id,
                actuals=actuals,
                predictions=predictions,
                y_train=series.y[:train_end],
                seasonal_period=seasonal_period,
                extra=extra,
            )
        )
    return rows


def write_results_csv(rows: Sequence[MetricRow], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "series_id", "n_predictions", "mae", "rmse", "smape", "mase", "selected_candidate"])
        for row in rows:
            writer.writerow(
                [
                    row.model,
                    row.series_id,
                    row.n_predictions,
                    f"{row.mae:.8f}",
                    f"{row.rmse:.8f}",
                    f"{row.smape:.8f}",
                    f"{row.mase:.8f}",
                    row.extra,
                ]
            )


def markdown_table(rows: Sequence[MetricRow], include_series: bool = False) -> str:
    if include_series:
        header = "| Model | Series | N | MAE | RMSE | sMAPE | MASE |\n|---|---|---:|---:|---:|---:|---:|"
        lines = [header]
        for row in rows:
            lines.append(
                f"| {row.model} | {row.series_id} | {row.n_predictions} | "
                f"{row.mae:.4f} | {row.rmse:.4f} | {row.smape:.2f} | {row.mase:.4f} |"
            )
        return "\n".join(lines)

    header = "| Rank | Model | N | MAE | RMSE | sMAPE | MASE | MAE improvement vs SeasonalNaive |\n|---:|---|---:|---:|---:|---:|---:|---:|"
    baseline = next((row for row in rows if row.model == "SeasonalNaive"), None)
    lines = [header]
    for rank, row in enumerate(rows, start=1):
        if baseline is None or baseline.mae <= 0:
            improvement = "n/a"
        else:
            value = 100.0 * (baseline.mae - row.mae) / baseline.mae
            improvement = f"{value:.2f}%"
        lines.append(
            f"| {rank} | {row.model} | {row.n_predictions} | {row.mae:.4f} | "
            f"{row.rmse:.4f} | {row.smape:.2f} | {row.mase:.4f} | {improvement} |"
        )
    return "\n".join(lines)


def write_summary_markdown(
    aggregate_rows: Sequence[MetricRow],
    per_series_rows: Sequence[MetricRow],
    path: str,
    args: argparse.Namespace,
    covariate_names: Sequence[str],
    candidate_freq_lines: str = "",
) -> None:
    best = aggregate_rows[0] if aggregate_rows else None
    seasonal = next((row for row in aggregate_rows if row.model == "SeasonalNaive"), None)
    improvement_line = ""
    if best is not None and seasonal is not None and seasonal.mae > 0:
        improvement = 100.0 * (seasonal.mae - best.mae) / seasonal.mae
        improvement_line = (
            f"\nBest model: **{best.model}**, MAE improvement vs SeasonalNaive: "
            f"**{improvement:.2f}%**.\n"
        )

    content = f"""# 5G Core Forecasting Benchmark Summary

Generated by `benchmark_5gc_forecasting.py`.

## Configuration

- Horizon: `{args.horizon}` step(s)
- Stride: `{args.stride}` step(s)
- Train ratio: `{args.train_ratio}`
- Seasonal period: `{args.seasonal_period}` step(s)
- Covariates used by EventAwareRidge / SignedEventAwareRidge: `{", ".join(covariate_names) if covariate_names else "none"}`
- Dataset: `{"synthetic 5G Core KPI data" if not args.input_csv else args.input_csv}`
- Max series: `{args.max_series if args.max_series else "all"}`
- V5G-Core-TS calibrated router enabled: `{args.include_calibrated}`
- V5G-Core-TS calibrated preset: `{args.calibrated_preset}`
- GlobalBest baseline enabled: `{args.include_global_best}`
- SimpleEnsemble baseline enabled: `{args.include_simple_ensemble}` (weighting: `{args.ensemble_weighting}`)
- Toto 2.0 enabled: `{args.include_toto}`
- Toto 2.0 model: `{args.toto_model_id if args.include_toto else "n/a"}`
- Toto 2.0 context length: `{args.toto_context_length if args.include_toto else "n/a"}`
{improvement_line}
## Aggregate Results

{markdown_table(aggregate_rows)}

## Candidate Selection Frequency

{candidate_freq_lines if candidate_freq_lines else "(no router-family model enabled)"}

## Per-Series Results

{markdown_table(per_series_rows, include_series=True)}

## Interpretation

`EventAwareRidge` (standalone baseline) and `SignedEventAwareRidge` (router
candidate) use the same lag, rolling, seasonal, and calendar features as
`LagRidge`, then add operational covariates that are realistic in 5G
Core/NWDAF workflows: traffic-load forecast, planned deployment windows,
autoscaling windows, failover windows, and maintenance windows. A consistent
gain over `LagRidge` indicates that event/context features carry useful
signal beyond historical KPI values alone. On datasets without covariates
(BOOM, ETT), `EventAwareRidge` degenerates to `LagRidge` and
`SignedEventAwareRidge` is not added to the router's candidate pool.

`GlobalBest` picks one fixed candidate for the whole dataset (by aggregate
validation MAE); `SimpleEnsembleUniform`/`SimpleEnsembleWeighted` blend all
candidates per series instead of selecting one. Comparing these against
`V5G-Core-TS` (per-series routing) shows whether routing's
per-series selection is actually earning its complexity.

For real 5G Core data, only pass covariates that are known or forecastable at
prediction time. Scheduled maintenance and deployments are usually known; future
failovers are not, unless the benchmark is run after an alarm/event has already
started.
"""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(content)


def print_aggregate(rows: Sequence[MetricRow]) -> None:
    print("Aggregate benchmark results")
    print("-" * 96)
    print(f"{'rank':>4}  {'model':<22} {'n':>8} {'mae':>12} {'rmse':>12} {'smape':>10} {'mase':>10}")
    for rank, row in enumerate(rows, start=1):
        print(
            f"{rank:>4}  {row.model:<22} {row.n_predictions:>8} "
            f"{row.mae:>12.4f} {row.rmse:>12.4f} {row.smape:>10.2f} {row.mase:>10.4f}"
        )


def print_candidate_frequency(rows: Sequence[MetricRow], model_names: Sequence[str]) -> None:
    for model_name in model_names:
        freq = candidate_selection_frequency(rows, model_name)
        if not freq:
            continue
        print()
        print(f"Candidate selection frequency for {model_name}")
        print("-" * 60)
        for name, count, pct in freq:
            print(f"  {name:<24} {count:>8}  ({pct:5.2f}%)")


def select_series_subset(series_list: Sequence[SeriesData], max_series: int) -> List[SeriesData]:
    ordered = sorted(series_list, key=lambda series: series.series_id)
    if max_series <= 0 or len(ordered) <= max_series:
        return list(ordered)
    if max_series == 1:
        return [ordered[0]]
    step = (len(ordered) - 1) / float(max_series - 1)
    indices = []
    used = set()
    for i in range(max_series):
        idx = int(round(i * step))
        while idx in used and idx + 1 < len(ordered):
            idx += 1
        if idx not in used:
            used.add(idx)
            indices.append(idx)
    return [ordered[idx] for idx in indices[:max_series]]


def build_model_factories(
    series_list: Sequence[SeriesData],
    seasonal_period: int,
    covariate_names: Sequence[str],
    alpha: float,
    train_ratio: float,
    horizon: int,
    include_calibrated: bool,
    include_global_best: bool,
    include_simple_ensemble: bool,
    ensemble_weighting: str,
    include_toto: bool,
    calibrated_preset: str,
    toto_model_id: str,
    toto_context_length: int,
    toto_decode_block_size: Optional[int],
    toto_device: str,
) -> List[Tuple[str, callable]]:
    lags = [1, 2, 3, 6, 12, 24, max(1, seasonal_period)]
    factories: List[Tuple[str, callable]] = [
        ("Naive", lambda: NaiveForecast()),
        ("SeasonalNaive", lambda: SeasonalNaiveForecast(seasonal_period=seasonal_period)),
        (
            "LagRidge",
            lambda: DirectRidgeForecast(
                name="LagRidge",
                lags=lags,
                seasonal_period=seasonal_period,
                covariate_names=[],
                use_covariates=False,
                alpha=alpha,
            ),
        ),
        (
            "EventAwareRidge",
            lambda: DirectRidgeForecast(
                name="EventAwareRidge",
                lags=lags,
                seasonal_period=seasonal_period,
                covariate_names=covariate_names,
                use_covariates=True,
                alpha=alpha,
            ),
        ),
    ]
    if include_calibrated:
        factories.append(
            (
                "V5G-Core-TS",
                lambda: ValidationRouterForecast(
                    seasonal_period=seasonal_period,
                    alpha=alpha,
                    preset=calibrated_preset,
                    covariate_names=covariate_names,
                ),
            )
        )
    if include_global_best:
        chosen_name = select_global_best_candidate(
            series_list=series_list,
            seasonal_period=seasonal_period,
            alpha=alpha,
            preset=calibrated_preset,
            covariate_names=covariate_names,
            validation_ratio=0.25,
            horizon=horizon,
            train_ratio=train_ratio,
        )
        print(f"GlobalBest: selected candidate '{chosen_name}' for the whole dataset "
              f"(by aggregate validation MAE across all series).")

        def _make_global_best(name=chosen_name):
            model = GlobalBestForecast(
                seasonal_period=seasonal_period,
                alpha=alpha,
                preset=calibrated_preset,
                covariate_names=covariate_names,
            )
            model.set_global_choice(name)
            return model

        factories.append(("GlobalBest", _make_global_best))
    if include_simple_ensemble:
        factories.append(
            (
                "SimpleEnsemble",
                lambda: SimpleEnsembleForecast(
                    seasonal_period=seasonal_period,
                    alpha=alpha,
                    preset=calibrated_preset,
                    covariate_names=covariate_names,
                    weighting=ensemble_weighting,
                ),
            )
        )
    if include_toto:
        factories.append(
            (
                "Toto-2.0",
                lambda: Toto2Forecast(
                    model_id=toto_model_id,
                    context_length=toto_context_length,
                    decode_block_size=toto_decode_block_size,
                    device_name=toto_device,
                ),
            )
        )
    return factories


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a dependency-free benchmark for 5G Core time-series forecasting."
    )
    parser.add_argument("--input-csv", default="", help="Optional CSV with timestamp, series_id, target, covariates.")
    parser.add_argument("--timestamp-col", default="timestamp", help="Timestamp column for --input-csv.")
    parser.add_argument("--series-col", default="series_id", help="Series id column for --input-csv.")
    parser.add_argument("--target-col", default="target", help="Target value column for --input-csv.")
    parser.add_argument(
        "--covariates",
        default="",
        help="Comma-separated covariates. Defaults to all non timestamp/series/target columns.",
    )
    parser.add_argument("--output-dir", default="results", help="Directory for benchmark outputs.")
    parser.add_argument("--points", type=positive_int, default=288 * 21, help="Synthetic points per series.")
    parser.add_argument("--freq-minutes", type=positive_int, default=5, help="Synthetic sampling interval.")
    parser.add_argument("--seed", type=int, default=42, help="Synthetic random seed.")
    parser.add_argument("--horizon", type=positive_int, default=12, help="Forecast horizon in time steps.")
    parser.add_argument("--stride", type=positive_int, default=12, help="Rolling-origin stride in time steps.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Time-based train split ratio.")
    parser.add_argument("--seasonal-period", type=positive_int, default=288, help="Seasonal period in time steps.")
    parser.add_argument("--ridge-alpha", type=float, default=2.0, help="Ridge regularization strength.")
    parser.add_argument("--max-series", type=int, default=0, help="Deterministically subsample at most this many series. Use 0 for all series.")
    parser.add_argument("--include-calibrated", action="store_true", help="Include V5G-Core-TS validation-calibrated router benchmark.")
    parser.add_argument("--calibrated-preset", choices=["full", "fast"], default="full", help="Candidate set for V5G-Core-TS calibrated router.")
    parser.add_argument("--include-global-best", action="store_true", help="Include GlobalBest baseline: one fixed candidate for the whole dataset, chosen by aggregate validation MAE.")
    parser.add_argument("--include-simple-ensemble", action="store_true", help="Include SimpleEnsemble baseline: blends all router candidates per series instead of selecting one.")
    parser.add_argument("--ensemble-weighting", choices=["uniform", "inverse_mae"], default="inverse_mae", help="How SimpleEnsemble combines candidate forecasts.")
    parser.add_argument("--include-toto", action="store_true", help="Include Toto 2.0 zero-shot benchmark.")
    parser.add_argument("--toto-model-id", default="Datadog/Toto-2.0-4m", help="Toto 2.0 model id or local path.")
    parser.add_argument("--toto-context-length", type=positive_int, default=512, help="Toto context length in steps.")
    parser.add_argument(
        "--toto-decode-block-size",
        type=int,
        default=0,
        help="Toto decode block size. Use 0 for one-shot decode.",
    )
    parser.add_argument("--toto-device", default="", help="Torch device for Toto, for example cuda or cpu. Auto if empty.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.1 < args.train_ratio < 0.95):
        raise ValueError("--train-ratio must be between 0.1 and 0.95")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.input_csv:
        series_list, covariate_names = load_series_from_csv(
            path=args.input_csv,
            timestamp_col=args.timestamp_col,
            series_col=args.series_col,
            target_col=args.target_col,
            covariates_arg=args.covariates,
        )
    else:
        series_list = generate_synthetic_5gc(points=args.points, freq_minutes=args.freq_minutes, seed=args.seed)
        covariate_names = [
            "traffic_load",
            "deploy_window",
            "scale_window",
            "failover_window",
            "maintenance_window",
        ]
        write_series_csv(series_list, os.path.join(args.output_dir, "synthetic_5gc_timeseries.csv"))

    if not series_list:
        raise ValueError("No time series available for benchmarking.")
    series_list = select_series_subset(series_list, args.max_series)

    toto_decode_block_size = args.toto_decode_block_size if args.toto_decode_block_size > 0 else None
    model_factories = build_model_factories(
        series_list=series_list,
        seasonal_period=args.seasonal_period,
        covariate_names=covariate_names,
        alpha=args.ridge_alpha,
        train_ratio=args.train_ratio,
        horizon=args.horizon,
        include_calibrated=args.include_calibrated,
        include_global_best=args.include_global_best,
        include_simple_ensemble=args.include_simple_ensemble,
        ensemble_weighting=args.ensemble_weighting,
        include_toto=args.include_toto,
        calibrated_preset=args.calibrated_preset,
        toto_model_id=args.toto_model_id,
        toto_context_length=args.toto_context_length,
        toto_decode_block_size=toto_decode_block_size,
        toto_device=args.toto_device,
    )

    all_rows: List[MetricRow] = []
    for series in series_list:
        all_rows.extend(
            benchmark_series(
                series=series,
                model_factories=model_factories,
                train_ratio=args.train_ratio,
                horizon=args.horizon,
                stride=args.stride,
                seasonal_period=args.seasonal_period,
            )
        )

    aggregate_rows = aggregate_metrics(all_rows)
    result_rows = aggregate_rows + sorted(all_rows, key=lambda row: (row.series_id, row.mae))
    write_results_csv(result_rows, os.path.join(args.output_dir, "benchmark_5gc_forecasting.csv"))

    router_family_models = [name for name in ("V5G-Core-TS",) if args.include_calibrated]
    write_candidate_frequency_csv(
        all_rows, router_family_models, os.path.join(args.output_dir, "candidate_selection_frequency.csv")
    )
    candidate_freq_lines = ""
    for model_name in router_family_models:
        freq = candidate_selection_frequency(all_rows, model_name)
        if not freq:
            continue
        candidate_freq_lines += f"\n**{model_name}**\n\n| Candidate | Count | % |\n|---|---:|---:|\n"
        candidate_freq_lines += "\n".join(f"| {name} | {count} | {pct:.2f}% |" for name, count, pct in freq)
        candidate_freq_lines += "\n"

    write_summary_markdown(
        aggregate_rows=aggregate_rows,
        per_series_rows=sorted(all_rows, key=lambda row: (row.series_id, row.mae)),
        path=os.path.join(args.output_dir, "benchmark_summary.md"),
        args=args,
        covariate_names=covariate_names,
        candidate_freq_lines=candidate_freq_lines,
    )
    print_aggregate(aggregate_rows)
    print_candidate_frequency(all_rows, router_family_models)
    print()
    print(f"Wrote: {os.path.join(args.output_dir, 'benchmark_5gc_forecasting.csv')}")
    if not args.input_csv:
        print(f"Wrote: {os.path.join(args.output_dir, 'synthetic_5gc_timeseries.csv')}")
    print(f"Wrote: {os.path.join(args.output_dir, 'benchmark_summary.md')}")
    print(f"Wrote: {os.path.join(args.output_dir, 'candidate_selection_frequency.csv')}")


if __name__ == "__main__":
    main()