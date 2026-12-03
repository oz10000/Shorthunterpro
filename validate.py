"""validate.py — Validación de contratos, datos y cache incremental."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

from config import (
    SCHEMA_VERSION, FEATURES_VERSION, SYMBOLS, warmup_required,
    DB_DIR, CACHE_DIR, logger,
)
from data import db_path, load_parquet
from features import build_features
from score import compose
from config import SCORE_CONFIG_V1

REQUIRED_FEATURES_COLS = [
    "ts", "symbol", "close",
    "ta_ret_1", "ta_ret_3", "ta_ret_5", "ta_ret_15",
    "ta_roc_5", "ta_roc_10", "ta_rsi_14", "ta_rsi_21",
    "ta_macd_hist_12_26_9", "ta_macd_hist_8_21_5",
    "ta_atr_14", "ta_atr_pct_14", "ta_adx_14",
    "ta_ema_dist_20", "ta_ema_dist_50",
    "st_dist_high_20", "st_dist_low_5", "st_dist_low_20",
    "st_upper_wick_20", "st_lower_highs_5", "st_hh_count_20",
    "of_delta_180", "of_cvd_60", "of_cvd_180", "of_cvd_slope_60",
    "of_imb_5l", "of_imb_20l", "of_spread_bps",
    "of_depth_bid_5l", "of_depth_ask_5l", "of_stale",
    "trig_rsi14", "trig_macd", "trig_delta", "trig_cvd",
    "trig_support", "trig_spread", "trig_global", "trig_blocking",
    "x_beta_30", "x_beta_60", "x_resid_30", "x_resid_60",
    "x_resid_30_z", "x_resid_60_z",
    "x_rho_bar_30", "x_rho_bar_60", "x_weakness_idx",
]

REQUIRED_CANDLES_COLS = ["ts", "open", "high", "low", "close", "volume"]

REQUIRED_SCORE_COLS = [
    "symbol", "ts", "score_raw", "liq_mult", "score_final",
    "is_eligible", "rank", "explanation", "explanation_blocking",
    "technical_contrib", "structure_contrib", "orderflow_contrib",
    "relative_contrib", "trigger_contrib",
]


def _check_columns(df: pd.DataFrame, required: list[str], label: str) -> list[str]:
    return [f"{label}: falta '{c}'" for c in required if c not in df.columns]


def _nan_ratio(df: pd.DataFrame, cols: list[str]) -> dict:
    return {c: float(df[c].isna().mean()) for c in cols if c in df.columns}


def validate_candles(symbols: list[str]) -> dict:
    report = {"symbols": {}, "warnings": [], "errors": []}
    for sym in symbols:
        path = db_path(sym)
        if not path.exists():
            report["symbols"][sym] = {"status": "missing", "rows": 0}
            report["warnings"].append(f"{sym}: sin parquet en {path}")
            continue
        df = load_parquet(path)
        if df.empty:
            report["symbols"][sym] = {"status": "empty", "rows": 0}
            report["errors"].append(f"{sym}: parquet vacío")
            continue
        errs = _check_columns(df, REQUIRED_CANDLES_COLS, sym)
        if errs:
            report["symbols"][sym] = {"status": "bad-schema", "errors": errs}
            report["errors"].extend(errs)
            continue
        if df["ts"].duplicated().any():
            report["errors"].append(f"{sym}: ts duplicados")
        if not df["ts"].is_monotonic_increasing:
            report["warnings"].append(f"{sym}: ts no monótonos")
        if len(df) < warmup_required():
            report["warnings"].append(
                f"{sym}: {len(df)} velas < warmup {warmup_required()}")
        report["symbols"][sym] = {
            "status": "ok", "rows": len(df),
            "start_ts": int(df["ts"].iloc[0]),
            "end_ts": int(df["ts"].iloc[-1]),
            "n_duplicates": int(df["ts"].duplicated().sum()),
        }
    return report


def _build_cds(symbols: list[str]) -> dict:
    cds = {}
    for s in symbols:
        df = load_parquet(db_path(s))
        if not df.empty:
            df = df.copy(); df["symbol"] = s
            cds[s] = df
    return cds


def validate_features(symbols: list[str]) -> dict:
    report = {"status": "ok", "errors": [], "warnings": [], "nan_ratio": {}}
    cds = _build_cds(symbols)
    if not cds:
        return {"status": "empty", "errors": ["sin velas"], "warnings": []}
    try:
        feats = build_features(cds)
    except Exception as e:
        return {"status": "error", "errors": [f"build_features: {e}"], "warnings": []}
    if feats.empty:
        return {"status": "empty", "errors": ["features vacío"], "warnings": []}
    report["errors"].extend(_check_columns(feats, REQUIRED_FEATURES_COLS, "features"))
    critical = ["ta_rsi_14", "ta_atr_14", "trig_global", "x_resid_30_z"]
    report["nan_ratio"] = _nan_ratio(feats, critical)
    for c, r in report["nan_ratio"].items():
        if r > 0.5:
            report["warnings"].append(f"{c}: {r:.1%} NaN")
    # Detección de duplicados (regresión del bug 2.1)
    dup = feats.duplicated(subset=["ts", "symbol"]).sum()
    if dup:
        report["errors"].append(f"features: {dup} filas duplicadas (ts, symbol)")
    report["rows"] = len(feats)
    report["symbols"] = sorted(feats["symbol"].unique().tolist())
    return report


def validate_score(symbols: list[str]) -> dict:
    report = {"status": "ok", "errors": [], "warnings": []}
    cds = _build_cds(symbols)
    if not cds:
        return {"status": "empty", "errors": ["sin velas"], "warnings": []}
    try:
        feats = build_features(cds)
        scored = compose(feats, SCORE_CONFIG_V1)
    except Exception as e:
        return {"status": "error", "errors": [f"compose: {e}"], "warnings": []}
    report["errors"].extend(_check_columns(scored, REQUIRED_SCORE_COLS, "score"))
    if scored["score_final"].isna().all():
        report["errors"].append("score_final completamente NaN")
    s = scored["score_final"].dropna()
    if len(s):
        report["score_stats"] = {
            "min": float(s.min()), "max": float(s.max()),
            "mean": float(s.mean()), "std": float(s.std()),
        }
    report["n_eligible"] = int(scored["is_eligible"].fillna(False).sum())
    report["n_rows"] = len(scored)
    if report["n_eligible"] == 0:
        report["warnings"].append("ningún símbolo elegible")
    return report


def run_all() -> dict:
    full = {
        "schema_version": SCHEMA_VERSION,
        "features_version": FEATURES_VERSION,
        "candles": validate_candles(SYMBOLS),
        "features": validate_features(SYMBOLS),
        "score": validate_score(SYMBOLS),
    }
    errs = (full["candles"]["errors"]
            + full["features"].get("errors", [])
            + full["score"].get("errors", []))
    full["status"] = "fail" if errs else "ok"
    full["errors"] = errs
    out = CACHE_DIR / "validate_report.json"
    out.write_text(json.dumps(full, indent=2, default=str))
    logger.info(f"[validate] status={full['status']} errors={len(errs)} -> {out}")
    return full


if __name__ == "__main__":
    rep = run_all()
    print(json.dumps(rep, indent=2, default=str))
    raise SystemExit(0 if rep["status"] == "ok" else 1)
