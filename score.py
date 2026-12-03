"""score.py — Composición multi-factor, elegibilidad, ranking, explicación.

Firma estable: compose(features, cfg) -> DataFrame enriquecido.
`features` debe tener 1 fila por (ts, symbol).
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from config import (
    ScoringError, MAX_SPREAD_BPS, MIN_DEPTH_USD, traced,
)


@traced("score", "compose")
def compose(features_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if features_df.empty:
        return features_df.copy()
    out = features_df.copy()

    # --- Contribuciones ---
    contrib_cols = []
    for factor, spec in cfg["factors"].items():
        w = spec["weight"]
        contrib = np.zeros(len(out))
        for comp, cw in spec["components"].items():
            if comp not in out.columns:
                raise ScoringError(f"componente '{comp}' no existe en features")
            contrib = contrib + cw * out[comp].fillna(0).values
        out[f"{factor}_contrib"] = w * contrib
        contrib_cols.append(f"{factor}_contrib")
    out["score_raw"] = out[contrib_cols].sum(axis=1)

    # --- Liquidity multiplier ---
    # Si el orderbook no está disponible (backtest puro), no penalizar (1.0).
    # Si lo está, penalizar por spread y/o depth.
    spread = out.get("of_spread_bps", pd.Series(np.nan, index=out.index))
    depth  = out.get("of_depth_bid_5l", pd.Series(np.nan, index=out.index))
    has_any = spread.notna() | depth.notna()

    ok_spread = (spread.fillna(0)    <= MAX_SPREAD_BPS)
    ok_depth  = (depth.fillna(1e18)  >= MIN_DEPTH_USD)

    liq = np.where(~has_any, 1.0,                                     # sin datos → neutro
          np.where(ok_spread & ok_depth, 1.0,
          np.where(ok_spread | ok_depth, 0.85, 0.70)))
    out["liq_mult"]   = liq
    out["score_final"] = out["score_raw"] * out["liq_mult"]

    # --- Elegibilidad ---
    el = cfg["eligibility"]
    trig    = out.get("trig_global",  pd.Series(0.0,  index=out.index))
    rsi     = out.get("ta_rsi_14",    pd.Series(50.0, index=out.index))
    resid_z = out.get("x_resid_30_z", pd.Series(0.0,  index=out.index))
    out["is_eligible"] = (
        (out["liq_mult"] >= el["min_liq_mult"]) &
        (rsi > el["min_rsi"]) &
        (trig >= el["min_trigger"]) &
        (resid_z > el["min_resid_z"])
    )

    out["rank"] = _rank_series(out)
    out["explanation"] = out[contrib_cols].apply(
        lambda r: json.dumps({
            k.replace("_contrib", ""): round(float(v), 4)
            for k, v in r.sort_values(ascending=False).items()
        }), axis=1)
    out["explanation_blocking"] = _blocking(out, el)
    return out


def _rank_series(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    elig = df["is_eligible"].fillna(False)
    if elig.any():
        out.loc[elig] = (df.loc[elig, "score_final"]
                         .rank(ascending=False, method="first").astype(int))
    return out


def _blocking(df: pd.DataFrame, el: dict) -> pd.Series:
    rsi     = df.get("ta_rsi_14",     pd.Series(np.nan, index=df.index))
    trig    = df.get("trig_global",   pd.Series(np.nan, index=df.index))
    resid_z = df.get("x_resid_30_z",  pd.Series(np.nan, index=df.index))
    conds = pd.DataFrame({
        "min_liq_mult": df["liq_mult"] < el["min_liq_mult"],
        "min_rsi":      rsi <= el["min_rsi"],
        "min_trigger":  trig < el["min_trigger"],
        "min_resid_z":  resid_z <= el["min_resid_z"],
    }, index=df.index)
    return conds.apply(lambda r: next((k for k, v in r.items() if v), "none"), axis=1)
