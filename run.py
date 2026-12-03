"""run.py — CLI orquestador. Subcomandos: download, features, backtest,
optimize, scan, lab, validate, report. Añade --sim para modo sintético."""
from __future__ import annotations
import argparse, json
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

from config import (
    SYMBOLS, RESULTS_DIR, CACHE_DIR,
    load_active_score, save_active_score, SCORE_CONFIG_V1, logger,
)
from data import (sync_history, load_parquet, db_path, sim_db_path, live_feed)
from features import build_features, build_features_live
from score import compose
from research import backtest, backtest_metrics, optimize, report


def _load_all_candles(symbols, sim: bool = False):
    out = {}
    for s in symbols:
        p = sim_db_path(s) if sim else db_path(s)
        df = load_parquet(p)
        if not df.empty:
            df = df.copy(); df["symbol"] = s
            out[s] = df
    return out


def cmd_download(args):
    end   = args.end   or datetime.utcnow().strftime("%Y-%m-%d")
    start = args.start or (datetime.utcnow() - timedelta(days=args.days)).strftime("%Y-%m-%d")
    rep = sync_history(args.symbols.split(","), start, end, sim=args.sim)
    print(json.dumps(rep, indent=2))


def cmd_features(args):
    symbols = args.symbols.split(",")
    cds = _load_all_candles(symbols, sim=args.sim)
    if not cds:
        print("sin datos"); return
    feats = build_features(cds)
    path = CACHE_DIR / f"features_v{args.version}{'_sim' if args.sim else ''}.parquet"
    feats.to_parquet(path, index=False)
    print(f"features {len(feats)} filas → {path}")


def cmd_backtest(args):
    symbols = args.symbols.split(",")
    cfg = load_active_score()
    path = CACHE_DIR / f"features_v{args.version}{'_sim' if args.sim else ''}.parquet"
    if not path.exists():
        print("ejecutar 'features' primero"); return
    feats = pd.read_parquet(path)
    scored = compose(feats, cfg)
    cds = _load_all_candles(symbols, sim=args.sim)
    if not cds:
        print("sin velas"); return
    candles_long = pd.concat(cds.values(), ignore_index=True)
    trades = backtest(scored, candles_long, eligible_only=args.eligible_only)
    metrics = backtest_metrics(trades)
    run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    trades.to_parquet(RESULTS_DIR / f"backtest_{run_id}.parquet", index=False)
    (RESULTS_DIR / f"backtest_{run_id}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def cmd_optimize(args):
    symbols = args.symbols.split(",")
    path = CACHE_DIR / f"features_v{args.version}{'_sim' if args.sim else ''}.parquet"
    if not path.exists():
        print("ejecutar 'features' primero"); return
    feats = pd.read_parquet(path)
    cds = _load_all_candles(symbols, sim=args.sim)
    if not cds:
        print("sin velas"); return
    candles_long = pd.concat(cds.values(), ignore_index=True)
    space = {
        "technical": {"ta_rsi_14_z":    (-1.0, 1.0)},
        "orderflow": {"of_delta_180_z": (-1.5, 1.5)},
        "relative":  {"x_resid_30_z":   (-1.0, 1.5)},
    }
    trials, best, summ = optimize(feats, candles_long, SCORE_CONFIG_V1, space,
                                   n_trials=args.trials, n_folds=args.folds)
    run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    trials.to_parquet(RESULTS_DIR / f"trials_{run_id}.parquet", index=False)
    (RESULTS_DIR / f"optimize_{run_id}.json").write_text(
        json.dumps({"summary": summ, "best": best}, indent=2))
    print(json.dumps(summ, indent=2))
    if best and args.publish:
        save_active_score(best)
        print("config publicada → config/active_score.json")


def cmd_scan(args):
    cfg = load_active_score()
    snaps = {s: live_feed.get_snapshot(s) for s in SYMBOLS}
    try:
        feats = build_features_live(snaps)
    except Exception as e:
        print(f"[scan] error features: {e}"); return
    if feats.empty:
        print("sin features"); return
    latest = feats["ts"].max()
    feats = feats[feats["ts"] == latest]
    scored = compose(feats, cfg)
    cols = ["symbol", "score_final", "rank", "is_eligible",
            "trig_global", "trig_blocking"]
    print(scored.sort_values("score_final", ascending=False)[cols].to_string(index=False))


def cmd_lab(args):
    ns = lambda **kw: argparse.Namespace(**kw)
    cmd_download(ns(symbols=args.symbols, days=args.days,
                    start=None, end=None, sim=args.sim))
    cmd_features(ns(symbols=args.symbols, version=args.version, sim=args.sim))
    cmd_optimize(ns(symbols=args.symbols, version=args.version,
                    trials=args.trials, folds=5, publish=True, sim=args.sim))
    cmd_backtest(ns(symbols=args.symbols, version=args.version,
                    sim=args.sim, eligible_only=False))


def cmd_validate(args):
    import validate
    validate.run_all()


def cmd_report(args):
    run_id = args.run_id
    trades_path  = RESULTS_DIR / f"backtest_{run_id}.parquet"
    metrics_path = RESULTS_DIR / f"backtest_{run_id}.json"
    if not trades_path.exists():
        print("run_id inexistente"); return
    trades  = pd.read_parquet(trades_path)
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    text = report(run_id, trades, metrics, None,
                  RESULTS_DIR / f"report_{run_id}.md")
    print(text[:500])


def main():
    p = argparse.ArgumentParser(prog="run.py")
    sub = p.add_subparsers(dest="cmd", required=True)

    specs = [
        ("download", cmd_download, [("--symbols", str, ",".join(SYMBOLS)),
                                    ("--days", int, 30),
                                    ("--start", str, None),
                                    ("--end", str, None),
                                    ("--sim", bool, False)]),
        ("features", cmd_features, [("--symbols", str, ",".join(SYMBOLS)),
                                    ("--version", int, 1),
                                    ("--sim", bool, False)]),
        ("backtest", cmd_backtest, [("--symbols", str, ",".join(SYMBOLS)),
                                    ("--version", int, 1),
                                    ("--sim", bool, False),
                                    ("--eligible_only", bool, False)]),
        ("optimize", cmd_optimize, [("--symbols", str, ",".join(SYMBOLS)),
                                    ("--version", int, 1),
                                    ("--trials", int, 100),
                                    ("--folds", int, 5),
                                    ("--publish", bool, True),
                                    ("--sim", bool, False)]),
        ("scan",     cmd_scan,     []),
        ("lab",      cmd_lab,      [("--symbols", str, ",".join(SYMBOLS)),
                                    ("--days", int, 30),
                                    ("--version", int, 1),
                                    ("--trials", int, 100),
                                    ("--sim", bool, False)]),
        ("validate", cmd_validate, []),
        ("report",   cmd_report,   [("--run_id", str, "")]),
    ]
    for name, fn, extra in specs:
        sp = sub.add_parser(name)
        for opt, typ, default in extra:
            if typ is bool:
                sp.add_argument(opt, default=default, action="store_true")
            else:
                sp.add_argument(opt, type=typ, default=default)
        sp.set_defaults(func=fn)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
