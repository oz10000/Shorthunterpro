"""config.py — Configuración central, versiones, SCORE_CONFIG_V1, @traced, enums."""
from __future__ import annotations
import os, sys, json, time, logging, functools, traceback
from pathlib import Path

SCHEMA_VERSION   = 1
FEATURES_VERSION = 1
DATA_VERSION     = 1

# Modo de cálculo del "mercado" para correlación/residuos
CORR_MODE   = "benchmark_plus_regime"   # benchmark_only | benchmark_plus_regime | full
MAX_FEATURE_VARIANTS = 3

ROOT = Path(__file__).resolve().parent
DB_DIR      = ROOT / "database";      DB_DIR.mkdir(exist_ok=True)
CACHE_DIR   = ROOT / "cache";         CACHE_DIR.mkdir(exist_ok=True)
RESULTS_DIR = ROOT / "results";       RESULTS_DIR.mkdir(exist_ok=True)
CONFIG_DIR  = ROOT / "config";        CONFIG_DIR.mkdir(exist_ok=True)
LOG_DIR     = ROOT / "logs";          LOG_DIR.mkdir(exist_ok=True)

SYMBOLS      = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "BNB", "LTC"]
MARKET_INDEX = "BTC"

OKX_INSTRUMENTS         = {s: f"{s}-USDT-SWAP" for s in SYMBOLS}
BINANCE_FUTURES_SYMBOLS = {s: f"{s}USDT"      for s in SYMBOLS}

OKX_REST       = "https://www.okx.com"
OKX_WS         = "wss://ws.okx.com:8443/ws/v5/public"
BINANCE_VISION = "https://data.binance.vision"

TF           = "1m"
CANDLE_LIMIT = 300
FLOW_WINDOWS_S   = [30, 60, 180]
WS_FRESHNESS_S   = 3
FLOW_FRESHNESS_S = 60
MAX_SPREAD_BPS   = 3.0
MIN_DEPTH_USD    = 30_000

RSI_LENGTHS    = (14, 21)
MACD_PARAMS    = ((12, 26, 9), (8, 21, 5))
CORR_WINDOWS   = (30, 60)
ATR_LENGTH     = 14
ADX_LENGTH     = 14
STRUCT_WINDOW  = 20
SUPPORT_LOOKBACK = 5

SCORE_WATCH    = 40
SCORE_POSSIBLE = 60
SCORE_HIGH     = 75

SCORE_CONFIG_V1 = {
    "version": 1,
    "factors": {
        "technical":  {"weight": 0.30, "components": {
            "ta_rsi_14_z": 0.30, "ta_macd_hist_12_26_9_z": 0.30,
            "ta_roc_5_z": 0.20,  "ta_adx_14_z": 0.20}},
        "structure":  {"weight": 0.20, "components": {
            "st_dist_high_20_z": 0.40, "st_dist_low_5_z": 0.30,
            "st_lower_highs_5_z": 0.30}},
        "orderflow":  {"weight": 0.25, "components": {
            "of_delta_180_z": 0.40, "of_cvd_60_z": 0.30, "of_cvd_180_z": 0.30}},
        "relative":   {"weight": 0.15, "components": {
            "x_resid_30_z": 0.60, "x_resid_60_z": 0.40}},
        "trigger":    {"weight": 0.10, "components": {"trig_global": 1.0}},
    },
    "eligibility": {
        "min_liq_mult": 0.85, "min_rsi": 20,
        "min_trigger": 0.30,  "min_resid_z": 0.0,
    },
}


def warmup_required() -> int:
    """max(240, max_window + 5*longest_recursive)."""
    max_rec = max(max(RSI_LENGTHS), max(p[1] for p in MACD_PARAMS))
    max_win = max(max(CORR_WINDOWS), STRUCT_WINDOW)
    return max(240, max_win + 5 * max_rec)


def has_benchmark() -> bool:
    return MARKET_INDEX in SYMBOLS


# ---- Logging estructurado ----
def _setup_logger() -> logging.Logger:
    log = logging.getLogger("short_hunter")
    if log.handlers:
        return log
    log.setLevel(logging.DEBUG)
    fh = logging.FileHandler(LOG_DIR / f"{time.strftime('%Y-%m-%d')}.jsonl", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stderr); sh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(message)s")
    fh.setFormatter(fmt); sh.setFormatter(fmt)
    log.addHandler(fh); log.addHandler(sh)
    return log

logger = _setup_logger()


def traced(module: str, function: str):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            try:
                return fn(*a, **kw)
            except Exception as e:
                logger.error(json.dumps({
                    "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "module": module, "function": function,
                    "exc_type": type(e).__name__, "exc_msg": str(e),
                    "tb": traceback.format_exc(),
                    "args": [repr(x)[:120] for x in a],
                    "kwargs": {k: repr(v)[:120] for k, v in kw.items()},
                }))
                raise
        return wrapper
    return deco


class SHError(Exception): ...
class FeedError(SHError): ...
class DataError(SHError): ...
class ScoringError(SHError): ...
class ConfigError(SHError): ...
class PersistenceError(SHError): ...


ACTIVE_SCORE_PATH = CONFIG_DIR / "active_score.json"


def validate_score_config(cfg: dict) -> None:
    """Valida estructura mínima de SCORE_CONFIG_V1 (o variante)."""
    for key in ("version", "factors", "eligibility"):
        if key not in cfg:
            raise ConfigError(f"config sin '{key}'")
    for fname, spec in cfg["factors"].items():
        if "weight" not in spec or "components" not in spec:
            raise ConfigError(f"factor '{fname}' incompleto")
        if spec["weight"] < 0:
            raise ConfigError(f"factor '{fname}' weight<0")
        if not spec["components"]:
            raise ConfigError(f"factor '{fname}' sin componentes")
    total_w = sum(f["weight"] for f in cfg["factors"].values())
    if total_w <= 0:
        raise ConfigError("suma de weights <= 0")
    for k in ("min_liq_mult", "min_rsi", "min_trigger", "min_resid_z"):
        if k not in cfg["eligibility"]:
            raise ConfigError(f"eligibility sin '{k}'")


def load_active_score() -> dict:
    if ACTIVE_SCORE_PATH.exists():
        try:
            cfg = json.loads(ACTIVE_SCORE_PATH.read_text())
            validate_score_config(cfg)
            return cfg
        except Exception:
            logger.warning("active_score.json corrupto, usando V1")
    return SCORE_CONFIG_V1


def save_active_score(cfg: dict) -> None:
    validate_score_config(cfg)
    tmp = ACTIVE_SCORE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    os.replace(tmp, ACTIVE_SCORE_PATH)
