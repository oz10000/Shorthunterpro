"""data.py — Backends de datos.

- HistoryBackend: Binance Vision klines (con retry/backoff + sim mode).
- LiveFeedBackend: OKX WS + REST con fallback y freshness checks.
- save_parquet/load_parquet con write atómico (os.replace).
"""
from __future__ import annotations
import io, json, os, threading, time, zipfile
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import websocket

from config import (
    SYMBOLS, OKX_INSTRUMENTS, BINANCE_FUTURES_SYMBOLS,
    OKX_REST, OKX_WS, BINANCE_VISION,
    DB_DIR, CANDLE_LIMIT, WS_FRESHNESS_S,
    warmup_required, traced, FeedError, DataError, logger,
)

# ----- Esquema canónico de velas -----
CANDLE_COLS = ["ts", "open", "high", "low", "close", "volume",
               "delta", "buy_vol", "sell_vol", "trades"]

_CANDLE_DTYPES = {
    "ts": "int64", "open": "float64", "high": "float64",
    "low": "float64", "close": "float64", "volume": "float64",
    "delta": "float64", "buy_vol": "float64", "sell_vol": "float64",
    "trades": "int64",
}


def _empty_candles() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=_CANDLE_DTYPES[c]) for c in CANDLE_COLS})


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.Series(dtype="int64"),
        "price":     pd.Series(dtype="float64"),
        "quantity":  pd.Series(dtype="float64"),
        "side":      pd.Series(dtype="object"),
    })


# ---------------------------------------------------------------------------
# HTTP con retry + backoff (trata 404 como "no data", 429/5xx como error)
# ---------------------------------------------------------------------------
def _http_get(url: str, *, timeout: int = 30, retries: int = 3,
              backoff: float = 2.0) -> requests.Response:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 404:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                last = requests.HTTPError(f"{r.status_code} {url}")
                time.sleep(backoff ** attempt)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last = e
            time.sleep(backoff ** attempt)
    raise FeedError(f"http fail tras {retries} intentos: {last}")


# ---------------------------------------------------------------------------
# Parquet store — escritura atómica
# ---------------------------------------------------------------------------
@traced("data", "save_parquet")
def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)   # Windows-safe


@traced("data", "load_parquet")
def load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def db_path(symbol: str) -> Path:
    return DB_DIR / f"{symbol}_1m.parquet"


def sim_db_path(symbol: str) -> Path:
    return DB_DIR / f"{symbol}_1m_sim.parquet"


# ---------------------------------------------------------------------------
# HistoryBackend — Binance Vision
# ---------------------------------------------------------------------------
def _parse_kline_zip(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None, names=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "buy_base", "buy_quote", "ignore"])
    df["ts"] = df["open_time"].astype("int64")
    for c in ("open", "high", "low", "close", "volume",
              "quote_volume", "trades", "buy_base", "buy_quote"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["buy_vol"]  = df["buy_base"].astype(float)
    df["sell_vol"] = df["volume"].astype(float) - df["buy_vol"]
    df["delta"]    = df["buy_vol"] - df["sell_vol"]
    df["trades"]   = df["trades"].astype("int64")
    out = df[CANDLE_COLS].copy()
    return out.sort_values("ts").reset_index(drop=True)


@traced("data", "fetch_binance_klines")
def fetch_binance_klines(symbol: str, date_str: str) -> pd.DataFrame:
    """Una fecha YYYY-MM-DD. DataFrame canónico o vacío si 404."""
    bs  = BINANCE_FUTURES_SYMBOLS[symbol]
    url = (f"{BINANCE_VISION}/data/futures/um/daily/klines/"
           f"{bs}/1m/{bs}-1m-{date_str}.zip")
    try:
        r = _http_get(url)
        if r.status_code == 404:
            logger.info(f"[data] klines 404 {symbol} {date_str}")
            return _empty_candles()
        return _parse_kline_zip(r.content)
    except FeedError as e:
        logger.warning(f"[data] klines fail {symbol} {date_str}: {e}")
        raise
    except Exception as e:
        logger.warning(f"[data] klines parse {symbol} {date_str}: {e}")
        return _empty_candles()


def _daterange(start: str, end: str):
    s = pd.Timestamp(start); e = pd.Timestamp(end)
    while s <= e:
        yield s.strftime("%Y-%m-%d")
        s += pd.Timedelta(days=1)


@traced("data", "sync_history")
def sync_history(symbols: list[str], start_date: str, end_date: str,
                 sim: bool = False, seed: int = 42) -> dict:
    report = {}
    if sim:
        return _sync_history_sim(symbols, start_date, end_date, seed=seed)
    for sym in symbols:
        path = db_path(sym)
        old  = load_parquet(path)
        have = set(old["ts"].tolist()) if not old.empty else set()
        new_chunks = []
        for d in _daterange(start_date, end_date):
            try:
                df = fetch_binance_klines(sym, d)
            except FeedError:
                report.setdefault(sym, {"status": "partial", "days_failed": []})
                report[sym]["days_failed"].append(d)
                continue
            if df.empty:
                continue
            new = df[~df["ts"].isin(have)]
            if not new.empty:
                new_chunks.append(new)
                have.update(new["ts"].tolist())
        if new_chunks:
            merged = pd.concat([old] + new_chunks, ignore_index=True)
        else:
            merged = old
        if merged.empty:
            report.setdefault(sym, {})["rows"] = 0
            report[sym].setdefault("status", "empty")
            continue
        merged = (merged.drop_duplicates("ts")
                        .sort_values("ts").reset_index(drop=True))
        save_parquet(merged, path)
        report.setdefault(sym, {}).update({
            "rows":     len(merged),
            "start_ts": int(merged["ts"].iloc[0]),
            "end_ts":   int(merged["ts"].iloc[-1]),
        })
        report[sym].setdefault("status", "ok")
    return report


# ---------------------------------------------------------------------------
# MODO SIMULACIÓN — datos sintéticos plausibles (NUNCA mezclan con reales)
# ---------------------------------------------------------------------------
def synthesize_candles(symbol: str, start_ts: int, end_ts: int,
                       seed: int = 42) -> pd.DataFrame:
    """GBM con regímenes de volatilidad y delta correlacionada con retorno."""
    n = int((end_ts - start_ts) // 60_000)
    if n <= 0:
        return _empty_candles()
    rng  = np.random.default_rng(seed + abs(hash(symbol)) % 10_000)
    base = 10.0 + (abs(hash(symbol)) % 90)
    vol  = np.where(rng.random(n) < 0.05, 0.0015, 0.0004)
    ret  = rng.normal(0, vol)
    close = base * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[base], close[:-1]])
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0002, n)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0002, n)))
    vol_base = rng.lognormal(0, 0.5, n) * base * 0.001
    buy  = vol_base * (0.5 + 0.3 * np.sign(ret))
    sell = vol_base - buy
    return pd.DataFrame({
        "ts": start_ts + np.arange(n, dtype="int64") * 60_000,
        "open": open_, "high": hi, "low": lo, "close": close,
        "volume": vol_base, "delta": buy - sell,
        "buy_vol": buy, "sell_vol": sell,
        "trades": (vol_base * 10).astype("int64"),
    })


def _sync_history_sim(symbols, start_date, end_date, seed=42) -> dict:
    s = pd.Timestamp(start_date); e = pd.Timestamp(end_date)
    start_ts = int(s.value // 1_000_000); end_ts = int(e.value // 1_000_000)
    rep = {}
    for sym in symbols:
        df = synthesize_candles(sym, start_ts, end_ts, seed=seed)
        save_parquet(df, sim_db_path(sym))
        rep[sym] = {"rows": len(df), "status": "sim", "source": "synthetic"}
    return rep


# ---------------------------------------------------------------------------
# LiveFeedBackend — OKX WS + REST
# ---------------------------------------------------------------------------
def _okx_candles_to_df(raw_list) -> pd.DataFrame:
    rows = []
    for r in raw_list:
        if len(r) > 8 and r[8] != "1":   # sólo cerradas
            continue
        rows.append({"ts": int(r[0]), "open": float(r[1]), "high": float(r[2]),
                     "low": float(r[3]), "close": float(r[4]), "volume": float(r[5])})
    if not rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    return (pd.DataFrame(rows).drop_duplicates("ts")
              .sort_values("ts").reset_index(drop=True))


def _okx_trades_to_df(raw_list) -> pd.DataFrame:
    rows = [{"timestamp": int(t["ts"]), "price": float(t["px"]),
             "quantity": float(t["sz"]),
             "side": "buy" if t.get("side") == "buy" else "sell"}
            for t in raw_list]
    if not rows:
        return _empty_trades()
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def _okx_book_to_dict(raw) -> dict:
    if not raw or "data" not in raw or not raw["data"]:
        return {}
    d = raw["data"][0]
    bids = [[float(p), float(q)] for p, q, *_ in d.get("bids", [])]
    asks = [[float(p), float(q)] for p, q, *_ in d.get("asks", [])]
    if not bids or not asks:
        return {}
    mid = (bids[0][0] + asks[0][0]) / 2
    return {"bids": bids, "asks": asks, "mid_price": mid,
            "spread_bps": (asks[0][0] - bids[0][0]) / mid * 1e4,
            "depth_bid_usd": sum(p * q for p, q in bids),
            "depth_ask_usd": sum(p * q for p, q in asks)}


class LiveFeedBackend:
    def __init__(self):
        self._state = {
            "started": False, "okx_ws_ok": False,
            "last_source": "init", "last_source_type": "init",
            "last_latency_ms": 0,
            "ts_candle": 0, "ts_trade": 0, "ts_book": 0,
        }
        self._lock = threading.Lock()
        self._buf: dict = {}

    # --- WS ---
    def _ping_loop(self, ws):
        try:
            while True:
                time.sleep(20)
                ws.send(json.dumps({"op": "ping"}))
        except Exception:
            pass

    def _handle_okx_msg(self, msg):
        if "data" not in msg or "arg" not in msg:
            return
        inst = msg["arg"].get("instId", "")
        sym  = next((s for s, i in OKX_INSTRUMENTS.items() if i == inst), None)
        if not sym:
            return
        ch  = msg["arg"].get("channel", "")
        now = int(time.time() * 1000)
        with self._lock:
            buf = self._buf.setdefault(sym, {
                "candles": {}, "trades": deque(maxlen=10_000),
                "orderbook": {},
                "ts_candle": 0, "ts_trade": 0, "ts_book": 0,
            })
            if ch.startswith("candle"):
                for c in msg["data"]:
                    if len(c) > 8 and c[8] == "1":
                        buf["candles"][int(c[0])] = c
                keys = sorted(buf["candles"].keys())[-CANDLE_LIMIT:]
                buf["candles"] = {k: buf["candles"][k] for k in keys}
                buf["ts_candle"] = now
                self._state["ts_candle"] = now
            elif ch == "trades":
                for t in msg["data"]:
                    buf["trades"].append(t)
                buf["ts_trade"] = now
                self._state["ts_trade"] = now
            elif ch.startswith("books"):
                d = msg["data"][0]
                bids = [[float(p), float(q)] for p, q, *_ in d.get("bids", [])]
                asks = [[float(p), float(q)] for p, q, *_ in d.get("asks", [])]
                if bids and asks:
                    mid = (bids[0][0] + asks[0][0]) / 2
                    buf["orderbook"] = {
                        "bids": bids, "asks": asks, "mid_price": mid,
                        "spread_bps": (asks[0][0] - bids[0][0]) / mid * 1e4,
                        "depth_bid_usd": sum(p * q for p, q in bids),
                        "depth_ask_usd": sum(p * q for p, q in asks)}
                buf["ts_book"] = now
                self._state["ts_book"] = now

    def _okx_ws_loop(self):
        subs = []
        for inst in OKX_INSTRUMENTS.values():
            subs += [{"channel": "candle1m", "instId": inst},
                     {"channel": "trades",   "instId": inst},
                     {"channel": "books5",   "instId": inst}]
        backoff = 1.0
        while True:
            try:
                ws = websocket.create_connection(OKX_WS, timeout=10)
                ws.send(json.dumps({"op": "subscribe", "args": subs}))
                threading.Thread(target=self._ping_loop, args=(ws,), daemon=True).start()
                with self._lock:
                    self._state["okx_ws_ok"] = True
                backoff = 1.0
                while True:
                    raw = ws.recv()
                    if not raw:
                        break
                    self._handle_okx_msg(json.loads(raw))
            except Exception as e:
                logger.warning(f"[data] OKX WS caído: {e}")
                with self._lock:
                    self._state["okx_ws_ok"] = False
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    def _ensure_started(self):
        with self._lock:
            if self._state["started"]:
                return
            self._state["started"] = True
        threading.Thread(target=self._okx_ws_loop, daemon=True).start()

    # --- snapshots ---
    def _okx_ws_snapshot(self, symbol: str) -> Optional[dict]:
        with self._lock:
            buf = self._buf.get(symbol)
            if not buf or not buf["candles"]:
                return None
            now = int(time.time() * 1000)
            if now - buf["ts_candle"] > WS_FRESHNESS_S * 1000:
                return None
            raw_candles = list(buf["candles"].values())
            raw_trades  = list(buf["trades"])
            ob = dict(buf["orderbook"]) if buf["orderbook"] else {}
            latency = now - buf["ts_candle"]
        return {"candles": _okx_candles_to_df(raw_candles),
                "trades":  _okx_trades_to_df(raw_trades),
                "orderbook": ob,
                "source": "okx", "source_type": "websocket",
                "latency_ms": latency}

    def _okx_rest_snapshot(self, symbol: str) -> Optional[dict]:
        inst = OKX_INSTRUMENTS[symbol]
        t0 = time.time()
        try:
            r = requests.get(f"{OKX_REST}/api/v5/market/candles",
                             params={"instId": inst, "bar": "1m",
                                     "limit": CANDLE_LIMIT}, timeout=8)
            r.raise_for_status()
            candles = _okx_candles_to_df(r.json().get("data", []))
            if candles.empty:
                return None
            rt = requests.get(f"{OKX_REST}/api/v5/market/trades",
                              params={"instId": inst, "limit": 500}, timeout=8)
            trades = _okx_trades_to_df(rt.json().get("data", [])) if rt.ok else _empty_trades()
            rb = requests.get(f"{OKX_REST}/api/v5/market/books",
                              params={"instId": inst, "sz": 20}, timeout=8)
            ob = _okx_book_to_dict(rb.json()) if rb.ok else {}
            return {"candles": candles, "trades": trades, "orderbook": ob,
                    "source": "okx", "source_type": "rest",
                    "latency_ms": int((time.time() - t0) * 1000)}
        except Exception as e:
            logger.warning(f"[data] OKX REST {symbol}: {e}")
            return None

    def get_snapshot(self, symbol: str) -> dict:
        self._ensure_started()
        s = self._okx_ws_snapshot(symbol)
        if s and len(s["candles"]) >= warmup_required():
            self._set_source(s); return s
        s = self._okx_rest_snapshot(symbol)
        if s:
            self._set_source(s); return s
        empty = {"candles": _empty_candles(), "trades": _empty_trades(),
                 "orderbook": {}, "source": "none", "source_type": "none",
                 "latency_ms": 0}
        self._set_source(empty)
        return empty

    def _set_source(self, s: dict):
        with self._lock:
            self._state["last_source"]      = s["source"]
            self._state["last_source_type"] = s["source_type"]
            self._state["last_latency_ms"]  = s["latency_ms"]

    def get_feed_status(self) -> dict:
        self._ensure_started()
        with self._lock:
            return {"okx_ws": self._state["okx_ws_ok"],
                    "ts_candle": self._state["ts_candle"],
                    "ts_trade":  self._state["ts_trade"],
                    "ts_book":   self._state["ts_book"],
                    "source": self._state["last_source"],
                    "source_type": self._state["last_source_type"],
                    "latency_ms": self._state["last_latency_ms"]}


live_feed = LiveFeedBackend()
