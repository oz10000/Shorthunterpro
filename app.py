"""app.py — Streamlit: Scanner (live) + Laboratorio (batch)."""
from __future__ import annotations
import json, subprocess, sys
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from config import (SYMBOLS, load_active_score, RESULTS_DIR, ROOT,
                    warmup_required)
from data import live_feed
from features import build_features_live
from score import compose


st.set_page_config(page_title="Short-Hunter v3", layout="wide")
st.title("Short-Hunter-Scanner v3")

mode = st.sidebar.radio("Modo", ["Scanner", "Laboratorio"])


# ======================= SCANNER =======================
@st.cache_data(ttl=30, show_spinner=False)
def _scan_cached():
    snaps = {s: live_feed.get_snapshot(s) for s in SYMBOLS}
    feats = build_features_live(snaps)
    if feats.empty:
        return pd.DataFrame()
    latest = feats["ts"].max()
    feats = feats[feats["ts"] == latest]
    return compose(feats, load_active_score())


@st.cache_data(ttl=5, show_spinner=False)
def _status_cached():
    return live_feed.get_feed_status()


def _render_scanner():
    status = _status_cached()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("OKX WebSocket", "✅" if status["okx_ws"] else "❌ (REST)")
    c2.metric("Fuente última señal", f"{status['source']} {status['source_type']}")
    c3.metric("Latencia", f"{status['latency_ms']} ms")
    c4.metric("Warm-up req.", f"{warmup_required()} velas")

    st.divider()
    try:
        df = _scan_cached()
    except Exception as e:
        st.error(f"Error en scan: {e}"); st.stop()
    if df.empty:
        st.warning("Sin datos en este ciclo."); st.stop()

    show = df[["symbol", "score_final", "rank", "is_eligible",
               "trig_global", "x_resid_30_z"]].copy()
    show.columns = ["Activo", "Score", "Rank", "Elegible", "Trigger", "Resid z"]
    st.dataframe(show.sort_values("Score", ascending=False),
                 use_container_width=True, hide_index=True)

    eligible = df[df["is_eligible"]].sort_values("score_final", ascending=False)
    if eligible.empty:
        st.info("Sin short de alta calidad en este ciclo.")
    else:
        top = eligible.iloc[0]
        st.markdown(f"### Mejor SHORT: **{top['symbol']}** "
                    f"(score {top['score_final']:.1f}, rank {int(top['rank'])})")
        st.markdown("**Por qué ocupa el primer lugar:**")
        for k, v in json.loads(top["explanation"]).items():
            st.markdown(f"- {k}: **{v:+.4f}**")

    st.divider()
    sel = st.selectbox("Detalle:", df["symbol"].tolist())
    row = df[df["symbol"] == sel].iloc[0]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Score final", f"{row['score_final']:.2f}")
        st.metric("Score raw",   f"{row['score_raw']:.2f}")
        st.metric("Liquidez",    f"×{row['liq_mult']:.2f}")
        st.metric("Trigger",     f"{row['trig_global']:.2%}")
        st.metric("Bloqueo",     row["trig_blocking"])
        st.metric("Elegible",    "✅" if row["is_eligible"] else
                                 f"❌ ({row['explanation_blocking']})")
    with c2:
        snap = live_feed.get_snapshot(sel)
        candles = snap["candles"]
        if not candles.empty:
            fig = go.Figure(data=[go.Candlestick(
                x=pd.to_datetime(candles["ts"], unit="ms"),
                open=candles["open"], high=candles["high"],
                low=candles["low"], close=candles["close"])])
            fig.update_layout(height=420, xaxis_rangeslider_visible=False,
                              margin=dict(l=0, r=0, t=20, b=0),
                              title=f"{sel} — velas 1m cerradas")
            st.plotly_chart(fig, use_container_width=True)


# ======================= LABORATORIO =======================
def _render_lab():
    st.subheader("Laboratorio cuantitativo")
    with st.form("lab_form"):
        symbols = st.multiselect("Activos", SYMBOLS, default=SYMBOLS)
        days    = st.slider("Días de histórico", 7, 90, 30)
        trials  = st.slider("Trials de optimización", 10, 500, 50)
        sim     = st.checkbox("Modo simulación (sintético)", value=False)
        run     = st.form_submit_button("Ejecutar lab completo")
    if run:
        cmd = [sys.executable, "run.py", "lab",
               "--symbols", ",".join(symbols),
               "--days", str(days), "--trials", str(trials)]
        if sim:
            cmd.append("--sim")
        with st.spinner("Ejecutando lab…"):
            try:
                p = subprocess.run(cmd, capture_output=True, text=True,
                                   cwd=str(ROOT), timeout=1800)
            except subprocess.TimeoutExpired:
                st.error("Lab excedió timeout (30 min)"); return
        if p.returncode != 0:
            st.error(f"Error: {p.stderr[-2000:]}")
        else:
            st.success("Lab completo.")
            st.code(p.stdout[-3000:])

    st.divider()
    st.subheader("Resultados recientes")
    if RESULTS_DIR.exists():
        for f in sorted(RESULTS_DIR.glob("optimize_*.json"), reverse=True)[:5]:
            with st.expander(f.name):
                st.json(json.loads(f.read_text()))
    st.subheader("Configuración activa del Scanner")
    st.json(load_active_score())


if mode == "Scanner":
    _render_scanner()
else:
    _render_lab()
