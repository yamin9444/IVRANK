#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# streamlit run app.py
# -*- coding: utf-8 -*-
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ================ PRESETS =================
PRESETS = {
    "AAPL": {"IV_WINDOW": 30, "MA_FAST": 20, "MA_SLOW": 50, "Z_LOW": -1.5, "Z_HIGH": 1.5, "DATA_PERIOD": "1y"},
    "MSFT": {"IV_WINDOW": 30, "MA_FAST": 20, "MA_SLOW": 50, "Z_LOW": -1.4, "Z_HIGH": 1.4, "DATA_PERIOD": "1y"},
    "TSLA": {"IV_WINDOW": 45, "MA_FAST": 20, "MA_SLOW": 60, "Z_LOW": -1.7, "Z_HIGH": 1.7, "DATA_PERIOD": "2y"},
    "NVDA": {"IV_WINDOW": 40, "MA_FAST": 20, "MA_SLOW": 60, "Z_LOW": -1.6, "Z_HIGH": 1.6, "DATA_PERIOD": "2y"},
    "_DEFAULT": {"IV_WINDOW": 30, "MA_FAST": 20, "MA_SLOW": 50, "Z_LOW": -1.5, "Z_HIGH": 1.5, "DATA_PERIOD": "1y"},
}
def params_for(t): return PRESETS.get(t.upper(), PRESETS["_DEFAULT"])

def get_trend(fast, slow, tol=0.005):
    if np.isnan(fast) or np.isnan(slow): return np.nan
    if fast > slow * (1 + tol): return "Haussière"
    if fast < slow * (1 - tol): return "Baissière"
    return "Neutre/Range"

def choose_setup(ivz, ivrank, trend, z_low, z_high):
    # 5 setups “prioritaires”
    if (0.5 <= ivz <= 1.5) and (30 <= ivrank <= 60) and trend == "Haussière": return "Short Bull Ratio Spread"
    if (0.3 <= ivz <= 1.2) and (30 <= ivrank <= 50) and trend == "Haussière": return "Bull Call Spread"
    if (ivz < -1.5)        and (ivrank < 30)       and trend == "Baissière": return "Long Put"
    if (ivz < -1.5)        and (ivrank < 30)       and trend == "Neutre/Range": return "Strip Straddle"
    if (ivz < -1.5)        and (ivrank < 30)       and trend == "Haussière": return "Strap Strangle"
    # Fallback génériques
    if ivz <= z_low:
        if trend == "Haussière": return "Achat Call"
        if trend == "Baissière": return "Achat Put"
        return "Achat Vol"
    if ivz >= z_high:
        if trend == "Haussière": return "Vente Put"
        if trend == "Baissière": return "Vente Call"
        return "Vente Vol"
    if trend == "Haussière": return "Achat Call"
    if trend == "Baissière": return "Achat Put"
    return "Achat Vol"

def interpret(trend, ivz, ivrank, setup):
    ttxt = {"Haussière":"Tendance haussière","Baissière":"Tendance baissière"}.get(trend,"Marché en range")
    ivtxt = "IV très basse" if ivz<=-1.5 else "IV sous sa moyenne" if ivz<=-0.5 else \
            "IV très haute" if ivz>=1.5 else "IV au-dessus de sa moyenne" if ivz>=0.5 else "IV neutre"
    return f"{ttxt} | {ivtxt} | IV Rank {ivrank:.1f}% → {setup}"

# ================ UI ================
st.set_page_config(page_title="Signal Options du Jour", layout="wide")
st.title("📈 Signal Options du Jour (ticker → résultats)")

ticker = st.text_input("Ticker (ex: AAPL, TSLA, NVDA…)", value="AAPL").upper()
if not ticker: st.stop()

p = params_for(ticker)
IV_WINDOW, MA_FAST, MA_SLOW, Z_LOW, Z_HIGH, PERIOD = (
    p["IV_WINDOW"], p["MA_FAST"], p["MA_SLOW"], p["Z_LOW"], p["Z_HIGH"], p["DATA_PERIOD"]
)

# ================ DATA ================
@st.cache_data(show_spinner=False, ttl=300)
def load_prices(t, period):
    return yf.download(t, period=period, interval="1d", auto_adjust=True)

data = load_prices(ticker, PERIOD)
if data.empty:
    st.error("⚠️ Pas de données pour ce ticker."); st.stop()

close = data["Close"].astype(float)
ret = close.pct_change()

# ================ IV proxy, IV_Z, IV Rank ================
rv = ret.rolling(IV_WINDOW).std() * np.sqrt(252)
rv = rv.dropna()
rv = pd.Series(np.squeeze(rv.values), index=rv.index, name="RV")

np.random.seed(0)
noise = pd.Series(np.random.normal(0, 0.10, size=len(rv)), index=rv.index)
iv = rv.mul(1 + noise, axis=0).clip(lower=1e-8)
iv_mean = iv.rolling(IV_WINDOW).mean()
iv_std  = iv.rolling(IV_WINDOW).std()
iv_z    = (iv - iv_mean) / iv_std

L = min(252, len(iv))
if L >= 30:
    roll_min = iv.rolling(L).min(); roll_max = iv.rolling(L).max()
    iv_rank = 100 * (iv - roll_min) / (roll_max - roll_min)
else:
    iv_rank = 100 * (iv - iv.min()) / (iv.max() - iv.min())

# ================ MAs & DF aligné (FIX rename) ================
ma_f = close.rolling(MA_FAST).mean()
ma_s = close.rolling(MA_SLOW).mean()

# -> FORCER 1D et construire via dict (pas de .rename qui plante)
close_s = pd.Series(np.squeeze(np.asarray(close)), index=close.index, name="Close")
ma_f_s  = pd.Series(np.squeeze(np.asarray(ma_f)),  index=ma_f.index,  name="MA_FAST")
ma_s_s  = pd.Series(np.squeeze(np.asarray(ma_s)),  index=ma_s.index,  name="MA_SLOW")
iv_s    = pd.Series(np.squeeze(np.asarray(iv)),    index=iv.index,    name="IV")
ivz_s   = pd.Series(np.squeeze(np.asarray(iv_z)),  index=iv_z.index,  name="IV_Z")
ivr_s   = pd.Series(np.squeeze(np.asarray(iv_rank)), index=iv_rank.index, name="IV_RANK")

df = pd.DataFrame({
    "Close":   close_s,
    "MA_FAST": ma_f_s,
    "MA_SLOW": ma_s_s,
    "IV":      iv_s,
    "IV_Z":    ivz_s,
    "IV_RANK": ivr_s,
}).dropna()

df["Trend"] = [get_trend(f, s) for f, s in zip(df["MA_FAST"], df["MA_SLOW"])]
if df.empty:
    st.error("Pas assez d’historique : augmente la période dans PRESETS."); st.stop()

# ================ Signal du jour ================
last = df.iloc[-1]
setup = choose_setup(float(last["IV_Z"]), float(last["IV_RANK"]), last["Trend"], Z_LOW, Z_HIGH)
msg = interpret(last["Trend"], float(last["IV_Z"]), float(last["IV_RANK"]), setup)

st.subheader("📊 Signal du jour")
st.success(msg)

st.dataframe(pd.DataFrame({
    "Date":[df.index[-1].strftime("%Y-%m-%d")],
    "Close":[round(last["Close"],2)],
    "Trend":[last["Trend"]],
    "IV":[round(last["IV"],3)],
    "IV_Z":[round(last["IV_Z"],2)],
    "IV_RANK":[round(last["IV_RANK"],1)],
    "Setup":[setup],
}), use_container_width=True)

# ================ Graphique compact ================
fig, ax = plt.subplots(figsize=(9,4))
ax.plot(df.index, df["Close"], label="Prix", linewidth=1.5)
ax.plot(df.index, df["MA_FAST"], label=f"MA{MA_FAST}", linewidth=1.1)
ax.plot(df.index, df["MA_SLOW"], label=f"MA{MA_SLOW}", linewidth=1.1)
ax.axvline(df.index[-1], color="red", linestyle="--", linewidth=1)
ax.set_title(f"{ticker} — {df.index[-1].strftime('%Y-%m-%d')} : {setup} (IV Rank {last['IV_RANK']:.1f}%)", fontsize=12)
ax.legend(fontsize=8); ax.grid(True, linestyle="--", alpha=0.5)
fig.tight_layout()
st.pyplot(fig)

st.caption("Note : IV = proxy (vol réalisée + bruit). Pour IV réelle, connecter une API d’options.")

