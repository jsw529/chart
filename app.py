from __future__ import annotations
from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd
import numpy as np
import yfinance as yf
from typing import List

app = FastAPI(title="StockScanner Web")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_UNIVERSE = ["AAPL", "MSFT", "NVDA", "005930.KS", "000660.KS", "035420.KS"]

class ScanParams(BaseModel):
    universe: List[str] = DEFAULT_UNIVERSE
    capital: float = 5_000_000
    risk_per_trade: float = 0.005
    lookback_high: int = 20
    vol_avg_window: int = 20
    vol_multiplier: float = 1.5
    atr_window: int = 14
    trail_atr_mult: float = 2.0
    targets_R: List[float] = [1.0, 2.0]
    start: str = "2020-01-01"

def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high = df['High']
    low = df['Low']
    close = df['Close'].shift(1)
    tr = np.maximum(high - low, np.maximum((high - close).abs(), (low - close).abs()))
    return pd.Series(tr).rolling(window).mean().rename("ATR")

def load(symbol: str, start="2020-01-01") -> pd.DataFrame:
    df = yf.download(symbol, start=start, progress=False)
    return df

def position_size(entry: float, stop: float, capital: float, risk_pct: float) -> int:
    r_value = entry - stop
    if r_value <= 0:
        return 0
    cash_r = capital * risk_pct
    size = np.floor(cash_r / r_value)
    return int(max(0, size))

def scan_symbol(symbol: str, p: ScanParams):
    df = load(symbol, start=p.start)
    if df.empty or len(df) < max(p.lookback_high, p.vol_avg_window, p.atr_window) + 1:
        return None
    df['ATR'] = atr(df, p.atr_window)
    df['HighLB'] = df['High'].rolling(p.lookback_high).max().shift(1)
    df['VolAvg'] = df['Volume'].rolling(p.vol_avg_window).mean().shift(1)

    row = df.iloc[-1]
    cond_break = (row['Close'] > row['HighLB']) and (row['Volume'] > row['VolAvg'] * p.vol_multiplier)
    if not cond_break or row['ATR'] <= 0:
        return None

    entry = float(row['Close'])
    stop = float(entry - p.trail_atr_mult * row['ATR'])
    r_val = entry - stop
    targets = [round(entry + r * r_val, 2) for r in p.targets_R]
    size = position_size(entry, stop, p.capital, p.risk_per_trade)
    return {
        "symbol": symbol,
        "date": str(df.index[-1].date()),
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "targets": targets,
        "size": size,
        "note": f"{p.lookback_high}일 신고가 + 거래량 {p.vol_multiplier}배"
    }

@app.get("/api/health")
def health():
    return {"ok": True}

@app.post("/api/scan")
def scan_endpoint(params: ScanParams = Body(default=None)):
    p = params or ScanParams()
    results = []
    for sym in p.universe:
        try:
            r = scan_symbol(sym, p)
            if r:
                results.append(r)
        except Exception as e:
            results.append({"symbol": sym, "error": str(e)})
    return {"signals": results}

app.mount("/", StaticFiles(directory="web", html=True), name="web")
