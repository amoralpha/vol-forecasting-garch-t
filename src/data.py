import numpy as np
import pandas as pd
import yfinance as yf


def get_ohlc(ticker: str, start: str = "2010-01-01", end: str | None = None) -> pd.DataFrame:
    # fetch ohlc from yfinance
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    return df


def log_returns(ohlc: pd.DataFrame) -> pd.Series:
    # percent log returns
    r = 100.0 * np.log(ohlc["Close"] / ohlc["Close"].shift(1))
    r = r.dropna()
    r.name = "r_pct"
    return r