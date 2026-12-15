import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import get_ohlc, log_returns

# download nifty and save snapshot
ohlc = get_ohlc("^NSEI", start="2010-01-01")
r = log_returns(ohlc)
r.to_csv("data/nifty_returns_snapshot.csv", index=True, header=True)
print(f"Length: {len(r)}")
print(f"First date: {r.index[0].date()}")
print(f"Last date: {r.index[-1].date()}")