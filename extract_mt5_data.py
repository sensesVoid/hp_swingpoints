# extract_mt5_data.py
import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime
from pathlib import Path

# 1. Connect to the running MT5 terminal
if not mt5.initialize():
    print("initialize() failed, error code =", mt5.last_error())
    quit()

print("Connected:", mt5.terminal_info())
print("Account:", mt5.account_info())

# 2. Define what to extract
SYMBOLS = {
    "XAUUSD": "gold",
    "BTCUSD": "btc",
    "EURUSD": "eurusd",
}
DATE_FROM = datetime(2020, 1, 1)
DATE_TO = datetime.now()

OUT_DIR = Path("data/raw")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 3. Pull M1 bars for each symbol and save as parquet
for mt5_symbol, out_name in SYMBOLS.items():
    # make sure the symbol is visible/selected in Market Watch
    if not mt5.symbol_select(mt5_symbol, True):
        print(f"[WARNING] Could not select {mt5_symbol} — check exact symbol name "
              f"in your broker's Market Watch (it may have a suffix, e.g. 'XAUUSD.a' or 'GOLD#')")
        continue

    rates = mt5.copy_rates_range(mt5_symbol, mt5.TIMEFRAME_M1, DATE_FROM, DATE_TO)
    if rates is None or len(rates) == 0:
        print(f"[WARNING] No data returned for {mt5_symbol}, error =", mt5.last_error())
        continue

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    # MT5 returns: time, open, high, low, close, tick_volume, spread, real_volume
    out_path = OUT_DIR / f"{out_name}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"{mt5_symbol}: {len(df):,} bars saved -> {out_path} "
          f"({df['time'].min()} to {df['time'].max()})")

mt5.shutdown()