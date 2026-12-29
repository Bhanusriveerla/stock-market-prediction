"""Download SBI (NSE: SBIN) daily prices to data/SBI.csv."""
import yfinance as yf

df = yf.download("SBIN.NS", start="2023-01-01", end="2024-12-01", auto_adjust=False)
if df.empty:
    raise SystemExit("Download failed. Check your internet connection and retry.")
if df.columns.nlevels > 1:
    df.columns = df.columns.get_level_values(0)
df.index.name = "Date"
df.to_csv("data/SBI.csv")
print(f"Saved {len(df)} rows to data/SBI.csv")
