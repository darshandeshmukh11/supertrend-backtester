# Supertrend Backtester

A simple Streamlit app to backtest the Supertrend indicator.

Features:
- Supertrend calculation with configurable ATR period and multiplier.
- Backtesting using daily data from Yahoo Finance (last 5 years default).
- Fixed capital per trade (default $100,000) with shares = floor(capital / entry price).
- Interactive candlestick chart with Supertrend and entry/exit markers.
- Trades table with P/L and percentage return.

## Requirements

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Notes
- The app detects Supertrend flips on daily candles and enters/exits at the next trading day open.
- Adjust parameters in the sidebar (ATR period, multiplier, capital, date range).

### Indian equities / NIFTY50

- The app includes a searchable list of NIFTY50 tickers (NSE) in the ticker selector. Yahoo Finance uses the `.NS` suffix for NSE symbols (for example `RELIANCE.NS`).
- If you choose `Custom` you may type a symbol with or without the `.NS` suffix; the app will append `.NS` automatically when appropriate.
- Values and P/L are shown in INR (₹). The sidebar `Capital per trade` is in INR.
### Indian equities / NIFTY50

- The app includes a searchable list of NIFTY50 tickers (NSE) in the ticker selector. Yahoo Finance uses the `.NS` suffix for NSE symbols (for example `RELIANCE.NS`).
- If you choose `Custom` you may type a symbol with or without the `.NS` suffix; the app will append `.NS` automatically when appropriate.
