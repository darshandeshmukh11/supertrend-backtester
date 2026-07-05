import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import datetime
import plotly.graph_objects as go
from math import floor


st.set_page_config(layout="wide", page_title="Supertrend Backtester")

DEFAULT_ATR_PERIOD = 10
DEFAULT_MULTIPLIER = 2.2
DEFAULT_CAPITAL = 100000
DEFAULT_HISTORY_YEARS = 5

FALLBACK_NIFTY50 = [
    'ADANIENT.NS', 'ADANIPORTS.NS', 'APOLLOHOSP.NS', 'ASIANPAINT.NS', 'AXISBANK.NS',
    'BAJAJ-AUTO.NS', 'BAJFINANCE.NS', 'BAJAJFINSV.NS', 'BEL.NS', 'BHARTIARTL.NS',
    'CIPLA.NS', 'COALINDIA.NS', 'DRREDDY.NS', 'EICHERMOT.NS', 'ETERNAL.NS',
    'GRASIM.NS', 'HCLTECH.NS', 'HDFCBANK.NS', 'HDFCLIFE.NS', 'HEROMOTOCO.NS',
    'HINDALCO.NS', 'HINDUNILVR.NS', 'ICICIBANK.NS', 'ITC.NS', 'INFY.NS',
    'JSWSTEEL.NS', 'JIOFIN.NS', 'KOTAKBANK.NS', 'LT.NS', 'M&M.NS',
    'MARUTI.NS', 'NESTLEIND.NS', 'NTPC.NS', 'ONGC.NS', 'POWERGRID.NS',
    'RELIANCE.NS', 'SBILIFE.NS', 'SHRIRAMFIN.NS', 'SBIN.NS', 'SUNPHARMA.NS',
    'TCS.NS', 'TATACONSUM.NS', 'TATAMOTORS.NS', 'TATASTEEL.NS', 'TECHM.NS', 'TMPV.NS',
    'TITAN.NS', 'TRENT.NS', 'ULTRACEMCO.NS', 'WIPRO.NS'
]

# ---- Helpers ----
@st.cache_data(ttl=24 * 60 * 60)
def get_nifty50_tickers():
    url = 'https://archives.nseindia.com/content/indices/ind_nifty50list.csv'
    try:
        constituents = pd.read_csv(url)
        symbols = constituents['Symbol'].dropna().astype(str).str.strip().str.upper()
        tickers = [f'{symbol}.NS' for symbol in symbols]
    except Exception:
        tickers = FALLBACK_NIFTY50
    return sorted(dict.fromkeys(tickers))


@st.cache_data
def download_data(ticker: str, start: str, end: str):
    df = yf.download(ticker, start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        if len(df.columns.get_level_values(-1).unique()) == 1:
            df = df.droplevel(-1, axis=1)
        else:
            df = df.xs(ticker, axis=1, level=-1)
    df = df.dropna()
    return df


def _as_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a numeric Series for `col` even if df[col] is a DataFrame (multi-column)."""
    s = df[col]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.astype(float)


def _plot_series(df: pd.DataFrame, col: str) -> pd.Series:
    return _as_series(df, col).reindex(df.index)


def compute_atr(df: pd.DataFrame, period: int = 10):
    high = _as_series(df, 'High')
    low = _as_series(df, 'Low')
    close = _as_series(df, 'Close')
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=1).mean()
    return atr


def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 2.2):
    df = df.copy()
    if df.empty:
        return df
    # coerce columns to numeric Series (handles multi-column returns)
    high = _as_series(df, 'High')
    low = _as_series(df, 'Low')
    close = _as_series(df, 'Close')
    atr = compute_atr(df, period)
    hl2 = (high + low) / 2
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    # coerce to Series in case yfinance returned multi-column DataFrame
    if isinstance(basic_upper, pd.DataFrame):
        basic_upper = basic_upper.iloc[:, 0]
    if isinstance(basic_lower, pd.DataFrame):
        basic_lower = basic_lower.iloc[:, 0]

    # ensure numeric dtypes and initialize series with appropriate default values
    final_upper = basic_upper.copy().astype(float)
    final_lower = basic_lower.copy().astype(float)
    supertrend = pd.Series(np.nan, index=df.index, dtype=float)
    direction = pd.Series(0, index=df.index, dtype=int)

    # initialize first values safely using iat
    final_upper.iat[0] = float(basic_upper.iat[0])
    final_lower.iat[0] = float(basic_lower.iat[0])
    supertrend.iat[0] = float(final_upper.iat[0])
    direction.iat[0] = -1  # -1 = down (sell), 1 = up (buy)

    for i in range(1, len(df)):
        # compute final upper/lower bands
        if float(basic_upper.iat[i]) < final_upper.iat[i-1] or float(close.iat[i-1]) > final_upper.iat[i-1]:
            final_upper.iat[i] = float(basic_upper.iat[i])
        else:
            final_upper.iat[i] = final_upper.iat[i-1]

        if float(basic_lower.iat[i]) > final_lower.iat[i-1] or float(close.iat[i-1]) < final_lower.iat[i-1]:
            final_lower.iat[i] = float(basic_lower.iat[i])
        else:
            final_lower.iat[i] = final_lower.iat[i-1]

        # decide trend
        if direction.iat[i-1] == -1:
            if float(close.iat[i]) > final_upper.iat[i]:
                direction.iat[i] = 1
                supertrend.iat[i] = final_lower.iat[i]
            else:
                direction.iat[i] = -1
                supertrend.iat[i] = final_upper.iat[i]
        else:
            if float(close.iat[i]) < final_lower.iat[i]:
                direction.iat[i] = -1
                supertrend.iat[i] = final_upper.iat[i]
            else:
                direction.iat[i] = 1
                supertrend.iat[i] = final_lower.iat[i]

    df['ATR'] = atr
    df['FinalUpper'] = final_upper
    df['FinalLower'] = final_lower
    df['Supertrend'] = supertrend
    df['Direction'] = direction
    return df


def generate_trades(df: pd.DataFrame, capital_per_trade: float = 100000.0):
    trades = []
    in_position = False
    entry_price = 0.0
    entry_date = None
    shares = 0

    # Signals are detected on completed candles; trades execute on the next trading day's open.
    open_s = _as_series(df, 'Open')
    dir_s = df['Direction']
    if isinstance(dir_s, pd.DataFrame):
        dir_s = dir_s.iloc[:, 0]

    for i in range(1, len(df) - 1):
        prev_dir = int(dir_s.iat[i-1])
        cur_dir = int(dir_s.iat[i])
        execution_date = df.index[i + 1]
        execution_open = float(open_s.iat[i + 1])

        # Entry: direction flips to buy (1), buy on the next trading day's open.
        if (not in_position) and cur_dir == 1 and prev_dir != 1:
            entry_price = execution_open
            shares = floor(capital_per_trade / entry_price) if entry_price > 0.0 else 0
            if shares > 0:
                in_position = True
                entry_date = execution_date
                trades.append({
                    'Entry Date': entry_date,
                    'Entry Price': entry_price,
                    'Shares': shares,
                    'Exit Date': None,
                    'Exit Price': None,
                    'P/L': None,
                    '% Return': None
                })

        # Exit: direction flips to sell (-1), sell on the next trading day's open.
        if in_position and cur_dir == -1 and prev_dir != -1:
            exit_price = execution_open
            exit_date = execution_date
            last_trade = trades[-1]
            last_trade['Exit Date'] = exit_date
            last_trade['Exit Price'] = exit_price
            pl = (exit_price - last_trade['Entry Price']) * last_trade['Shares']
            pct = (exit_price - last_trade['Entry Price']) / last_trade['Entry Price'] * 100
            last_trade['P/L'] = pl
            last_trade['% Return'] = pct
            in_position = False
            entry_price = 0.0
            shares = 0
            entry_date = None

    # If still in position at the end, close at the last available open.
    if in_position:
        exit_price = float(open_s.iat[-1])
        exit_date = df.index[-1]
        last_trade = trades[-1]
        last_trade['Exit Date'] = exit_date
        last_trade['Exit Price'] = exit_price
        pl = (exit_price - last_trade['Entry Price']) * last_trade['Shares']
        pct = (exit_price - last_trade['Entry Price']) / last_trade['Entry Price'] * 100
        last_trade['P/L'] = pl
        last_trade['% Return'] = pct

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df['Entry Date'] = pd.to_datetime(trades_df['Entry Date']).dt.date
        trades_df['Exit Date'] = pd.to_datetime(trades_df['Exit Date']).dt.date
    return trades_df


def summarize_trades(ticker: str, trades_df: pd.DataFrame, capital_per_trade: float, data_rows: int):
    if trades_df.empty:
        return {
            'Ticker': ticker,
            'Data Days': data_rows,
            'Trades': 0,
            'Winning Trades': 0,
            'Losing Trades': 0,
            'Win Rate %': 0.0,
            'Total P/L': 0.0,
            'Total Return %': 0.0,
            'Avg Return %': 0.0,
            'Best Trade %': 0.0,
            'Worst Trade %': 0.0,
            'Profit Factor': np.nan,
            'Profitable': False,
        }

    total_pl = float(trades_df['P/L'].sum())
    wins = trades_df[trades_df['P/L'] > 0]
    losses = trades_df[trades_df['P/L'] <= 0]
    gross_profit = float(wins['P/L'].sum())
    gross_loss = abs(float(losses['P/L'].sum()))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    trades = len(trades_df)
    return {
        'Ticker': ticker,
        'Data Days': data_rows,
        'Trades': trades,
        'Winning Trades': len(wins),
        'Losing Trades': len(losses),
        'Win Rate %': len(wins) / trades * 100,
        'Total P/L': total_pl,
        'Total Return %': total_pl / (capital_per_trade * trades) * 100,
        'Avg Return %': float(trades_df['% Return'].mean()),
        'Best Trade %': float(trades_df['% Return'].max()),
        'Worst Trade %': float(trades_df['% Return'].min()),
        'Profit Factor': profit_factor,
        'Profitable': total_pl > 0,
    }


def run_backtest(ticker: str, start: str, end: str, period: int, multiplier: float, capital_per_trade: float):
    df = download_data(ticker, start, end)
    if df.empty:
        return df, pd.DataFrame(), summarize_trades(ticker, pd.DataFrame(), capital_per_trade, 0)
    df_st = compute_supertrend(df, period=period, multiplier=multiplier)
    trades_df = generate_trades(df_st, capital_per_trade=capital_per_trade)
    summary = summarize_trades(ticker, trades_df, capital_per_trade, len(df_st))
    return df_st, trades_df, summary


def latest_supertrend_signal(ticker: str, start: str, end: str, period: int, multiplier: float):
    df = download_data(ticker, start, end)
    if len(df) < 2:
        return None

    df_st = compute_supertrend(df, period=period, multiplier=multiplier)
    dir_s = df_st['Direction']
    if isinstance(dir_s, pd.DataFrame):
        dir_s = dir_s.iloc[:, 0]

    previous_direction = int(dir_s.iat[-2])
    current_direction = int(dir_s.iat[-1])
    if current_direction == previous_direction:
        return None

    signal = 'BUY' if current_direction == 1 else 'SELL'
    action = 'Plan buy at next trading session open' if signal == 'BUY' else 'Plan exit/sell at next trading session open'
    return {
        'Ticker': ticker,
        'Signal': signal,
        'Action': action,
        'Signal Date': pd.to_datetime(df_st.index[-1]).date(),
        'Close': float(_as_series(df_st, 'Close').iat[-1]),
        'Supertrend': float(_as_series(df_st, 'Supertrend').iat[-1]),
        'Previous Direction': 'BUY' if previous_direction == 1 else 'SELL',
        'Current Direction': 'BUY' if current_direction == 1 else 'SELL',
        'Data Days': len(df_st),
    }


def format_money(value):
    return f"₹{value:,.2f}"


def format_trades(trades_df: pd.DataFrame):
    display = trades_df.copy()
    for col in ['Entry Price', 'Exit Price', 'P/L']:
        if col in display.columns:
            display[col] = display[col].map(format_money)
    if '% Return' in display.columns:
        display['% Return'] = display['% Return'].map(lambda x: f"{x:.2f}%")
    return display


def format_summary(summary_df: pd.DataFrame):
    display = summary_df.copy()
    display['Total P/L'] = display['Total P/L'].map(format_money)
    for col in ['Win Rate %', 'Total Return %', 'Avg Return %', 'Best Trade %', 'Worst Trade %']:
        display[col] = display[col].map(lambda x: f"{x:.2f}%")
    display['Profit Factor'] = display['Profit Factor'].replace([np.inf], '∞')
    display['Profit Factor'] = display['Profit Factor'].map(
        lambda x: x if isinstance(x, str) else f"{x:.2f}" if pd.notna(x) else '-'
    )
    return display


def format_signal_scan(signal_df: pd.DataFrame):
    display = signal_df.copy()
    for col in ['Close', 'Supertrend']:
        display[col] = display[col].map(lambda x: f"₹{x:,.2f}")
    return display


# ---- Streamlit UI ----
st.title("Supertrend Backtester")

with st.sidebar:
    st.header('Parameters')
    nifty50 = get_nifty50_tickers()
    mode = st.radio('Run mode', ['Selected stock', 'All NIFTY 50 stocks', 'EOD signal scanner'])
    if mode == 'Selected stock':
        custom = st.text_input('Stock symbol', value='RELIANCE.NS', help='Examples: RELIANCE.NS, TCS.NS, AAPL, MSFT')
        ticker = custom.strip().upper()
    else:
        ticker = ''
    default_end_date = datetime.date.today()
    default_start_date = default_end_date - datetime.timedelta(days=365 * DEFAULT_HISTORY_YEARS)
    period = st.number_input('ATR Period', min_value=1, max_value=200, value=DEFAULT_ATR_PERIOD)
    multiplier = st.number_input('Multiplier', min_value=0.1, max_value=10.0, value=DEFAULT_MULTIPLIER, step=0.1)
    capital = st.number_input('Capital per stock per trade (INR)', value=DEFAULT_CAPITAL)
    end_date = st.date_input('End date', value=default_end_date)
    start_date = st.date_input('Start date', value=default_start_date)
    signal_filter = st.selectbox(
        'Scanner signals',
        ['Buy and Sell', 'Buy only', 'Sell only'],
        disabled=mode != 'EOD signal scanner'
    )
    button_label = 'Run EOD Scanner' if mode == 'EOD signal scanner' else 'Run Backtest'
    run = st.button(button_label)

st.caption(
    f"Rule set: Supertrend, ATR {period}, multiplier {multiplier}, daily candles, "
    f"{start_date} to {end_date}, {format_money(capital)} capital per stock per trade."
)

if run:
    start = start_date.isoformat()
    end = (end_date + datetime.timedelta(days=1)).isoformat()

    if mode == 'EOD signal scanner':
        st.subheader('EOD Supertrend Signal Scanner')
        st.write('Shows NIFTY 50 stocks where the latest daily candle produced a fresh Supertrend buy or sell signal.')
        signals = []
        progress = st.progress(0)
        status = st.empty()

        for position, symbol in enumerate(nifty50, start=1):
            status.write(f'Scanning {symbol} ({position}/{len(nifty50)})')
            signal = latest_supertrend_signal(symbol, start, end, period, multiplier)
            if signal is not None:
                signals.append(signal)
            progress.progress(position / len(nifty50))

        status.empty()
        signal_df = pd.DataFrame(signals)
        if not signal_df.empty:
            if signal_filter == 'Buy only':
                signal_df = signal_df[signal_df['Signal'] == 'BUY']
            elif signal_filter == 'Sell only':
                signal_df = signal_df[signal_df['Signal'] == 'SELL']

        if signal_df.empty:
            st.info('No fresh Supertrend buy or sell signals found for the latest daily candle in this scan.')
        else:
            buy_count = int((signal_df['Signal'] == 'BUY').sum())
            sell_count = int((signal_df['Signal'] == 'SELL').sum())
            col1, col2, col3 = st.columns(3)
            col1.metric('Signals found', len(signal_df))
            col2.metric('Buy signals', buy_count)
            col3.metric('Sell signals', sell_count)

            signal_df = signal_df.sort_values(['Signal', 'Ticker'])
            st.dataframe(format_signal_scan(signal_df), use_container_width=True)

        st.markdown('**Scanner rule**')
        st.write(
            'A stock appears here only when the latest daily Supertrend direction differs from the previous daily candle. '
            'The listed action is for the next trading session open.'
        )
        st.stop()

    if mode == 'All NIFTY 50 stocks':
        st.subheader('NIFTY 50 Supertrend Scan')
        summaries = []
        all_trades = []
        progress = st.progress(0)
        status = st.empty()

        for position, symbol in enumerate(nifty50, start=1):
            status.write(f'Analyzing {symbol} ({position}/{len(nifty50)})')
            _, stock_trades, stock_summary = run_backtest(symbol, start, end, period, multiplier, capital)
            summaries.append(stock_summary)
            if not stock_trades.empty:
                stock_trades = stock_trades.copy()
                stock_trades.insert(0, 'Ticker', symbol)
                all_trades.append(stock_trades)
            progress.progress(position / len(nifty50))

        status.empty()
        summary_df = pd.DataFrame(summaries).sort_values(
            ['Profitable', 'Total P/L', 'Win Rate %', 'Trades'],
            ascending=[False, False, False, False]
        )
        trades_all_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()

        profitable_count = int(summary_df['Profitable'].sum())
        total_pl = float(summary_df['Total P/L'].sum())
        total_trades = int(summary_df['Trades'].sum())
        col1, col2, col3, col4 = st.columns(4)
        col1.metric('Stocks analyzed', len(summary_df))
        col2.metric('Profitable stocks', profitable_count)
        col3.metric('Total trades', total_trades)
        col4.metric('Combined P/L', format_money(total_pl))

        st.markdown('**Most profitable stocks matching the rule set**')
        st.dataframe(format_summary(summary_df.head(15)), use_container_width=True)

        st.markdown('**All-stock profitability summary**')
        st.dataframe(format_summary(summary_df), use_container_width=True)

        st.markdown('**Detailed trades across NIFTY 50**')
        if trades_all_df.empty:
            st.info('No trades generated across the selected NIFTY 50 universe.')
        else:
            st.dataframe(format_trades(trades_all_df), use_container_width=True)

        st.markdown('**Interpretation**')
        st.write(
            'The top stocks are the ones that best adhered to this exact rule set over the selected daily time range: '
            'they generated completed trades, ended profitable, and ranked highest by total P/L with win rate as a secondary signal.'
        )
        st.stop()

    with st.spinner('Downloading data and computing Supertrend...'):
        df_st, trades_df, _ = run_backtest(ticker, start, end, period, multiplier, capital)
        if df_st.empty:
            st.error('No data downloaded for that ticker and date range.')
            st.stop()

    # Chart
    st.subheader(f'Price chart for {ticker} with Supertrend')
    fig = go.Figure()
    open_s = _plot_series(df_st, 'Open')
    high_s = _plot_series(df_st, 'High')
    low_s = _plot_series(df_st, 'Low')
    close_s = _plot_series(df_st, 'Close')
    fig.add_trace(go.Candlestick(x=df_st.index,
                                 open=open_s, high=high_s, low=low_s, close=close_s,
                                 name='Price'))
    fig.add_trace(go.Scatter(x=df_st.index, y=df_st['Supertrend'], line=dict(color='orange', width=1.5), name='Supertrend'))

    dir_s = df_st['Direction']
    if isinstance(dir_s, pd.DataFrame):
        dir_s = dir_s.iloc[:, 0]
    buy_signal_mask = (dir_s == 1) & (dir_s.shift(1) != 1)
    sell_signal_mask = (dir_s == -1) & (dir_s.shift(1) != -1)
    buy_signal_mask.iloc[0] = False
    sell_signal_mask.iloc[0] = False
    buy_signal_x = df_st.index[buy_signal_mask]
    sell_signal_x = df_st.index[sell_signal_mask]
    buy_signal_y = df_st.loc[buy_signal_mask, 'Supertrend']
    sell_signal_y = df_st.loc[sell_signal_mask, 'Supertrend']

    if len(buy_signal_x) > 0:
        fig.add_trace(go.Scatter(
            x=buy_signal_x,
            y=buy_signal_y,
            mode='markers',
            marker=dict(symbol='arrow-up', color='#7ddc6f', size=18, line=dict(color='#102b0d', width=2)),
            name='Supertrend Buy Signal',
            hovertemplate='Buy signal<br>%{x}<br>Supertrend: %{y:.2f}<extra></extra>'
        ))
    if len(sell_signal_x) > 0:
        fig.add_trace(go.Scatter(
            x=sell_signal_x,
            y=sell_signal_y,
            mode='markers',
            marker=dict(symbol='arrow-down', color='#ff6333', size=18, line=dict(color='#5c170b', width=2)),
            name='Supertrend Sell Signal',
            hovertemplate='Sell signal<br>%{x}<br>Supertrend: %{y:.2f}<extra></extra>'
        ))

    # Add entry/exit markers (map trade dates to nearest available index)
    if not trades_df.empty:
        entries = trades_df.dropna(subset=['Entry Date'])
        exits = trades_df.dropna(subset=['Exit Date'])

        def map_trades_to_xy(trades, date_col, price_col):
            t_stamps = [pd.to_datetime(d) for d in trades[date_col]]
            idxs = df_st.index.get_indexer(t_stamps, method='nearest')
            xs = []
            ys = []
            prices = trades[price_col].tolist()
            for i, idx in enumerate(idxs):
                if idx == -1:
                    continue
                xs.append(df_st.index[idx])
                ys.append(float(prices[i]))
            return xs, ys

        entry_x, entry_y = map_trades_to_xy(entries, 'Entry Date', 'Entry Price')
        exit_x, exit_y = map_trades_to_xy(exits, 'Exit Date', 'Exit Price')

        if entry_x and entry_y:
            fig.add_trace(go.Scatter(
                x=entry_x,
                y=entry_y,
                mode='markers+text',
                marker=dict(symbol='circle', color='#00b050', size=15, line=dict(color='white', width=2)),
                text=['B'] * len(entry_x),
                textfont=dict(color='white', size=10),
                textposition='middle center',
                name='Executed Buy',
                hovertemplate='Executed buy<br>%{x}<br>Price: %{y:.2f}<extra></extra>'
            ))
        if exit_x and exit_y:
            fig.add_trace(go.Scatter(
                x=exit_x,
                y=exit_y,
                mode='markers+text',
                marker=dict(symbol='circle', color='#e60000', size=15, line=dict(color='white', width=2)),
                text=['S'] * len(exit_x),
                textfont=dict(color='white', size=10),
                textposition='middle center',
                name='Executed Sell',
                hovertemplate='Executed sell<br>%{x}<br>Price: %{y:.2f}<extra></extra>'
            ))

    fig.update_layout(xaxis_rangeslider_visible=False, height=600)
    st.plotly_chart(fig, use_container_width=True)

    # Trades table and stats
    st.subheader('Trades')
    if trades_df.empty:
        st.info('No trades generated for the selected parameters and timeframe.')
    else:
        st.dataframe(format_trades(trades_df), use_container_width=True)

        total_pl = trades_df['P/L'].sum()
        total_pct = (trades_df['P/L'].sum() / (capital * len(trades_df))) * 100 if len(trades_df) > 0 else 0
        win_trades = trades_df[trades_df['P/L'] > 0].shape[0]
        loss_trades = trades_df[trades_df['P/L'] <= 0].shape[0]

        st.markdown('**Summary**')
        col1, col2, col3, col4 = st.columns(4)
        col1.metric('Trades', len(trades_df))
        col2.metric('Total P/L (INR)', format_money(total_pl))
        col3.metric('Win / Loss', f"{win_trades} / {loss_trades}")
        col4.metric('Total return on deployed trade capital', f"{total_pct:.2f}%")

        st.markdown('**Notes**')
        st.write('- Detects Supertrend flips on daily candles and enters/exits at the next trading day open.')
        st.write('- Shares per trade = floor(capital / entry price).')

else:
    st.info('Adjust parameters in the sidebar and click "Run Backtest".')
