#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore")

import io
import time
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import requests

# ===============================
# Page config
# ===============================
st.set_page_config(page_title="Stock & ETF Screener – by Shahab Behzadi",
                   layout="wide",
                   initial_sidebar_state="expanded")
st.title("📈 Stock & ETF Screener")
st.caption("Yahoo Finance data via yfinance. Choose a universe or paste tickers, set filters, add features, and download results.")

# ===============================
# Helpers (timezone + math)
# ===============================
def make_tz_naive(series: pd.Series) -> pd.Series:
    if isinstance(series.index, pd.DatetimeIndex) and series.index.tz is not None:
        series = series.copy()
        series.index = series.index.tz_localize(None)
    return series

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / (loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger_width(series: pd.Series, window: int = 20) -> pd.Series:
    ma = series.rolling(window).mean()
    sd = series.rolling(window).std()
    upper = ma + 2 * sd
    lower = ma - 2 * sd
    width = (upper - lower) / ma
    return width

def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(window).mean()

def total_return(series: pd.Series, days: int) -> Optional[float]:
    if series is None or series.empty or len(series) < 10:
        return None
    series = make_tz_naive(series)
    if series.index[-1] - series.index[0] < pd.Timedelta(days=days-7):
        return None
    end = series.iloc[-1]
    target_date = series.index[-1] - pd.Timedelta(days=days)
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    start = series.iloc[idx]
    if start <= 0:
        return None
    return float(end / start - 1.0)

def parse_ticker_list(s: str) -> List[str]:
    return [t.strip().upper() for t in s.split(",") if t.strip()]

# ===============================
# Universe loaders (requests + UA) with cache & fallbacks
# ===============================
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

@st.cache_data(ttl=60*60)
def _fetch_html_tables(url: str) -> list[pd.DataFrame]:
    r = requests.get(url, headers=UA, timeout=15)
    r.raise_for_status()
    return pd.read_html(r.text)

@st.cache_data(ttl=60*60)
def load_sp500() -> List[str]:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        tables = _fetch_html_tables(url)
        df = tables[0]
        syms = (
            df["Symbol"]
            .astype(str)
            .str.replace(".", "-", regex=False)
            .str.strip()
            .unique()
            .tolist()
        )
        return sorted(syms)
    except Exception as e:
        st.warning(f"S&P 500 fetch failed ({e}). Using a small fallback list.")
        return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "JPM", "V", "XOM"]

@st.cache_data(ttl=60*60)
def load_nasdaq100() -> List[str]:
    url = "https://en.wikipedia.org/wiki/NASDAQ-100"
    try:
        tables = _fetch_html_tables(url)
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("ticker" in c or "symbol" in c for c in cols):
                df = t
                break
        if df is None:
            raise RuntimeError("No ticker/symbol column found.")
        col = [c for c in df.columns if str(c).lower() in ("ticker", "symbol")][0]
        syms = (
            df[col]
            .astype(str)
            .str.replace(".", "-", regex=False)
            .str.strip()
            .unique()
            .tolist()
        )
        return sorted(syms)
    except Exception as e:
        st.warning(f"NASDQ-100 fetch failed ({e}). Using a small fallback list.")
        return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "COST", "PEP"]

@st.cache_data(ttl=60*60)
def load_tsx60() -> List[str]:
    url = "https://en.wikipedia.org/wiki/S%26P/TSX_60"
    try:
        tables = _fetch_html_tables(url)
        df = tables[1] if len(tables) > 1 else tables[0]
        syms = (
            df["Symbol"]
            .astype(str)
            .str.replace(".", "-", regex=False)
            .str.strip()
        )
        if not syms.str.endswith(".TO").any():
            syms = syms + ".TO"
        return sorted(syms.unique().tolist())
    except Exception as e:
        st.warning(f"TSX 60 fetch failed ({e}). Using a small fallback list.")
        return ["RY.TO", "TD.TO", "ENB.TO", "BNS.TO", "CNQ.TO", "BMO.TO", "BCE.TO", "SU.TO", "TRP.TO", "CP.TO"]

# ===============================
# Core fetch (cached)
# ===============================
@st.cache_data(ttl=60*30, show_spinner=True)
def fetch_metrics(
    ticker: str,
    etf_mode: bool,
    want_price_features: bool,
    want_leverage: bool,
    history_years: int = 5
) -> Dict:
    t = yf.Ticker(ticker)

    # fast_info for speed
    fast = {}
    try:
        fast = t.fast_info or {}
    except Exception:
        pass

    price = fast.get("last_price")
    if price is None:
        try:
            price = float(t.history(period="5d", auto_adjust=True)["Close"].dropna().iloc[-1])
        except Exception:
            price = np.nan

    info = {}
    try:
        info = t.get_info() or {}
    except Exception:
        try:
            info = t.info or {}
        except Exception:
            info = {}

    # History (adj) for features
    hist = pd.DataFrame()
    try:
        hist = t.history(period=f"{365*history_years}d", auto_adjust=True)
    except Exception:
        pass

    closes = hist["Close"].dropna() if "Close" in hist else pd.Series(dtype=float)
    highs  = hist["High"].dropna()  if "High" in hist else pd.Series(dtype=float)
    lows   = hist["Low"].dropna()   if "Low" in hist else pd.Series(dtype=float)
    if not closes.empty:
        closes = make_tz_naive(closes)
    if not highs.empty:
        highs = make_tz_naive(highs)
    if not lows.empty:
        lows = make_tz_naive(lows)

    # Basic fundamentals
    mcap = fast.get("market_cap") or info.get("marketCap")
    pe = fast.get("trailing_pe") or info.get("trailingPE")
    fpe = fast.get("forward_pe") or info.get("forwardPE")
    pb = info.get("priceToBook")
    ps = info.get("priceToSalesTrailing12Months")

    # Dividend yield (TTM)
    div_yield = None
    try:
        div = t.dividends
        if div is not None and not div.empty and isinstance(price, (float, int)) and price > 0:
            div = make_tz_naive(div)
            cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.DateOffset(years=1)
            last12 = div[div.index >= cutoff]
            if last12.empty:
                last12 = div.tail(4)
            total = float(last12.sum())
            if total > 0:
                div_yield = total / float(price)
    except Exception:
        pass

    # Returns
    ret_1y = total_return(closes, 365) or 0.0
    ret_3y = total_return(closes, 365*3)
    ret_ytd = None
    if not closes.empty:
        year = closes.index[-1].year
        jan1 = pd.Timestamp(f"{year}-01-01")
        ytd_slice = closes[closes.index >= jan1]
        if not ytd_slice.empty:
            ytd_start = ytd_slice.iloc[0]
            if ytd_start > 0:
                ret_ytd = float(closes.iloc[-1] / ytd_start - 1.0)

    # ETF extras
    expense = info.get("annualReportExpenseRatio") if etf_mode else None
    category = info.get("category") if etf_mode else None

    out = {
        "ticker": ticker,
        "price": price,
        "market_cap": mcap,
        "trailing_pe": pe,
        "forward_pe": fpe,
        "price_to_book": pb,
        "price_to_sales": ps,
        "div_yield_ttm": div_yield,
        "ret_ytd": ret_ytd,
        "ret_1y": ret_1y,
        "ret_3y": ret_3y,
        "expense_ratio": expense,
        "category": category,
    }

    # ---- Price-based features
    if want_price_features and not closes.empty:
        # Momentum
        ret_3m = total_return(closes, 63)
        ret_6m = total_return(closes, 126)
        ret_12m = total_return(closes, 252)

        # Vol (ann.) based on daily returns
        daily = closes.pct_change().dropna()
        vol_20 = daily.rolling(20).std().iloc[-1] * np.sqrt(252) if len(daily) >= 20 else np.nan
        vol_60 = daily.rolling(60).std().iloc[-1] * np.sqrt(252) if len(daily) >= 60 else np.nan

        # RSI-14
        rsi_series = rsi(closes, 14)
        rsi_14 = float(rsi_series.iloc[-1]) if len(rsi_series.dropna()) else np.nan

        # MACD (12/26/9)
        macd_line, signal_line, macd_hist = macd(closes)
        macd_last = float(macd_line.iloc[-1]) if len(macd_line.dropna()) else np.nan
        macd_signal_last = float(signal_line.iloc[-1]) if len(signal_line.dropna()) else np.nan
        macd_hist_last = float(macd_hist.iloc[-1]) if len(macd_hist.dropna()) else np.nan

        # Bollinger width (20)
        bbw_series = bollinger_width(closes, 20)
        bb_width = float(bbw_series.iloc[-1]) if len(bbw_series.dropna()) else np.nan

        # ATR-14 (% of price)
        atr_series = atr(highs, lows, closes, 14) if not highs.empty and not lows.empty else pd.Series(dtype=float)
        atr_pct = float((atr_series.iloc[-1] / closes.iloc[-1])) if len(atr_series.dropna()) else np.nan

        # Sharpe (1y) simple
        sharpe = np.nan
        if len(daily) >= 252:
            mu = daily.tail(252).mean() * 252
            sig = daily.tail(252).std() * np.sqrt(252)
            sharpe = float(mu / sig) if sig and sig != 0 else np.nan

        # MA200 gap
        ma200 = closes.rolling(200).mean()
        ma200_gap = float(closes.iloc[-1] / ma200.iloc[-1] - 1.0) if len(ma200.dropna()) else np.nan

        out.update({
            "mom_3m": ret_3m,
            "mom_6m": ret_6m,
            "mom_12m": ret_12m,
            "vol_20d_ann": vol_20,
            "vol_60d_ann": vol_60,
            "rsi_14": rsi_14,
            "macd": macd_last,
            "macd_signal": macd_signal_last,
            "macd_hist": macd_hist_last,
            "bb_width_20": bb_width,
            "atr14_pct": atr_pct,
            "sharpe_1y": sharpe,
            "ma200_gap": ma200_gap,
        })

    # ---- Leverage ratios
    if want_leverage:
        bs_annual = t.balance_sheet or pd.DataFrame()
        is_annual = t.income_stmt or pd.DataFrame()

        def last(df, key_list):
            for key in key_list:
                try:
                    val = float(df.loc[key].dropna().iloc[0])
                    if np.isfinite(val):
                        return val
                except Exception:
                    continue
            return np.nan

        total_debt = last(bs_annual, ["Total Debt", "Total Debt Net"])
        total_equity = last(bs_annual, ["Stockholders Equity", "Total Stockholder Equity", "Total Equity Gross Minority Interest"])
        ebitda = last(is_annual, ["EBITDA"])
        ebit = last(is_annual, ["EBIT", "Operating Income"])
        interest_expense = last(is_annual, ["Interest Expense", "Interest Expense Non Operating"])

        debt_to_equity = (total_debt / total_equity) if np.isfinite(total_debt) and np.isfinite(total_equity) and total_equity != 0 else np.nan
        debt_to_ebitda = (total_debt / ebitda) if np.isfinite(total_debt) and np.isfinite(ebitda) and ebitda != 0 else np.nan
        interest_coverage = (ebit / abs(interest_expense)) if np.isfinite(ebit) and np.isfinite(interest_expense) and interest_expense != 0 else np.nan

        out.update({
            "debt_to_equity": debt_to_equity,
            "debt_to_ebitda": debt_to_ebitda,
            "interest_coverage": interest_coverage,
        })

    return out

def format_table(df: pd.DataFrame, etf_mode: bool, include_price_feats: bool, include_leverage: bool) -> pd.DataFrame:
    out = df.copy()

    if "market_cap" in out.columns:
        out["market_cap"] = out["market_cap"].apply(lambda x: "" if pd.isna(x) else f"{x/1e9:.2f}B")

    pct_cols = [
        "div_yield_ttm", "ret_ytd", "ret_1y", "ret_3y",
        "mom_3m", "mom_6m", "mom_12m", "bb_width_20", "atr14_pct", "ma200_gap"
    ]
    for c in pct_cols:
        if c in out.columns:
            out[c] = out[c].apply(lambda v: "" if pd.isna(v) else f"{float(v)*100:.2f}%")

    for c in ["trailing_pe", "forward_pe", "price_to_book", "price_to_sales",
              "vol_20d_ann", "vol_60d_ann", "rsi_14", "macd", "macd_signal", "macd_hist", "sharpe_1y",
              "debt_to_equity", "debt_to_ebitda", "interest_coverage"]:
        if c in out.columns:
            out[c] = out[c].apply(lambda v: "" if pd.isna(v) else round(float(v), 3))

    cols = [
        "ticker", "price", "market_cap", "trailing_pe", "forward_pe",
        "price_to_book", "price_to_sales", "div_yield_ttm",
        "ret_ytd", "ret_1y", "ret_3y"
    ]
    if include_price_feats:
        cols += [
            "mom_3m", "mom_6m", "mom_12m", "vol_20d_ann", "vol_60d_ann",
            "rsi_14", "macd", "macd_signal", "macd_hist", "bb_width_20",
            "atr14_pct", "sharpe_1y", "ma200_gap"
        ]
    if include_leverage:
        cols += ["debt_to_equity", "debt_to_ebitda", "interest_coverage"]
    if etf_mode:
        cols += ["expense_ratio", "category"]

    return out[[c for c in cols if c in out.columns]]

def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()

# ===============================
# Sidebar controls
# ===============================
with st.sidebar:
    st.header("⚙️ Screener Settings")

    universe_choice = st.selectbox("Universe", ["S&P 500", "NASDAQ-100", "S&P/TSX 60", "Custom tickers"])
    custom = ""
    if universe_choice == "Custom tickers":
        custom = st.text_input("Tickers (comma-separated, e.g., AAPL,MSFT,NVDA,GLD,SPY)", value="AAPL,MSFT,NVDA,GLD,SPY")

    etf_mode = st.checkbox("ETF mode (show expense ratio/category if available)", value=False)

    st.markdown("### Filters")
    min_mcap = st.number_input("Min Market Cap (e.g., 5e9)", min_value=0.0, value=0.0, step=1e9, format="%.0f")
    max_mcap = st.number_input("Max Market Cap (0 = no max)", min_value=0.0, value=0.0, step=1e9, format="%.0f")
    max_pe = st.number_input("Max Trailing P/E (0 = none)", min_value=0.0, value=0.0, step=1.0)
    min_div = st.number_input("Min Dividend Yield (as decimal)", min_value=0.0, value=0.0, step=0.005, help="0.02 = 2%")
    min_ret_1y = st.number_input("Min 1Y Return (as decimal)", min_value=-1.0, value=0.0, step=0.05)
    min_ret_3y = st.number_input("Min 3Y Return (as decimal)", min_value=-1.0, value=0.0, step=0.05)

    st.markdown("### Add Columns")
    want_price_features = st.checkbox("Price-based features (momentum, RSI, MACD, vol, ATR, etc.)", value=True)
    want_leverage = st.checkbox("Leverage ratios (Debt/Equity, Debt/EBITDA, Interest coverage)", value=True)

    sort_choice = st.selectbox("Sort by", ["1Y return", "Value (low P/E, low P/B)", "Income (high yield)", "Momentum (1Y then 3Y)"])
    top_n = st.number_input("Show top N (0 = all)", min_value=0, value=50, step=10)

    run_btn = st.button("Run Screen", type="primary")

# ===============================
# Build universe
# ===============================
if universe_choice == "S&P 500":
    universe = load_sp500()
elif universe_choice == "NASDAQ-100":
    universe = load_nasdaq100()
elif universe_choice == "S&P/TSX 60":
    universe = load_tsx60()
else:
    universe = parse_ticker_list(custom)

st.write(f"**Universe size:** {len(universe)}")

# ===============================
# Run screen
# ===============================
if run_btn:
    if len(universe) == 0:
        st.error("Universe is empty. Add tickers or choose a preset.")
        st.stop()

    rows = []
    progress = st.progress(0)
    for i, tk in enumerate(universe, 1):
        try:
            rows.append(fetch_metrics(tk, etf_mode, want_price_features, want_leverage))
        except Exception as e:
            st.write(f"⚠️ {tk}: {e}")
        if i % 25 == 0:
            time.sleep(0.3)  # be gentle to Yahoo
        progress.progress(int(i / max(1, len(universe)) * 100))
    progress.empty()

    df = pd.DataFrame(rows)
    if df.empty:
        st.warning("No data returned for the selected universe.")
        st.stop()

    # Apply filters
    q = pd.Series([True] * len(df))
    if min_mcap > 0:
        q &= df["market_cap"].fillna(0) >= float(min_mcap)
    if max_mcap > 0:
        q &= df["market_cap"].fillna(0) <= float(max_mcap)
    if max_pe > 0:
        q &= (df["trailing_pe"] <= float(max_pe)) | df["trailing_pe"].isna()
    if min_div > 0:
        q &= df["div_yield_ttm"].fillna(0) >= float(min_div)
    if min_ret_1y != 0:
        q &= df["ret_1y"].fillna(-1) >= float(min_ret_1y)
    if min_ret_3y != 0:
        q &= df["ret_3y"].fillna(-1) >= float(min_ret_3y)

    df = df[q].copy()

    # Sorting
    if sort_choice == "Value (low P/E, low P/B)":
        sort_cols = [("trailing_pe", True), ("price_to_book", True)]
    elif sort_choice == "Income (high yield)":
        sort_cols = [("div_yield_ttm", False)]
    elif sort_choice == "Momentum (1Y then 3Y)":
        sort_cols = [("ret_1y", False), ("ret_3y", False)]
    else:  # "1Y return"
        sort_cols = [("ret_1y", False)]

    for col, asc in reversed(sort_cols):
        if col in df.columns:
            df.sort_values(by=col, ascending=asc, inplace=True, kind="mergesort")

    if top_n and top_n > 0:
        df = df.head(int(top_n))

    # Display
    st.subheader("Results")
    st.dataframe(
        format_table(df, etf_mode, want_price_features, want_leverage),
        use_container_width=True,
        height=520
    )

    # Download CSV (raw values)
    st.download_button(
        label="⬇️ Download CSV (raw values)",
        data=to_csv_bytes(df),
        file_name="screener_results.csv",
        mime="text/csv"
    )

    st.success(f"Done. Returned {len(df)} results.")
else:
    st.info("Set your filters and click **Run Screen**.")

