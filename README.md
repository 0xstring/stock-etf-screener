# Stock & ETF Screener (Streamlit)

A web-based screener that pulls data from Yahoo Finance (via `yfinance`) and computes both **fundamental** and **price-based** features.  
Includes momentum, volatility, RSI, MACD, Bollinger width, ATR, Sharpe, MA200 gap, and leverage ratios (Debt/Equity, Debt/EBITDA, Interest coverage).

## Features
- Preset universes: **S&P 500**, **NASDAQ-100**, **S&P/TSX 60**, or custom tickers
- Filters: market cap, P/E, dividend yield, 1Y/3Y returns
- Price-based signals: 3M/6M/12M momentum, vol (20/60d, annualized), RSI-14, MACD, Bollinger width, ATR-14 (%), Sharpe (1y), 200d MA gap
- Leverage ratios (best-effort from Yahoo statements): Debt/Equity, Debt/EBITDA, Interest coverage
- CSV download of the results

## Quick Start
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run screener.py --server.address=0.0.0.0 --server.port=8502

Open http://<your-vps-ip>:8502 in your browser.

Notes

Wikipedia ticker lists are fetched with a browser-like User-Agent to avoid 403s and cached with Streamlit. Fallback lists are used if fetching fails.

Yahoo fundamentals can be sparse for some tickers; missing fields are left blank.

Want sentiment? Add a sentiment_score using VADER/FinBERT on recent headlines and join to the table.

License

MIT
EOF
