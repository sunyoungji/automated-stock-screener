# Structure:
#   1. Universe Collection       get_all_tickers()
#   2. Price Data Collection     fetch_daily_prices(), fetch_weekly_prices()
#   3. Fundamental Collection    fetch_fundamentals()
#   4. Macro Collection (FRED)   fetch_macro(), get_latest_macro()
#   5. Liquidity Filter          filter_by_liquidity()
#   6. Main Data Loader          load_all_data()
#
# Output:
#   daily_prices  : DataFrame
#   weekly_prices : DataFrame
#   fundamentals  : DataFrame
#   macro         : DataFrame
#   valid_tickers : list

import pandas as pd
import numpy as np
import yfinance as yf
import time
import warnings
from pytickersymbols import PyTickerSymbols

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════
# 1. Universe Collection
# ════════════════════════════════════════════

EXCLUDED_INDICES = [
    "NIKKEI 225",
    "DOW JONES",
    "EURO STOXX 50",
    "S&P 500",
    "NASDAQ 100",
]

LIMITED_INDICES = {
    "S&P 600": 100,
}
 
def get_all_tickers() -> list:
    """
    Fetch all tickers from pytickersymbols
    Excludes specified indices
    Limits specified indices to top N
    Deduplication applied
    """
    try:
        from pytickersymbols import PyTickerSymbols
        pts = PyTickerSymbols()

        active_indices = [i for i in pts.get_all_indices()
                          if i not in EXCLUDED_INDICES]

        print("Building universe...")
        tickers = []

        for index in active_indices:
            try:
                stocks = pts.get_stocks_by_index(index)
                index_tickers = []

                for stock in stocks:
                    for symbol in stock.get("symbols", []):
                        ticker = symbol.get("yahoo", None)
                        if ticker:
                            index_tickers.append(ticker)
                            break

                # Limit to top N if specified, otherwise use all
                index_tickers = index_tickers[:LIMITED_INDICES.get(index, len(index_tickers))]

                tickers.extend(index_tickers)
                print(f"  {index}: {len(index_tickers)} tickers")

            except Exception as e:
                print(f"  {index} failed: {e}")

        tickers = list(set(tickers))
        print(f"\nTotal universe: {len(tickers)} tickers")
        return tickers

    except ImportError:
        print("pytickersymbols not installed")
        print("Run: pip install pytickersymbols")
        return []
    
# ════════════════════════════════════════════
# 2. Price Data Collection
# ════════════════════════════════════════════

def fetch_prices(tickers: list, period: str = "2y",
                 interval: str = "1d") -> pd.DataFrame:
    """
    Fetch daily or weekly closing prices via yfinance
    - period:   "1y", "2y", "5y"
    - interval: "1d" (daily), "1wk" (weekly)
    """
    print(f"Fetching prices... ({len(tickers)} tickers, "
          f"period={period}, interval={interval})")
    
    data = yf.download(
        tickers,
        period=period,
        interval=interval,
        auto_adjust=True, # Adjust for dividends and splits
        progress=False
    )["Close"]

    # Handle single ticker case (Series -> DataFrame)
    if isinstance(data, pd.Series):
        data = data.to_frame()

    # Forward fill missing values
    # Keep only tickers with at least 70% valid data
    data = data.ffill().dropna(
        axis=1, thresh=int(len(data) * 0.7)
    )

    print(f" -> Valid tickers: {data.shape[1]} / "
          f" Trading days: {data.shape[0]}")
    return data

def fetch_daily_prices(tickers: list) -> pd.DataFrame:
    """
    Fetch 2-year daily prices for GARCH and factor calculation
    """
    return fetch_prices(tickers, period="2y", interval="1d")

def fetch_weekly_prices(tickers: list) -> pd.DataFrame:
    """
    Fetch 2-year weekly prices for moving averages and technical signals
    """
    return fetch_prices(tickers, period="2y", interval="1wk")

# ════════════════════════════════════════════
# 3. Fundamental Data Collection
# ════════════════════════════════════════════

def fetch_fundamentals(tickers: list) -> pd.DataFrame:
    """
    Fetch fundamental data via yfinance
    - PE ratio, PB ratio, ROE, debt-to-equity, market cap
    - Skips failed tickers and continues
    """
    print(f"Fetching fundamentals... ({len(tickers)} tickers)")
    records = []
 
    for i, ticker in enumerate(tickers):
        # Progress log every 50 tickers
        if i % 50 == 0:
            print(f"  Progress: {i}/{len(tickers)}")
        try:
            info = yf.Ticker(ticker).info
            records.append({
                "ticker":         ticker,
                "market_cap":     info.get("marketCap",        np.nan),
                "pe_ratio":       info.get("trailingPE",       np.nan),
                "pb_ratio":       info.get("priceToBook",      np.nan),
                "roe":            info.get("returnOnEquity",   np.nan),
                "debt_to_equity": info.get("debtToEquity",     np.nan),
                "revenue_growth": info.get("revenueGrowth",    np.nan),
            })
            time.sleep(0.1)  # Avoid API rate limit
        except Exception as e:
            print(f"  [{ticker}] failed: {e}")
            records.append({"ticker": ticker})
 
    df = pd.DataFrame(records).set_index("ticker")
    print(f"  → Fundamentals collected: {df.shape[0]} tickers")
    return df

# ════════════════════════════════════════════
# 4. Macro Data Collection (FRED)
# ════════════════════════════════════════════
 
FRED_SERIES = {
    "fed_rate":  "FEDFUNDS",            # US Federal Funds Rate
    "ecb_rate":  "ECBDFR",              # ECB Deposit Facility Rate
    "us_10y":    "DGS10",               # US 10-Year Treasury Yield
    "de_10y":    "IRLTLT01DEM156N",     # German 10-Year Bund Yield
    "eur_usd":   "DEXUSEU",             # EUR/USD Exchange Rate
    "gbp_usd":   "DEXUSUK",             # GBP/USD Exchange Rate
    "chf_usd":   "DEXSZUS",             # CHF/USD Exchange Rate
    "vix":       "VIXCLS",              # CBOE Volatility Index
    "us_cpi":    "CPIAUCSL",            # US Consumer Price Index
}

def fetch_single_fred(series_id: str, name: str,
                      start: str = "2020-01-01") -> pd.DataFrame:
    """
    Fetch a single FRED series via CSV download. No API key required.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, index_col=0, parse_dates=True)
    df.columns = [name]
    # Replace missing value markers with NaN
    df = df.replace(".", np.nan).astype(float)
    return df[df.index >= start]

def fetch_macro(start: str = "2020-01-01") -> pd.DataFrame:
    """
    Fetch all macro indicators from FRED
    Returns combined DataFrame with forward-filled missing values
    """
    print("Fetching macro data (FRED)...")
    dfs = []
 
    for name, series_id in FRED_SERIES.items(): # .items(): fetching the pairs of key and value
        try:
            df = fetch_single_fred(series_id, name, start)
            dfs.append(df)
            print(f"  [{name}] OK")
            time.sleep(0.2)  # Avoid rate limit
        except Exception as e:
            print(f"  [{name}] failed: {e}")
 
    if not dfs:
        print("  No macro data collected")
        return pd.DataFrame()
 
    macro = pd.concat(dfs, axis=1).ffill()
    print(f"  → Macro collected: {macro.shape[1]} series / "
          f"{macro.shape[0]} rows")
    return macro
 
 
def get_latest_macro(macro: pd.DataFrame) -> dict:
    """
    Extract latest macro values as dictionary for report and filters
    """
    if macro.empty:
        return {}
    latest = macro.iloc[-1].to_dict()
    return {k: round(v, 4) for k, v in latest.items()
            if not np.isnan(v)}

# ════════════════════════════════════════════
# 5. Liquidity Filter
# ════════════════════════════════════════════
 
def filter_by_liquidity(prices: pd.DataFrame,
                        fundamentals: pd.DataFrame,
                        min_cap_percentile: float = 0.1) -> list:
    """
    Remove illiquid tickers based on two criteria:
    1. Market cap below bottom 10% of universe
    2. Price volatility below bottom 5% (proxy for low trading activity)
    """
    print("Applying liquidity filter...")
    valid = set(prices.columns)

    # Filter 1: Market cap bottom 10%
    if "market_cap" in fundamentals.columns:
        cap = fundamentals["market_cap"].dropna()
        threshold = cap.quantile(min_cap_percentile)
        low_cap = set(cap[cap < threshold].index)
        valid -= low_cap
        print(f"  Market cap filter: removed {len(low_cap)} tickers")

    # Filter 2: Price volatility bottom 5%
    daily_std = prices[list(valid)].pct_change().std()
    low_vol = set(daily_std[daily_std < daily_std.quantile(0.05)].index)
    valid -= low_vol
    print(f"  Volatility filter: removed {len(low_vol)} tickers")
 
    print(f"  → Valid tickers after filter: {len(valid)}")
    return list(valid)

# ════════════════════════════════════════════
# 6. Currency Normalization
# ════════════════════════════════════════════
 
EUROPEAN_SUFFIXES = [
    ".DE", ".PA", ".AS", ".MI", ".MC",
    ".BR", ".IR", ".LS", ".ST", ".HE",
    ".CO", ".OL", ".SW", ".L"
]
 
 
def is_european(ticker: str) -> bool:
    """
    Check if ticker is European based on exchange suffix
    """
    return any(ticker.endswith(s) for s in EUROPEAN_SUFFIXES)
 
 
def is_gbp(ticker: str) -> bool:
    """
    London-listed tickers are priced in GBP
    """
    return ticker.endswith(".L")
 
 
def is_chf(ticker: str) -> bool:
    """
    Swiss tickers are priced in CHF
    """
    return ticker.endswith(".SW")
 
 
def normalize_to_eur(prices: pd.DataFrame,
                     macro: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize all prices to EUR for consistent factor calculation
    - USD tickers: divide by EUR/USD rate
    - GBP tickers: convert via GBP/USD ÷ EUR/USD
    - CHF tickers: convert via CHF/USD ÷ EUR/USD
    - EUR tickers: no change needed
    """
    if macro.empty or "eur_usd" not in macro.columns:
        print("  Warning: EUR/USD not available, skipping normalization")
        return prices
 
    print("Normalizing prices to EUR...")
    prices  = prices.copy()
    eur_usd = macro["eur_usd"].reindex(prices.index).ffill()
 
    # GBP/EUR = GBP/USD ÷ EUR/USD
    if "gbp_usd" in macro.columns:
        gbp_usd = macro["gbp_usd"].reindex(prices.index).ffill()
        gbp_eur = gbp_usd / eur_usd
    else:
        gbp_eur = None
        print("  Warning: GBP/USD not available, using fixed rate 1.17")
 
    # CHF/EUR = CHF/USD ÷ EUR/USD
    if "chf_usd" in macro.columns:
        chf_usd = macro["chf_usd"].reindex(prices.index).ffill()
        chf_eur = chf_usd / eur_usd
    else:
        chf_eur = None
        print("  Warning: CHF/USD not available, using fixed rate 1.02")
 
    for ticker in prices.columns:
        if is_gbp(ticker):
            # GBP → EUR
            prices[ticker] = prices[ticker] * (
                gbp_eur if gbp_eur is not None else 1.17
            )
        elif is_chf(ticker):
            # CHF → EUR
            prices[ticker] = prices[ticker] * (
                chf_eur if chf_eur is not None else 1.02
            )
        elif not is_european(ticker):
            # USD → EUR
            prices[ticker] = prices[ticker] / eur_usd
 
    print("  → Normalization complete")
    return prices

# ════════════════════════════════════════════
# 6. Main Data Loader
# ════════════════════════════════════════════

def load_all_data() -> dict:
    """
    Load all data in sequence and return as a single dictionary
 
    Returns:
        daily_prices:  Daily close prices
        weekly_prices: Weekly close prices
        fundamentals:  PE, PB, ROE, debt ratio, market cap
        macro:         Interest rates, FX, VIX, CPI
        valid_tickers: Tickers that passed liquidity filter
    """
    print("=" * 50)
    print("Starting data load")
    print("=" * 50)
    
    tickers = get_all_tickers()
    daily   = fetch_daily_prices(tickers)
    weekly  = fetch_weekly_prices(tickers)
    fundas  = fetch_fundamentals(tickers)
    macro   = fetch_macro()
    valid   = filter_by_liquidity(daily, fundas)

    print("=" * 50)
    print("Data load complete")
    print(f"  Daily prices:  {daily[valid].shape}")
    print(f"  Weekly prices: {weekly[[t for t in valid if t in weekly.columns]].shape}")
    print(f"  Fundamentals:  {fundas.shape}")
    print(f"  Macro series:  {macro.shape[1]}")
    print(f"  Valid tickers: {len(valid)}")
    print("=" * 50)

    return {
        "daily_prices":  daily[valid],
        "weekly_prices": weekly[[t for t in valid if t in weekly.columns]],
        "fundamentals":  fundas.loc[fundas.index.isin(valid)],
        "macro":         macro,
        "valid_tickers": valid,
    }

