# Structure:
#   1. Returns Calculation       compute_returns()
#   2. Residual Diagnostics      check_residuals()
#   3. GARCH(1,1) Quick Fit      fit_garch_11()
#   4. BIC Grid Search           grid_search_garch()
#   5. GARCH Order Selection     select_garch_order()
#   6. Volatility Signal         get_volatility_signal()
#
# Input:
#   daily_prices : DataFrame (from data.py)
#
# Output:
#   get_volatility_signal() → dict

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════
# 1. Returns Calculation
# ════════════════════════════════════════════

def compute_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns and remove outliers (±5 sigma)
    Log differencing transforms non-stationary price series
    into stationary return series (random walk → white noise)
    log(P_t / P_{t-1}) = log(P_t) - log(P_{t-1})
    Multiplied by 100 for arch library compatibility
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    mean, std = returns.mean(), returns.std()
    returns = returns[np.abs(returns - mean) < 5 * std]
    return returns * 100

def check_residuals(model_result) -> bool:
    """
    Ljung-Box test on squared standardized residuals
    Tests whether residuals are white noise (no autocorrelation)

    H0: No autocorrelation in residuals (white noise)
    H1: Autocorrelation exists

    Returns True if H0 is not rejected (p-value > 0.05)
    → Model is adequate
    """
    # Standardized residuals: residual / conditional std
    std_resid = model_result.std_resid.dropna()

    # Test on squared residuals to detect remaining ARCH effects
    lb_test = acorr_ljungbox(std_resid ** 2, lags = 10, return_df=True)

    # All p-values must exceed 0.05 to pass
    return bool((lb_test["lb_pvalue"] > 0.05).all())

# ════════════════════════════════════════════
# 3. GARCH(1,1) Quick Fit
# ════════════════════════════════════════════

def fit_garch_11(returns: pd.Series) -> tuple:
    """
    Fit GARCH(1,1) as a first quick attempt
    Returns (model_result, passed) tuple
    - model_result: fitted model or None if failed
    - passed: True if residual diagnostics passed
    """
    try: 
        model = arch_model(returns, 
                           vol = "GARCH",
                           p=1, 
                           q=1,
                           dist="normal")
        result = model.fit(disp="off")
        passed = check_residuals(result)
        return result, passed
    except Exception:
        return None, False

# ════════════════════════════════════════════
# 4. BIC Grid Search
# ════════════════════════════════════════════

def grid_search_garch(returns: pd.Series,
                      max_p: int = 3,
                      max_q: int =3) -> dict:
    """
    Search optimal GARCH(p,q) order by BIC
    Prefers models that pass residual diagnostics
    """
    results = []

    for p in range(1, max_p + 1):
        for q in range(1, max_q + 1):
            try:
                model = arch_model(returns,
                                   vol = "GARCH",
                                   p = p,
                                   q = q,
                                   dist="normal")
                result = model.fit(disp="off")
                results.append({
                    "p":           p,
                    "q":           q,
                    "BIC":         result.bic,
                    "AIC":         result.aic,  # Stored for reference only
                    "residual_test": check_residuals(result),
                    "result":      result
                })
            except Exception:
                continue
    
    if not results:
        return None
    
    df = pd.DataFrame([{k: v for k, v in r.items()
                       if k != "result"} for r in results])
    
    passed = df[df["residual_test"]]
    best_idx = (passed["BIC"].idxmin() if not passed.empty
                else df["BIC"].idxmin())
    return results[best_idx]

# ════════════════════════════════════════════
# 5. GARCH Order Selection
# ════════════════════════════════════════════

def select_garch_order(prices: pd.Series, ticker: str = "") -> dict:
    """
    Automatically select optimal GARCH(p,q) order

    Flow:
        1. Compute log returns
        2. Fit GARCH(1,1) → pass residual diagnostics → use it
        3. Fail → BIC grid search → select best (p,q)
        4. Grid search fails → fallback to GARCH(1,1)

    Returns:
        {
            "ticker"       : str,
            "p"            : int,
            "q"            : int,
            "BIC"          : float,
            "residual_test": bool,
            "cond_vol"     : pd.Series,
            "result"       : arch ModelResult
        }
    """
    returns = compute_returns(prices)

    # Minimum data requirement
    if len(returns) < 60:
        print(f"  [{ticker}] Insufficient data (n={len(returns)}), "
              f"forcing GARCH(1,1)")

    # Step 1: Try GARCH(1,1) first
    result_11, passed = fit_garch_11(returns)

    if result_11 is not None and passed:
        print(f"  [{ticker}] GARCH(1,1) passed residual diagnostics")
        return {
            "ticker":        ticker,
            "p":             1,
            "q":             1,
            "BIC":           result_11.bic,
            "residual_test": True,
            "cond_vol":      result_11.conditional_volatility,
            "result":        result_11
        }

    # Step 2: Grid search if GARCH(1,1) fails
    print(f"  [{ticker}] GARCH(1,1) failed → starting BIC grid search")
    best = grid_search_garch(returns)

    if best is None:
        # Step 3: Fallback to GARCH(1,1)
        print(f"  [{ticker}] Grid search failed → fallback to GARCH(1,1)")
        return {
            "ticker":        ticker,
            "p":             1,
            "q":             1,
            "BIC":           result_11.bic if result_11 else None,
            "residual_test": False,
            "cond_vol":      result_11.conditional_volatility if result_11 else None,
            "result":        result_11
        }

    print(f"  [{ticker}] Best GARCH({best['p']},{best['q']}) "
          f"selected (BIC={best['BIC']:.1f}, "
          f"residual_test={best['residual_test']})")

    return {
        "ticker":        ticker,
        "p":             best["p"],
        "q":             best["q"],
        "BIC":           best["BIC"],
        "residual_test": best["residual_test"],
        "cond_vol":      best["result"].conditional_volatility,
        "result":        best["result"]
    }

# ════════════════════════════════════════════
# 6. Volatility Signal
# ════════════════════════════════════════════

def get_volatility_signal(prices: pd.Series, ticker: str = "") -> dict:
    """
    Extract volatility signals for screener

    Returns:
        {
            "ticker"       : str,
            "current_vol"  : float,  # Latest conditional volatility
            "vol_expanding": bool,   # True if vol > prev_vol * 1.2
            "vol_regime"   : str,    # "low" / "medium" / "high"
            "position_scale: float,  # Position sizing scale (0.5 ~ 1.0)
        }
    """
    garch_info = select_garch_order(prices, ticker)
    cond_vol   = garch_info["cond_vol"]

    # Fallback if conditional volatility is unavailable
    if cond_vol is None or len(cond_vol) < 10:
        return {
            "ticker":        ticker,
            "current_vol":   None,
            "vol_expanding": False,
            "vol_regime":    "unknown",
            "position_scale": 0.5
        }

    current_vol = cond_vol.iloc[-1]   # Latest volatility
    prev_vol    = cond_vol.iloc[-2]   # Previous volatility
    mean_vol    = cond_vol.mean()     # Historical mean volatility
    std_vol     = cond_vol.std()      # Historical std of volatility

    # Vol expanding: current > previous by 20%
    # Used as entry timing signal (breakout confirmation)
    vol_expanding = bool(current_vol > prev_vol * 1.2)

    # Volatility regime classification
    if current_vol < mean_vol - 0.5 * std_vol:
        regime         = "low"
        position_scale = 1.0   # Low vol → full position
    elif current_vol > mean_vol + 0.5 * std_vol:
        regime         = "high"
        position_scale = 0.5   # High vol → half position
    else:
        regime         = "medium"
        position_scale = 0.75  # Medium vol → 75% position

    return {
        "ticker":        ticker,
        "current_vol":   round(current_vol, 4),
        "vol_expanding": vol_expanding,
        "vol_regime":    regime,
        "position_scale": position_scale
    }