"""Round-1 causal classical forecasts, volatility estimates, and fold design."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from final_model import make_features, simple_returns

MARKETS = ("SPY", "XLK", "MSFT", "GOOG", "NVDA")
RESEARCH_GAP = 160
CANDIDATES = ("MA20", "historical_mean", "AR1", "AR5", "AR20", "ridge_local_1",
              "ridge_local_100", "ridge_market_1", "ridge_market_100",
              "pca_market_3_1", "pca_market_3_100", "pca_market_6_1", "pca_market_6_100", "ARMA11")


def aligned_returns(history: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Use the AAPL calendar and assignment returns; keep unavailable returns NaN."""
    dates = pd.DatetimeIndex(history["AAPL"].Dt)
    return pd.DataFrame({t: simple_returns(d.set_index("Dt").reindex(dates))
                         for t, d in history.items()}, index=dates)


def causal_pca(market: np.ndarray) -> np.ndarray:
    """Rolling PCA uses 120 strictly previous rows, updating every 20 rows.

    Fixed percent input units; sign continuity handles arbitrary eigenvector signs.
    Degenerate subspaces may still rotate: this is explicitly a practical limitation.
    No fitted transformation gets to see its current or any later feature row.
    """
    out = np.zeros((len(market), 6))
    previous = None
    for i in range(120, len(market)):
        if (i-120) % 20 == 0:
            past = market[i-120:i]
            mean = past.mean(axis=0)
            _, _, vt = np.linalg.svd(past-mean, full_matrices=False)
            components = vt[:6].copy()
            if previous is None:
                signs = np.sign(components[np.arange(6), np.abs(components).argmax(axis=1)])
            else:
                signs = np.sign(np.sum(components*previous, axis=1))
            components *= np.where(signs == 0, 1, signs)[:, None]
            previous = components.copy()
        out[i] = (market[i]-mean) @ components.T
    return out


def feature_bank(history: dict[str, pd.DataFrame]) -> dict:
    """Rows are target dates t; all inputs use information through t-1."""
    aapl = history["AAPL"].reset_index(drop=True)
    r = simple_returns(aapl)
    base = make_features(aapl, "regime").shift(1).fillna(0)
    lags = np.column_stack([r.shift(k).fillna(0).to_numpy()*100 for k in range(1, 21)])
    extra = base[["intraday_return_pct", "range_pct", "overnight_gap_pct",
                  "split_corrected_log_volume_change", "trailing_20d_vol_pct",
                  "trailing_20d_mean_pct"]].to_numpy()
    local = np.column_stack([lags, extra])
    rr = aligned_returns(history)
    market_columns, availability = [], []
    for t in MARKETS:
        s = rr[t] if t in rr else pd.Series(np.nan, index=rr.index)
        market_columns.extend([s.shift(1).fillna(0).to_numpy()*100,
                               s.shift(1).rolling(20).std(ddof=0).fillna(0).to_numpy()*100])
        availability.append(s.shift(1).notna().to_numpy(dtype=float))
    market_raw = np.column_stack(market_columns)
    pc = causal_pca(market_raw)
    return dict(dates=pd.DatetimeIndex(aapl.Dt), y=r.to_numpy(), local=local,
                market=np.column_stack([local, market_raw, *availability]),
                pca3=np.column_stack([local, pc[:, :3]]),
                pca6=np.column_stack([local, pc]), lags=lags,
                rolling_var=r.shift(1).rolling(20).var(ddof=0).to_numpy(),
                known_mean=r.shift(1).rolling(20).mean().to_numpy())


def folds(bank: dict) -> list[dict]:
    """Expanding fits and 160-row embargo; no random or backward folds."""
    dates = bank["dates"]
    result = []
    for first, last in [(2012, 2014), (2015, 2017), (2018, 2020), (2021, 2023)]:
        first_raw = int(np.flatnonzero(dates.year >= first)[0])
        end = int(np.flatnonzero(dates.year <= last)[-1]) + 1
        if last == 2023:
            end -= RESEARCH_GAP
        fit = np.arange(RESEARCH_GAP, first_raw)
        test = np.arange(first_raw+RESEARCH_GAP, end)
        assert test[0]-fit[-1]-1 == RESEARCH_GAP and len(test)>0
        result.append(dict(name=f"{first}-{last}", fit=fit, test=test))
    return result


def model_matrix(bank: dict, name: str) -> np.ndarray:
    if name.startswith("AR") and name != "ARMA11":
        return bank["lags"][:, :int(name[2:])]
    if name.startswith("pca"):
        return bank["pca"+name.split("_")[2]]
    return bank["market"] if "market" in name else bank["local"]


def fit_classical(bank: dict, fit: np.ndarray, name: str) -> dict:
    """Coefficients are numeric arrays; labels in percent for numerical stability."""
    if name in ("MA20", "historical_mean"):
        return dict(name=name, intercept=float(np.mean(bank["y"][fit])), parameters=1)
    if name == "ARMA11":
        from statsmodels.tsa.arima.model import ARIMA
        # Continuous in-sample sequence; all fit dates precede evaluation dates.
        model = ARIMA(bank["y"][fit]*100, order=(1, 0, 1), trend="c").fit()
        values = dict(zip(model.param_names, model.params))
        return dict(name=name, intercept=float(values["const"]), ar=float(values["ar.L1"]),
                    ma=float(values["ma.L1"]), parameters=4,
                    converged=bool(model.mle_retvals.get("converged", True)))
    x = model_matrix(bank, name)
    alpha = 0.0 if name.startswith("AR") else (100.0 if name.endswith("100") else 1.0)
    model = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(x[fit], bank["y"][fit]*100)
    return dict(name=name, coef=model.coef_, intercept=float(model.intercept_), parameters=len(model.coef_)+1)


def predict_classical(bank: dict, fitted: dict) -> np.ndarray:
    name = fitted["name"]
    if name == "MA20":
        return bank["known_mean"].copy()
    if name == "historical_mean":
        return np.full(len(bank["y"]), fitted["intercept"])
    if name == "ARMA11":
        # Steady-state innovations recursion; no re-fitting. Warmup precedes all scored folds.
        r = np.nan_to_num(bank["y"])*100
        mu, phi, theta = fitted["intercept"], fitted["ar"], fitted["ma"]
        pred = np.full(len(r), mu)
        residual = 0.0
        for i in range(1, len(r)):
            pred[i] = mu + phi*(r[i-1]-mu) + theta*residual
            residual = r[i]-pred[i]
        return pred/100
    return (model_matrix(bank, name)@fitted["coef"] + fitted["intercept"])/100


def ewma_variance(returns: np.ndarray, decay: float = 0.94) -> np.ndarray:
    """Finite 60-return EWMA, normalized weights; forecast for current row t."""
    series = pd.Series(returns).shift(1)
    weights = decay**np.arange(59, -1, -1)
    weights /= weights.sum()
    return series.rolling(60).apply(lambda x: np.dot(weights, x*x), raw=True).to_numpy()


def garch_variance(returns: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """GARCH variance forecast uses previous squared shock, never current shock."""
    omega, alpha, beta = parameters
    r = np.nan_to_num(returns)*100
    out = np.empty(len(r)); out[0] = omega/max(1-alpha-beta, 1e-6)
    for i in range(1, len(r)):
        out[i] = omega + alpha*r[i-1]**2 + beta*out[i-1]
    return np.maximum(out/10000, 1e-8)


def fit_garch(returns: np.ndarray) -> dict:
    """Zero-mean GARCH(1,1), constrained Gaussian quasi maximum likelihood."""
    y = np.asarray(returns, dtype=float)
    def objective(p: np.ndarray) -> float:
        variance = garch_variance(y, p)
        return float(np.mean(np.log(variance) + y*y/variance))
    variance = float(np.mean(y*y)*10000)
    result = minimize(objective, [max(variance*0.05, 1e-4), 0.08, 0.87], method="SLSQP",
                      bounds=[(1e-7, 20), (0, 0.999), (0, 0.999)],
                      constraints=[{"type":"ineq", "fun":lambda p: 0.999-p[1]-p[2]}],
                      options={"maxiter":150, "ftol":1e-8})
    if not result.success:
        raise RuntimeError(f"GARCH optimizer failed: {result.message}")
    return dict(parameters=result.x, success=bool(result.success), objective=float(result.fun))


def paired_ci(values: np.ndarray, block: int = 20, repeats: int = 2000) -> tuple[float,float]:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(42)
    width = min(block,len(x)); n = int(np.ceil(len(x)/width))
    starts = rng.integers(0,len(x)-width+1,size=(repeats,n))
    indices = (starts[:,:,None]+np.arange(width)).reshape(repeats,-1)[:,:len(x)]
    low, high = np.quantile(x[indices].mean(axis=1),[0.025,0.975])
    return float(low),float(high)
