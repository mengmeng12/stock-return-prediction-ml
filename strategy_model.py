"""Reproducible optional objective: cost-aware AAPL allocation, no notebook state."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from final_model import simple_returns
from research_models import paired_ci

COST = 0.0005
RISK_AVERSION = 5.0
ACTIONS = np.array([0.0, 0.5, 1.0])


def utility(net_return: np.ndarray) -> np.ndarray:
    """Daily mean-variance utility, the predeclared primary optional objective."""
    r = np.asarray(net_return)
    return r - 0.5*RISK_AVERSION*r*r


def market_states(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """State at the close of d; no next-day return or time identifier is included."""
    r = simple_returns(frame)
    mean = r.rolling(20).mean().fillna(0).to_numpy()
    vol = r.rolling(20).std(ddof=0).fillna(0.02).to_numpy()
    trend_bin = np.digitize(mean, [-0.0005, 0.0005])
    vol_bin = np.digitize(vol, [0.015, 0.03])
    direction = (r.fillna(0).to_numpy() >= 0).astype(int)
    state = (trend_bin*3+vol_bin)*2+direction
    return state, mean, vol


def train_q(frame: pd.DataFrame, fit_indices: np.ndarray, seed: int) -> np.ndarray:
    """Tabular off-policy Q-learning on chronological historical replay.

    State includes previous position because changing it incurs costs. Market
    transitions are exogenous: trades affect portfolio state, not future prices.
    Reset holdings between episodes, never within a replayed segment.
    """
    rng = np.random.default_rng(seed)
    state, _, _ = market_states(frame)
    returns = simple_returns(frame).to_numpy()
    q = np.zeros((18, 3, 3))
    for _ in range(20):
        previous = 0
        for target in fit_indices:
            today = target-1
            action = int(rng.integers(3)) if rng.random()<0.15 else int(np.argmax(q[state[today],previous]))
            net = ACTIONS[action]*returns[target]-COST*abs(ACTIONS[action]-ACTIONS[previous])
            reward = float(utility(net))
            continuation = 0 if target == fit_indices[-1] else float(np.max(q[state[target],action]))
            old = q[state[today],previous,action]
            q[state[today],previous,action] += 0.05*(reward+0.95*continuation-old)
            previous = action
    return q


def positions_for(frame: pd.DataFrame, target_indices: np.ndarray, kind: str,
                  mean_predictions: np.ndarray | None = None, q: np.ndarray | None = None) -> pd.DataFrame:
    """Decision rows start one bar before the first scored return.

    Last decision equals last scored date; the supplied evaluator extends at
    most one extra day, so callers must truncate price frames at the score end.
    """
    state, mean, vol = market_states(frame)
    decision_indices = np.arange(target_indices[0]-1,target_indices[-1]+1)
    values = np.zeros(len(decision_indices))
    previous = 0.0
    for j,d in enumerate(decision_indices):
        if kind == "cash": target = 0.0
        elif kind == "buy_hold": target = 1.0
        elif kind == "fixed_half": target = 0.5
        elif kind == "vol_target_15": target = min(1.0,0.15/(max(vol[d],0.005)*np.sqrt(252)))
        elif kind == "trend20_vol15":
            target = min(1.0,0.15/(max(vol[d],0.005)*np.sqrt(252))) if mean[d]>0 else 0.0
        elif kind == "mean_variance_simple":
            # This rule always uses AR5, fixed before any model comparison.
            mu = float(mean_predictions[min(d+1,len(mean_predictions)-1)])
            target = float(np.clip(mu/(RISK_AVERSION*max(vol[d]**2,0.000025)),0,1))
        elif kind.startswith("tabular_q"):
            previous_index = int(np.argmin(abs(ACTIONS-previous)))
            target = float(ACTIONS[int(np.argmax(q[state[d],previous_index]))])
        else: raise ValueError(f"Unknown strategy: {kind}")
        # Fixed deadband only for continuous simple rules; prevent cost-heavy tiny changes.
        if kind in ("vol_target_15","trend20_vol15","mean_variance_simple") and abs(target-previous)<0.1:
            target = previous
        values[j] = target
        previous = target
    return pd.DataFrame({"AAPL":values},index=pd.DatetimeIndex(frame.Dt.iloc[decision_indices]))


def aligned_net(positions: pd.DataFrame, prices: dict[str,pd.DataFrame], cost: float = COST,
                extra_lag: int = 0) -> pd.Series:
    """Extract daily cashflows from the GIVEN evaluator's exact mechanics.

    The supplied evaluate_strategy remains the authoritative backtest. This
    helper calls its unchanged primitives to expose paired daily utility values.
    """
    from evaluate_strategy import _returns, _held, _run
    rets = _returns(prices)[list(positions.columns)]
    start,end = positions.index.min(),positions.index.max()
    later = rets.index[rets.index>end]
    stop = later[0] if len(later) else end
    sub = rets.loc[(rets.index>=start)&(rets.index<=stop)]
    held,_ = _held(positions,sub,extra_lag)
    scored = sub.index>start
    return _run(held.loc[scored],sub.loc[scored],cost*10000)[0]


def load_bundle() -> tuple[dict,dict]:
    folder = Path(__file__).resolve().parent
    config = json.loads((folder/"research_config.json").read_text())
    with np.load(folder/"final_model_research.npz",allow_pickle=False) as z:
        weights = {k:z[k].copy() for k in z.files}
    return config,weights


def primary_positions(history: dict[str,pd.DataFrame], target_indices: np.ndarray) -> pd.DataFrame:
    """Deploy the frozen primary optional strategy, including its training artifact."""
    from research_models import feature_bank, predict_classical
    config,weights = load_bundle()
    kind = config["primary_strategy"]
    mean_predictions = None
    if kind == "mean_variance_simple":
        fitted = dict(name="AR5",coef=weights["ar5_coef"],intercept=float(weights["ar5_intercept"]))
        mean_predictions = predict_classical(feature_bank(history),fitted)
    q = weights.get("q_seed42")
    return positions_for(history["AAPL"],target_indices,kind,mean_predictions,q)


def metric_test() -> dict:
    """No-argument 2024 metric test, standalone from the folder containing Data/."""
    data = Path("Data")
    history = {}
    n_train = None
    for p in sorted((data/"train").glob("*.csv")):
        tr = pd.read_csv(p,parse_dates=["Dt"])
        te = pd.read_csv(data/"sample"/p.name,parse_dates=["Dt"])
        history[p.stem] = pd.concat([tr,te],ignore_index=True)
        if p.stem=="AAPL": n_train=len(tr)
    idx = np.arange(n_train,len(history["AAPL"]))
    positions = primary_positions(history,idx)
    baseline = positions_for(history["AAPL"],idx,"buy_hold")
    model_net = aligned_net(positions,history)
    baseline_net = aligned_net(baseline,history)
    assert model_net.index.equals(baseline_net.index) and len(model_net)==len(idx)
    difference = 252*(utility(model_net.to_numpy())-utility(baseline_net.to_numpy()))
    low,high = paired_ci(difference)
    return dict(model=float(252*np.mean(utility(model_net.to_numpy()))),
                baseline=float(252*np.mean(utility(baseline_net.to_numpy()))),
                n=len(difference),higher_is_better=True,ci_low=low,ci_high=high)
