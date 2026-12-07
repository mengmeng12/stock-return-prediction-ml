"""Notebook Models: calculations and model definitions."""

from __future__ import annotations

from types import SimpleNamespace

from final_model import LOOKBACK, ReturnNet, make_features, simple_returns

from pathlib import Path

from research_models import ewma_variance, garch_variance

from strategy_model import ACTIONS, COST, market_states, utility

from torch import nn

import copy

import hashlib

import numpy as np

import pandas as pd

import torch


def neural_sequence_bank(frame: pd.DataFrame) -> dict:
    """Target row t receives exactly the feature rows [t-20, t)."""
    features = make_features(frame, "base").to_numpy()
    x = np.zeros((len(frame), LOOKBACK, features.shape[1]), dtype=np.float32)
    for t in range(LOOKBACK, len(frame)):
        x[t] = features[t - LOOKBACK : t]
    return dict(x=x, y=simple_returns(frame).to_numpy(), dates=pd.DatetimeIndex(frame.Dt))


def neural_nested_indices(outer_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reserve the final 252 labels, separated by 160 unused labels."""
    inner, dev = outer_fit[:-412], outer_fit[-252:]
    if len(inner) < 1 or dev[0] - inner[-1] - 1 != 160:
        raise ValueError("Insufficient or noncontiguous fit period")
    return inner, dev


@torch.no_grad()
def neural_predict_array(model: ReturnNet, x: np.ndarray) -> np.ndarray:
    model.eval()
    return np.concatenate(
        [model(torch.from_numpy(x[i : i + 256])).numpy() / 100 for i in range(0, len(x), 256)]
    ).astype(float)


def neural_fit_network(
    kind: str,
    lr: float,
    seed: int,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int = 12,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[ReturnNet, list[dict], int]:
    """Original optimizer/order/width; validation is inner-only when supplied.

    Outer refits receive no validation arrays, so final epoch selection cannot
    depend on any outer score. No shuffling is introduced in this replication.
    """
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = ReturnNet(kind, x.shape[-1], hidden=12)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.001)
    xt, yt = torch.from_numpy(x), torch.tensor(y * 100, dtype=torch.float32)
    curve, best_state, best_epoch, best_loss = [], None, epochs, float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for start in range(0, len(x), 128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(xt[start : start + 128]), yt[start : start + 128])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        train_mse = float(np.mean((neural_predict_array(model, x) - y) ** 2))
        dev_mse = (
            float("nan")
            if validation is None
            else float(np.mean((neural_predict_array(model, validation[0]) - validation[1]) ** 2))
        )
        curve.append(dict(epoch=epoch, train_MSE=train_mse, dev_MSE=dev_mse))
        if validation is not None and dev_mse < best_loss:
            best_loss, best_epoch = dev_mse, epoch
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, curve, best_epoch


def neural_choose_config(inner_results: pd.DataFrame) -> tuple[float, int]:
    """Choose a common learning rate and median best epoch, never a best seed."""
    grouped = inner_results.groupby("lr").dev_MSE.mean().sort_index()
    lr = float(grouped.idxmin())
    epoch = int(np.median(inner_results.loc[inner_results.lr.eq(lr), "best_epoch"]))
    return lr, epoch


def neural_research_gate(
    relative_to_zero: np.ndarray, relative_to_mean: np.ndarray, thresholds: dict
) -> dict:
    """Ratios use median seed MSE per fold; require both baseline comparisons."""
    z, m = np.asarray(relative_to_zero), np.asarray(relative_to_mean)
    positive = int(np.sum((z < 1) & (m < 1)))
    checks = dict(
        positive_folds=positive >= thresholds["positive_folds_min"],
        average_improvement=bool(
            min(np.mean(1 - z), np.mean(1 - m)) >= thresholds["mean_relative_improvement_min"]
        ),
        worst_fold=bool(
            max(np.max(z - 1), np.max(m - 1)) <= thresholds["worst_relative_degradation_max"]
        ),
    )
    return dict(
        positive_folds=positive,
        mean_improvement_vs_zero=float(np.mean(1 - z)),
        mean_improvement_vs_mean=float(np.mean(1 - m)),
        worst_relative_degradation=float(max(np.max(z - 1), np.max(m - 1))),
        passes_research_gate=bool(all(checks.values())),
        **{f"check_{key}": bool(value) for key, value in checks.items()},
    )


def neural_diagnostics(y: np.ndarray, prediction: np.ndarray, train_mean: float) -> dict:
    """An exact loss decomposition and descriptive, not selection, diagnostics."""
    residual = y - prediction
    centered = prediction - prediction.mean()
    constant = np.full(len(y), prediction.mean())
    reference_loss = (y - train_mean) ** 2
    constant_loss = (y - constant) ** 2
    loss = residual**2
    mean_shift = float(np.mean(constant_loss - reference_loss))
    dynamic = float(np.mean(centered**2 - 2 * centered * (y - constant)))
    np.testing.assert_allclose(mean_shift + dynamic, np.mean(loss - reference_loss), atol=1e-14)
    extreme = np.abs(y) >= np.quantile(np.abs(y), 0.95)
    corr = float(np.corrcoef(prediction, y)[0, 1]) if prediction.std() > 1e-12 else float("nan")
    return dict(
        MSE=float(loss.mean()),
        MAE=float(np.abs(residual).mean()),
        prediction_mean=float(prediction.mean()),
        prediction_std=float(prediction.std()),
        target_mean=float(y.mean()),
        target_std=float(y.std()),
        mean_error=float((prediction - y).mean()),
        correlation=corr,
        residual_lag1_corr=float(np.corrcoef(residual[:-1], residual[1:])[0, 1]),
        extreme_day_count=int(extreme.sum()),
        extreme_loss_share=float(loss[extreme].sum() / loss.sum()),
        mean_shift_loss_increment=mean_shift,
        dynamic_loss_increment=dynamic,
    )


def shrinkage_shrink(prediction: np.ndarray, mean: float, coefficient: float) -> np.ndarray:
    if not 0 <= coefficient <= 1:
        raise ValueError("Shrinkage coefficient must be in [0,1]")
    return mean + coefficient * (np.asarray(prediction) - mean)


def shrinkage_select_lambda(
    development: pd.DataFrame, candidates: list[float]
) -> tuple[float, pd.DataFrame]:
    """Only development predictions/labels; one common coefficient across seeds."""
    rows = []
    for value in sorted(candidates):
        losses = []
        for seed, group in development.groupby("seed"):
            pred = shrinkage_shrink(
                group.prediction.to_numpy(), float(group.train_mean.iloc[0]), value
            )
            loss = float(np.mean((pred - group.target.to_numpy()) ** 2))
            rows.append(dict(coefficient=value, seed=int(seed), dev_MSE=loss))
            losses.append(loss)
        rows.append(dict(coefficient=value, seed=-1, dev_MSE=float(np.mean(losses))))
    trials = pd.DataFrame(rows)
    average = trials[trials.seed.eq(-1)].sort_values(["dev_MSE", "coefficient"])
    return float(average.iloc[0].coefficient), trials


def risk_rl_caps_at_close(frame: pd.DataFrame) -> np.ndarray:
    """Known at close d; cap[d] is the ceiling for the return on d+1."""
    _, _, vol = market_states(frame)
    return np.minimum(1.0, 0.15 / (np.maximum(vol, 0.005) * np.sqrt(252)))


def risk_rl_make_replay(
    frame: pd.DataFrame, fit: np.ndarray, caps: np.ndarray | None = None
) -> dict:
    """Exact next-state accounting on the reachable continuous holding grid."""
    if len(fit) < 1 or np.any(np.diff(fit) != 1) or fit[0] < 21:
        raise ValueError("Require contiguous warmed-up targets")
    cap = risk_rl_caps_at_close(frame) if caps is None else np.asarray(caps)
    if cap.shape != (len(frame),) or not np.isfinite(cap).all() or np.any((cap <= 0) | (cap > 1)):
        raise ValueError("Invalid risk caps")
    market = rl_continuous_market(frame)
    returns = simple_returns(frame).to_numpy()
    target = np.repeat(fit, 9)
    previous = np.tile(np.repeat(np.arange(3), 3), len(fit))
    action = np.tile(np.arange(3), len(fit) * 3)
    prior = ACTIONS[previous] * cap[target - 2]
    held = ACTIONS[action] * cap[target - 1]
    net, cost, reward = rl_transition_cashflow(prior, held, returns[target])
    x = np.column_stack([market[target - 1], prior]).astype(np.float32)
    next_x = np.column_stack([market[target], held]).astype(np.float32)
    # Keep exact old keys and order to permit a cap=1 identity check.
    return dict(
        x=x,
        next_x=next_x,
        action=action.astype(np.int64),
        reward=(100 * reward).astype(np.float32),
        done=target == fit[-1],
        target=target,
        previous=previous,
        net=net,
        cost=cost,
    )


@torch.no_grad()
def risk_rl_greedy_path(
    frame: pd.DataFrame, target: np.ndarray, model: rl_SmallQ
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate actions without receiving future target returns or scoring them."""
    market = rl_continuous_market(frame)
    cap = risk_rl_caps_at_close(frame)
    _, mean, vol = market_states(frame)
    previous, previous_fraction = 0.0, 0.0
    rows = []
    for t in target:
        d = t - 1
        x = np.r_[market[d], previous].astype(np.float32)
        estimates = model(torch.from_numpy(x).unsqueeze(0)).numpy()[0] / 100
        if not np.isfinite(estimates).all():
            raise ValueError("Nonfinite policy values")
        action = int(np.argmax(estimates))
        fraction = float(ACTIONS[action])
        held = fraction * cap[d]
        # Signed turnover decomposition: change fraction at old cap, then resize cap.
        prior_cap = cap[d - 1]
        action_change = (fraction - previous_fraction) * prior_cap
        resize = fraction * (cap[d] - prior_cap)
        np.testing.assert_allclose(action_change + resize, held - previous, atol=1e-15)
        rows.append(
            dict(
                date=str(frame.Dt.iloc[t].date()),
                decision_date=str(frame.Dt.iloc[d].date()),
                previous=previous,
                previous_fraction=previous_fraction,
                action=action,
                fraction=fraction,
                cap=cap[d],
                held=held,
                past_vol=vol[d],
                past_mean=mean[d],
                action_turnover=abs(action_change),
                resize_turnover=abs(resize),
                turnover_cancellation=abs(action_change) + abs(resize) - abs(held - previous),
                q_cash=float(estimates[0]),
                q_half=float(estimates[1]),
                q_full=float(estimates[2]),
            )
        )
        previous, previous_fraction = held, fraction
    trace = pd.DataFrame(rows)
    pos = pd.DataFrame(
        {"AAPL": np.r_[trace.held, trace.held.iloc[-1]]},
        index=pd.DatetimeIndex(frame.Dt.iloc[np.r_[target - 1, target[-1]]]),
    )
    return pos, trace


POSITION_ACTIONS = np.array([0.0, 0.5, 1.0])


def position_utility_scores(
    mean: float, sigma: float, previous: float, cost: float = 0.0005, penalty: float = 2.5
) -> np.ndarray:
    expense = cost * np.abs(POSITION_ACTIONS - previous)
    expected_net = POSITION_ACTIONS * mean - expense
    return expected_net - penalty * (expected_net**2 + POSITION_ACTIONS**2 * sigma**2)


def position_choose_action(scores: np.ndarray, previous: float) -> float:
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite expected utility")
    choices = POSITION_ACTIONS[np.asarray(scores) == np.max(scores)]
    return float(previous if previous in choices else choices[0])


def position_position_path(means: np.ndarray, past_volatility: np.ndarray) -> pd.DataFrame:
    """Generate decisions without receiving realized next-day return labels."""
    means, past_volatility = np.asarray(means), np.asarray(past_volatility)
    if (
        means.shape != past_volatility.shape
        or not np.isfinite(means).all()
        or not np.isfinite(past_volatility).all()
    ):
        raise ValueError("Require aligned finite forecasts and past volatility")
    if np.any(past_volatility < 0):
        raise ValueError("Negative volatility")
    rows, previous = [], 0.0
    for mean, volatility in zip(means, past_volatility):
        sigma = max(float(volatility), 0.005)
        scores = position_utility_scores(float(mean), sigma, previous)
        selected = position_choose_action(scores, previous)
        rows.append(
            dict(
                predicted_mean=float(mean),
                past_vol=float(volatility),
                sigma=sigma,
                previous=previous,
                held=selected,
                J_cash=float(scores[0]),
                J_half=float(scores[1]),
                J_full=float(scores[2]),
                expected_utility=float(scores[np.where(POSITION_ACTIONS == selected)[0][0]]),
            )
        )
        previous = selected
    return pd.DataFrame(rows)


def rl_continuous_market(frame: pd.DataFrame) -> np.ndarray:
    """Close-d information, in fixed economic units; no learned normalization."""
    _, mean, vol = market_states(frame)
    latest = simple_returns(frame).fillna(0).to_numpy()
    return np.clip(np.column_stack([mean, vol, latest]) * 100, -20, 20).astype(np.float32)


def rl_transition_cashflow(
    previous: np.ndarray, action: np.ndarray, returns: np.ndarray, cost: float = COST
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gross = np.asarray(action) * np.asarray(returns)
    expense = cost * np.abs(np.asarray(action) - np.asarray(previous))
    net = gross - expense
    return net, expense, utility(net)


def rl_make_replay(frame: pd.DataFrame, fit: np.ndarray) -> dict:
    """Nine counterfactual portfolio transitions per observed training day.

    Actions do not change prices. The next portfolio position equals the action,
    and therefore affects future transaction costs. Counterfactual tuples share
    the same market shock and must never be counted as independent observations.
    """
    if len(fit) < 1 or np.any(np.diff(fit) != 1) or fit[0] < 21:
        raise ValueError("Replay requires contiguous, warmed-up training targets")
    market = rl_continuous_market(frame)
    returns = simple_returns(frame).to_numpy()
    target = np.repeat(fit, 9)
    previous = np.tile(np.repeat(np.arange(3), 3), len(fit))
    action = np.tile(np.arange(3), len(fit) * 3)
    x = np.column_stack([market[target - 1], ACTIONS[previous]]).astype(np.float32)
    next_x = np.column_stack([market[target], ACTIONS[action]]).astype(np.float32)
    net, expense, reward = rl_transition_cashflow(
        ACTIONS[previous], ACTIONS[action], returns[target]
    )
    return dict(
        x=x,
        next_x=next_x,
        action=action.astype(np.int64),
        reward=(100 * reward).astype(np.float32),
        done=(target == fit[-1]),
        target=target,
        previous=previous,
        net=net,
        cost=expense,
    )


class rl_SmallQ(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "linear_q_replay":
            self.layers = nn.Sequential(nn.Linear(4, 3))
        elif kind == "dqn_replay":
            self.layers = nn.Sequential(
                nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3)
            )
        else:
            raise ValueError(kind)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


@torch.no_grad()
def rl_greedy_path(
    frame: pd.DataFrame,
    target: np.ndarray,
    q: np.ndarray | rl_SmallQ,
    visits: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frozen validation policy; no optimizer or replay updates occur here."""
    state, _, _ = market_states(frame)
    market = rl_continuous_market(frame)
    returns = simple_returns(frame).to_numpy()
    previous = 0
    values, records = [], []
    decisions = np.arange(target[0] - 1, target[-1] + 1)
    for j, d in enumerate(decisions):
        if isinstance(q, np.ndarray):
            estimates = q[state[d], previous].copy()
        else:
            x = np.r_[market[d], ACTIONS[previous]].astype(np.float32)
            estimates = q(torch.from_numpy(x).unsqueeze(0)).numpy()[0] / 100
        action = int(np.argmax(estimates))
        values.append(float(ACTIONS[action]))
        if j < len(target):
            net, cost, reward = rl_transition_cashflow(
                ACTIONS[previous], ACTIONS[action], returns[d + 1]
            )
            records.append(
                dict(
                    date=str(frame.Dt.iloc[d + 1].date()),
                    decision_date=str(frame.Dt.iloc[d].date()),
                    target_index=int(d + 1),
                    state=int(state[d]),
                    previous=int(previous),
                    action=action,
                    held=float(ACTIONS[action]),
                    return_=float(returns[d + 1]),
                    net=float(net),
                    cost=float(cost),
                    daily_utility=float(reward),
                    q_cash=float(estimates[0]),
                    q_half=float(estimates[1]),
                    q_full=float(estimates[2]),
                    selected_training_visits=(
                        int(visits[state[d], previous, action]) if visits is not None else -1
                    ),
                )
            )
        previous = action
    pos = pd.DataFrame({"AAPL": values}, index=pd.DatetimeIndex(frame.Dt.iloc[decisions]))
    return pos, pd.DataFrame(records)


def rl_research_gate(
    candidate: np.ndarray,
    tabular: np.ndarray,
    trend: np.ndarray,
    candidate10: np.ndarray,
    tabular10: np.ndarray,
    trend10: np.ndarray,
    thresholds: dict,
) -> dict:
    """Inputs are fold-by-seed utilities; no lucky-seed choice is permitted."""
    med = np.median(candidate, axis=1)
    dt = med - np.median(tabular, axis=1)
    ds = med - trend
    dt10 = np.median(candidate10, axis=1) - np.median(tabular10, axis=1)
    ds10 = np.median(candidate10, axis=1) - trend10
    seed_wins = int(
        np.sum(
            ((candidate - tabular).mean(axis=0) > 0)
            & ((candidate - trend[:, None]).mean(axis=0) > 0)
        )
    )
    positive = int(np.sum((dt > 0) & (ds > 0)))
    checks = dict(
        fold_wins=positive >= thresholds["positive_folds_min"],
        mean_increment=bool(min(dt.mean(), ds.mean()) >= thresholds["mean_CE_increment_min"]),
        worst_fold=bool(min(dt.min(), ds.min()) >= thresholds["worst_fold_increment_min"]),
        seed_wins=seed_wins >= thresholds["seed_mean_wins_min"],
        higher_cost=bool(min(dt10.mean(), ds10.mean()) > 0),
    )
    return dict(
        positive_folds=positive,
        seed_mean_wins=seed_wins,
        mean_increment_vs_tabular=float(dt.mean()),
        mean_increment_vs_trend=float(ds.mean()),
        worst_increment_vs_either=float(min(dt.min(), ds.min())),
        increment_10bp_vs_tabular=float(dt10.mean()),
        increment_10bp_vs_trend=float(ds10.mean()),
        passes_research_gate=bool(all(checks.values())),
        **{f"check_{k}": bool(v) for k, v in checks.items()},
    )


VOLATILITY_STRATEGY_VARIANTS = ("rolling20", "EWMA_0.94", "GARCH11")


def volatility_strategy_variance_at_close(
    frame: pd.DataFrame, kind: str, parameters: np.ndarray | None = None
) -> np.ndarray:
    """Entry d forecasts return d+1 using all and only observations through d.

    The existing variance functions index forecasts by target date. Appending a
    missing future label computes the final forecast without inventing a return.
    Taking [1:] then aligns target d+1 with the decision made on day d.
    """
    returns = simple_returns(frame).to_numpy()
    if kind == "rolling20":
        return pd.Series(returns).rolling(20).var(ddof=0).to_numpy()
    future_label = np.r_[returns, np.nan]
    if kind == "EWMA_0.94":
        return ewma_variance(future_label, decay=0.94)[1:]
    if kind == "GARCH11":
        if parameters is None:
            raise ValueError("GARCH requires training-only fitted parameters")
        return garch_variance(future_label, np.asarray(parameters))[1:]
    raise ValueError(f"Unknown variance estimator: {kind}")


def volatility_strategy_trend_vol_positions(
    frame: pd.DataFrame,
    target_indices: np.ndarray,
    kind: str,
    parameters: np.ndarray | None = None,
) -> pd.DataFrame:
    """Keep every Round-1 trend/position/cost convention except the estimator.

    The terminal position is included for compatibility with the supplied
    evaluator; it earns no return when prices end at the final scored target.
    """
    _, mean, _ = market_states(frame)
    variances = volatility_strategy_variance_at_close(frame, kind, parameters)
    decisions = np.arange(target_indices[0] - 1, target_indices[-1] + 1)
    if not np.isfinite(variances[decisions]).all():
        raise ValueError("Scored decisions require a complete variance warmup")
    if np.any(variances[decisions] < 0):
        raise ValueError("Negative forecast variance")
    values = np.empty(len(decisions))
    previous = 0.0
    for j, d in enumerate(decisions):
        vol = float(np.sqrt(variances[d]))
        target = min(1.0, 0.15 / (max(vol, 0.005) * np.sqrt(252))) if mean[d] > 0 else 0.0
        if abs(target - previous) < 0.1:
            target = previous
        values[j] = target
        previous = target
    return pd.DataFrame({"AAPL": values}, index=pd.DatetimeIndex(frame.Dt.iloc[decisions]))


def volatility_strategy_equal_fold_ci(
    fold_values: list[np.ndarray], block: int = 20, repeats: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """Paired moving blocks never cross gaps; every fold has equal weight."""
    rng = np.random.default_rng(seed)
    samples = []
    for values in fold_values:
        x = np.asarray(values, dtype=float)
        width = min(block, len(x))
        n_blocks = int(np.ceil(len(x) / width))
        starts = rng.integers(0, len(x) - width + 1, size=(repeats, n_blocks))
        idx = (starts[:, :, None] + np.arange(width)).reshape(repeats, -1)[:, : len(x)]
        samples.append(x[idx].mean(axis=1))
    means = np.mean(samples, axis=0)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def volatility_strategy_research_gate(
    increments_5bp: np.ndarray, increments_10bp: np.ndarray, thresholds: dict
) -> dict:
    """Apply the prospective triage rule literally, not after seeing rankings."""
    checks = dict(
        positive_folds=int(np.sum(increments_5bp > 0)) >= thresholds["positive_folds_min"],
        mean_increment=float(np.mean(increments_5bp))
        >= thresholds["mean_annualized_utility_increment_min"],
        worst_fold=float(np.min(increments_5bp)) >= thresholds["worst_fold_increment_min"],
        higher_cost=float(np.mean(increments_10bp)) > 0,
    )
    return dict(passes=bool(all(checks.values())), checks=checks)


def llm_file_hash(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


class llm_FrozenNumericLM(nn.Module):
    """Gradients flow THROUGH the frozen decoder into the numeric projection."""

    def __init__(self, kind: str, protocol: dict, config: dict):
        super().__init__()
        from transformers import LlamaConfig, LlamaModel

        torch.manual_seed(protocol["backbone_random_seed"])
        cfg = LlamaConfig(**config)
        cfg._attn_implementation = "eager"
        cfg.use_cache = False
        self.backbone = LlamaModel(cfg).float()
        if kind == "pretrained":
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            path = Path(
                hf_hub_download(
                    protocol["repo"],
                    "model.safetensors",
                    revision=protocol["revision"],
                    token=False,
                    local_files_only=True,
                )
            )
            assert llm_file_hash(path) == protocol["weights_sha256"]
            saved = load_file(str(path), device="cpu")
            assert all(k.startswith("model.") or k == "lm_head.weight" for k in saved)
            self.backbone.load_state_dict(
                {k.removeprefix("model."): v for k, v in saved.items() if k.startswith("model.")},
                strict=True,
            )
            del saved
        elif kind != "random_backbone":
            raise ValueError(kind)
        self.backbone.requires_grad_(False)
        torch.manual_seed(protocol["adapter_seed"])
        self.projection = nn.Linear(6, config["hidden_size"])
        self.head = nn.Linear(config["hidden_size"], 1)
        for layer in [self.projection, self.head]:
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Do not wrap this in no_grad: the input projection must receive gradients.
        hidden = self.backbone(inputs_embeds=self.projection(x), use_cache=False).last_hidden_state
        return self.head(hidden[:, -1]).squeeze(-1)


def llm_train_arrays(
    n: int, smoke: bool = False
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    frame = pd.read_csv("Data/train/AAPL.csv", parse_dates=["Dt"])
    bank = neural_sequence_bank(frame)
    indices = (
        np.arange(len(frame) - 512, len(frame))[:64]
        if smoke
        else np.arange(len(frame) - n, len(frame))
    )
    assert np.isfinite(bank["y"][indices]).all()
    return bank["x"][indices], bank["y"][indices], bank["dates"][indices]


@torch.no_grad()
def llm_predict(model: nn.Module, x: np.ndarray, batch: int = 8) -> np.ndarray:
    model.eval()
    return np.concatenate(
        [
            model(torch.from_numpy(x[i : i + batch])).cpu().numpy() / 100
            for i in range(0, len(x), batch)
        ]
    ).astype(float)


def probability_classify(z: np.ndarray) -> np.ndarray:
    return np.where(z < -0.5, 0, np.where(z > 0.5, 2, 1))


def probability_class_stats(z: np.ndarray) -> pd.DataFrame:
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite training targets")
    labels = probability_classify(z)
    rows = []
    for k in range(3):
        values = z[labels == k]
        if not len(values):
            raise ValueError("Missing training class; do not rebin")
        rows.append(
            dict(
                class_id=k,
                count=len(values),
                prior=(len(values) + 1) / (len(z) + 3),
                z_mean=values.mean(),
                z_variance=values.var(),
                z_min=values.min(),
                z_max=values.max(),
                z_q05=np.quantile(values, 0.05),
                z_q95=np.quantile(values, 0.95),
            )
        )
    return pd.DataFrame(rows)


def probability_probabilities(x: np.ndarray, weights: dict) -> np.ndarray:
    logits = x @ weights["coef"].T + weights["intercept"]
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=1, keepdims=True)


def probability_losses(labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if probs.shape != (len(labels), 3) or not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    logloss = -np.log(np.clip(probs[np.arange(len(labels)), labels], np.finfo(float).eps, 1))
    brier = np.sum((probs - np.eye(3)[labels]) ** 2, axis=1)
    return logloss, brier


volatility_strategy = SimpleNamespace(
    VARIANTS=VOLATILITY_STRATEGY_VARIANTS,
    trend_vol_positions=volatility_strategy_trend_vol_positions,
    variance_at_close=volatility_strategy_variance_at_close,
)


neural_research = SimpleNamespace(
    choose_config=neural_choose_config,
    diagnostics=neural_diagnostics,
    fit_network=neural_fit_network,
    nested_indices=neural_nested_indices,
    predict_array=neural_predict_array,
    research_gate=neural_research_gate,
    sequence_bank=neural_sequence_bank,
)


rl_research = SimpleNamespace(
    continuous_market=rl_continuous_market, greedy_path=rl_greedy_path, make_replay=rl_make_replay
)


llm_research = SimpleNamespace(
    FrozenNumericLM=llm_FrozenNumericLM, predict=llm_predict, train_arrays=llm_train_arrays
)


shrinkage_research = SimpleNamespace(select_lambda=shrinkage_select_lambda, shrink=shrinkage_shrink)


position_research = SimpleNamespace(
    position_path=position_position_path, utility_scores=position_utility_scores
)


probability_research = SimpleNamespace(
    class_stats=probability_class_stats,
    classify=probability_classify,
    losses=probability_losses,
    probabilities=probability_probabilities,
)


risk_rl_research = SimpleNamespace(
    caps_at_close=risk_rl_caps_at_close,
    greedy_path=risk_rl_greedy_path,
    make_replay=risk_rl_make_replay,
)
