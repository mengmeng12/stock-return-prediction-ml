"""Notebook Experiments: calculations and model definitions."""

from __future__ import annotations

from types import SimpleNamespace
from io import BytesIO

from evaluate_strategy import evaluate_strategy

from final_model import simple_returns

from pathlib import Path

from research_models import (
    CANDIDATES,
    feature_bank,
    fit_classical,
    fit_garch,
    folds,
    garch_variance,
    ewma_variance,
    paired_ci,
    predict_classical,
)

from strategy_model import aligned_net, positions_for, train_q, utility

import json

import time

import hashlib

import numpy as np

import pandas as pd

import research_models as rm

import torch

from notebook_models import VOLATILITY_STRATEGY_VARIANTS

from notebook_models import neural_diagnostics

from notebook_models import neural_nested_indices

from notebook_models import neural_research

from notebook_models import neural_research_gate

from notebook_models import neural_sequence_bank

from notebook_models import rl_research_gate

from notebook_models import volatility_strategy_equal_fold_ci

from notebook_models import volatility_strategy_research_gate

from notebook_models import volatility_strategy_trend_vol_positions

from notebook_models import volatility_strategy_variance_at_close

import research_models


CLASSICAL_EXPERIMENT_STRATEGIES = (
    "cash",
    "buy_hold",
    "fixed_half",
    "vol_target_15",
    "trend20_vol15",
    "mean_variance_simple",
)


def read_experiment_table(topic: str, table: str, **csv_options) -> pd.DataFrame:
    """Read one losslessly stored table without recreating historical folders.

    Keys are descriptive experiment names plus table names, such as
    ``neural/2012-2014/predictions.csv``. Original CSV bytes are kept so pandas
    applies exactly the same parsing and floating-point conversion as before.
    The archive contains uint8 arrays only; loading never enables pickle.
    """
    path = Path(__file__).resolve().with_name("experiment_evidence.npz")
    with np.load(path, allow_pickle=False) as evidence:
        data = evidence[f"{topic}/{table}"].tobytes()
    return pd.read_csv(BytesIO(data), **csv_options)


def classical_experiment_json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def classical_experiment_run(output_dir: str = "tmp/classical_comparison") -> dict:
    started = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((out / "protocol.json").read_text())
    protocol_hash = hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest()
    history = {
        p.stem: pd.read_csv(p, parse_dates=["Dt"]) for p in sorted(Path("Data/train").glob("*.csv"))
    }
    bank = feature_bank(history)
    aapl = history["AAPL"]
    schedules = folds(bank)
    regression_rows = []
    volatility_rows = []
    strategy_rows = []
    oof_rows = []
    net_rows = []
    fitted_last = {}
    q_last = {}
    garch_last = None
    for fold in schedules:
        fit, idx = fold["fit"], fold["test"]
        y = bank["y"][idx]
        zero_mse = float(np.mean(y * y))
        predictions = {}
        fitted_models = {}
        for name in CANDIDATES:
            fitted = fit_classical(bank, fit, name)
            pred = predict_classical(bank, fitted)
            assert np.isfinite(pred[idx]).all()
            predictions[name] = pred
            fitted_models[name] = fitted
            errors = (pred[idx] - y) ** 2
            low, high = paired_ci(errors - y * y)
            regression_rows.append(
                dict(
                    fold=fold["name"],
                    model=name,
                    n=len(idx),
                    MSE=float(errors.mean()),
                    zero_MSE=zero_mse,
                    relative_MSE=float(errors.mean() / zero_mse),
                    MAE=float(np.mean(abs(pred[idx] - y))),
                    parameters=fitted["parameters"],
                    difference_CI_low=low,
                    difference_CI_high=high,
                    converged=fitted.get("converged", True),
                )
            )
        print("Regression finished:", fold["name"], flush=True)
        var_garch = fit_garch(bank["y"][fit])
        garch_last = var_garch
        variance_predictions = {
            "rolling20": bank["rolling_var"],
            "EWMA_0.94": ewma_variance(bank["y"]),
            "GARCH11": garch_variance(bank["y"], var_garch["parameters"]),
        }
        for name, var in variance_predictions.items():
            v = np.maximum(var[idx], 1e-8)
            loss = y * y / v + np.log(v)
            volatility_rows.append(
                dict(
                    fold=fold["name"],
                    model=name,
                    n=len(idx),
                    QLIKE=float(loss.mean()),
                    squared_variance_error=float(np.mean((y * y - v) ** 2)),
                    parameters=(
                        json.dumps(var_garch["parameters"].tolist())
                        if name == "GARCH11"
                        else "fixed"
                    ),
                )
            )
        for j, t in enumerate(idx):
            oof_rows.append(
                dict(
                    fold=fold["name"],
                    date=str(bank["dates"][t].date()),
                    target=float(y[j]),
                    **{name: float(pred[t]) for name, pred in predictions.items()},
                )
            )
        # Truncate prices exactly at the last scoring date so the evaluator adds no extra day.
        prices = {t: d.iloc[: idx[-1] + 1].copy() for t, d in history.items()}
        strategies = {
            kind: positions_for(aapl, idx, kind, predictions["AR5"])
            for kind in CLASSICAL_EXPERIMENT_STRATEGIES
        }
        for seed in (7, 42, 123):
            q = train_q(aapl, fit, seed)
            strategies[f"tabular_q_seed{seed}"] = positions_for(
                aapl, idx, f"tabular_q_seed{seed}", q=q
            )
            q_last[seed] = q
        nets = {}
        for name, pos in strategies.items():
            result = evaluate_strategy(pos, prices, verbose=False, seed=42)
            net = aligned_net(pos, prices)
            assert len(net) == len(idx)
            np.testing.assert_allclose(
                float((1 + net).prod() - 1), result["cumulative_return"], atol=1e-12
            )
            nets[name] = net
            strategy_rows.append(
                dict(
                    fold=fold["name"],
                    strategy=name,
                    n=len(net),
                    annualized_CE=float(252 * np.mean(utility(net.to_numpy()))),
                    **result,
                )
            )
        for j, date in enumerate(nets["cash"].index):
            net_rows.append(
                dict(
                    fold=fold["name"],
                    date=str(date.date()),
                    **{k: float(v.iloc[j]) for k, v in nets.items()},
                )
            )
        print(
            "Strategies finished:",
            fold["name"],
            "elapsed",
            round(time.perf_counter() - started, 1),
            flush=True,
        )
        fitted_last = fitted_models
    regression = pd.DataFrame(regression_rows)
    aggregate = (
        regression.groupby("model")
        .agg(
            relative_MSE=("relative_MSE", "mean"),
            average_MSE=("MSE", "mean"),
            worst_fold_relative_MSE=("relative_MSE", "max"),
            parameters=("parameters", "max"),
            folds_beating_zero=("relative_MSE", lambda x: int((x < 1).sum())),
        )
        .sort_values("relative_MSE")
    )
    best = float(aggregate.relative_MSE.min())
    eligible = aggregate.loc[aggregate.relative_MSE <= best * 1.001]
    simple_name = eligible.sort_values(["parameters", "relative_MSE"]).index[0]
    strategy = pd.DataFrame(strategy_rows)
    strategy["family"] = strategy.strategy.where(
        ~strategy.strategy.str.startswith("tabular_q"), "tabular_q"
    )
    # Select the RL family on median seed performance; deployment seed 42 was fixed upfront.
    family_fold = strategy.groupby(["fold", "family"]).annualized_CE.median().unstack()
    strategy_rank = family_fold.mean().sort_values(ascending=False)
    primary = strategy_rank.index[0]
    if primary == "tabular_q":
        primary = "tabular_q_seed42"
    selected_simple = fitted_last[simple_name]
    weights = {
        "ar5_coef": np.asarray(fitted_last["AR5"]["coef"]),
        "ar5_intercept": np.array(fitted_last["AR5"]["intercept"]),
        "q_seed42": q_last[42],
        "garch_parameters": garch_last["parameters"],
    }
    if "coef" in selected_simple:
        weights["simple_coef"] = np.asarray(selected_simple["coef"])
    config = dict(
        round=1,
        protocol_sha256=protocol_hash,
        test_status=protocol["test_status"],
        selected_simple={k: v for k, v in selected_simple.items() if k != "coef"},
        primary_strategy=primary,
        primary_objective="annualized mean daily net-return utility r - 2.5*r^2",
        primary_baseline="buy_hold_with_entry_cost",
        risk_aversion=5,
        cost_bps=5,
        final_parameter_fit_end=str(bank["dates"][schedules[-1]["fit"][-1]].date()),
        strategy_trials=9,
        regression_candidates=len(CANDIDATES),
        rl_seeds=[7, 42, 123],
        folds=[
            dict(
                name=f["name"],
                train_start=str(bank["dates"][f["fit"][0]].date()),
                train_end=str(bank["dates"][f["fit"][-1]].date()),
                score_start=str(bank["dates"][f["test"][0]].date()),
                score_end=str(bank["dates"][f["test"][-1]].date()),
                gap=160,
            )
            for f in schedules
        ],
    )
    # Freeze deployable artifacts BEFORE any optional sample-period evaluation.
    np.savez_compressed("final_model_research.npz", **weights)
    Path("research_config.json").write_text(
        json.dumps(config, indent=2, default=classical_experiment_json_default) + "\n"
    )
    for filename, frame in [
        ("regression_folds.csv", regression),
        ("regression_ranking.csv", aggregate.reset_index()),
        ("volatility_folds.csv", pd.DataFrame(volatility_rows)),
        ("strategy_folds.csv", strategy),
        ("strategy_ranking.csv", strategy_rank.rename("mean_annualized_CE").reset_index()),
        ("oof_predictions.csv", pd.DataFrame(oof_rows)),
        ("oof_strategy_returns.csv", pd.DataFrame(net_rows)),
    ]:
        frame.to_csv(out / filename, index=False)
    config["runtime_seconds"] = time.perf_counter() - started
    config["weights_sha256"] = hashlib.sha256(
        Path("final_model_research.npz").read_bytes()
    ).hexdigest()
    (out / "selection.json").write_text(
        json.dumps(config, indent=2, default=classical_experiment_json_default) + "\n"
    )
    print(aggregate.to_string(), flush=True)
    print(strategy_rank.to_string(), flush=True)
    print("Selected simple:", simple_name, "primary strategy:", primary, flush=True)
    return config


def volatility_experiment_run(output_dir: str = "tmp/volatility_comparison") -> dict:
    started = time.perf_counter()
    out = Path(output_dir)
    protocol_path = out / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    history = {
        p.stem: pd.read_csv(p, parse_dates=["Dt"]) for p in sorted(Path("Data/train").glob("*.csv"))
    }
    frame = history["AAPL"]
    returns = simple_returns(frame).to_numpy()
    schedule = folds({"dates": pd.DatetimeIndex(frame.Dt)})
    old_net = pd.read_csv("tmp/classical_comparison/oof_strategy_returns.csv")
    old_metrics = pd.read_csv("tmp/classical_comparison/strategy_folds.csv")
    metrics, sensitivities, daily, pairwise, regimes, parameters = [], [], [], [], [], []
    differences = {kind: [] for kind in VOLATILITY_STRATEGY_VARIANTS[1:]}
    replay_errors = []
    fitted_arrays = {}
    for fold in schedule:
        idx, fit, label = fold["test"], fold["fit"], fold["name"]
        params = fit_garch(returns[fit])["parameters"]
        fitted_arrays[label] = params
        parameters.append(
            dict(
                fold=label,
                omega_pct_squared=float(params[0]),
                alpha=float(params[1]),
                beta=float(params[2]),
                train_end=str(frame.Dt.iloc[fit[-1]].date()),
            )
        )
        prices = {ticker: data.iloc[: idx[-1] + 1].copy() for ticker, data in history.items()}
        positions = {
            kind: volatility_strategy_trend_vol_positions(frame, idx, kind, params)
            for kind in VOLATILITY_STRATEGY_VARIANTS
        }
        incumbent = positions_for(frame, idx, "trend20_vol15")
        np.testing.assert_allclose(positions["rolling20"], incumbent, rtol=0, atol=1e-13)
        nets = {kind: aligned_net(pos, prices) for kind, pos in positions.items()}
        expected_net = old_net.loc[old_net.fold.eq(label), "trend20_vol15"].to_numpy()
        error = float(np.max(abs(nets["rolling20"].to_numpy() - expected_net)))
        assert error < 1e-13
        replay_errors.append(error)
        forecasts = {
            kind: volatility_strategy_variance_at_close(frame, kind, params)[idx - 1]
            for kind in VOLATILITY_STRATEGY_VARIANTS
        }
        for name in ("cash", "fixed_half", "buy_hold"):
            positions[name] = positions_for(frame, idx, name)
            nets[name] = aligned_net(positions[name], prices)
        for name, pos in positions.items():
            net = nets[name].to_numpy()
            result = evaluate_strategy(pos, prices, verbose=False, seed=42)
            held = pos.AAPL.iloc[:-1].to_numpy()
            assert len(held) == len(idx) == len(net)
            gross = held * returns[idx]
            costs = gross - net
            annualized_ce = float(252 * np.mean(utility(net)))
            np.testing.assert_allclose(
                (1 + net).prod() - 1, result["cumulative_return"], atol=1e-12
            )
            row = dict(
                fold=label,
                estimator=name,
                n=len(idx),
                annualized_CE=annualized_ce,
                mean_exposure=float(held.mean()),
                realized_vol=float(np.std(net, ddof=1) * np.sqrt(252)),
                annualized_gross_mean=float(252 * np.mean(gross)),
                annualized_cost=float(252 * np.mean(costs)),
                annualized_risk_penalty=float(252 * 2.5 * np.mean(net * net)),
                **result,
            )
            row["QLIKE"] = (
                float(np.mean(returns[idx] ** 2 / forecasts[name] + np.log(forecasts[name])))
                if name in VOLATILITY_STRATEGY_VARIANTS
                else np.nan
            )
            metrics.append(row)
            if name == "rolling20":
                old = old_metrics.loc[
                    (old_metrics.fold == label) & (old_metrics.strategy == "trend20_vol15")
                ].iloc[0]
                for key in ("annualized_CE", "cumulative_return", "turnover_per_year", "n_trades"):
                    np.testing.assert_allclose(row[key], old[key], atol=1e-12)
            if name not in VOLATILITY_STRATEGY_VARIANTS:
                continue
            for cost_bp in (0, 5, 10):
                value = aligned_net(pos, prices, cost=cost_bp / 10000).to_numpy()
                sensitivities.append(
                    dict(
                        fold=label,
                        estimator=name,
                        cost_bp=cost_bp,
                        extra_lag=0,
                        annualized_CE=float(252 * np.mean(utility(value))),
                    )
                )
            lagged = aligned_net(pos, prices, extra_lag=1).to_numpy()
            sensitivities.append(
                dict(
                    fold=label,
                    estimator=name,
                    cost_bp=5,
                    extra_lag=1,
                    annualized_CE=float(252 * np.mean(utility(lagged))),
                )
            )
            for j, target in enumerate(idx):
                daily.append(
                    dict(
                        fold=label,
                        date=str(frame.Dt.iloc[target].date()),
                        estimator=name,
                        target_return=float(returns[target]),
                        held=float(held[j]),
                        variance=float(forecasts[name][j]),
                        gross=float(gross[j]),
                        cost=float(costs[j]),
                        net=float(net[j]),
                        daily_utility=float(utility(net[j])),
                    )
                )
        # Every pair is reported, not only the best-looking comparison.
        for challenger, baseline in [
            ("EWMA_0.94", "rolling20"),
            ("GARCH11", "rolling20"),
            ("GARCH11", "EWMA_0.94"),
        ]:
            delta = 252 * (
                utility(nets[challenger].to_numpy()) - utility(nets[baseline].to_numpy())
            )
            lo, hi = paired_ci(delta)
            pairwise.append(
                dict(
                    fold=label,
                    challenger=challenger,
                    baseline=baseline,
                    mean_delta=float(delta.mean()),
                    CI_low=lo,
                    CI_high=hi,
                )
            )
        trend = pd.Series(returns).shift(1).rolling(20).mean().iloc[idx].to_numpy()
        risk = np.sqrt(pd.Series(returns).shift(1).rolling(20).var(ddof=0).iloc[idx].to_numpy())
        for kind in VOLATILITY_STRATEGY_VARIANTS[1:]:
            delta = 252 * (utility(nets[kind].to_numpy()) - utility(nets["rolling20"].to_numpy()))
            differences[kind].append(delta)
            groups = pd.DataFrame(
                dict(
                    volatility=np.where(risk >= 0.02, "high", "low"),
                    trend=np.where(trend > 0, "positive", "nonpositive"),
                    delta=delta,
                )
            )
            for keys, group in groups.groupby(["volatility", "trend"]):
                regimes.append(
                    dict(
                        fold=label,
                        estimator=kind,
                        volatility=keys[0],
                        trend=keys[1],
                        n=len(group),
                        mean_annualized_utility_delta=float(group.delta.mean()),
                    )
                )
        print(f"Completed {label}: baseline replay max error {error:.3g}", flush=True)
    metric_df = pd.DataFrame(metrics)
    sens_df = pd.DataFrame(sensitivities)
    gate_rows = []
    for kind in VOLATILITY_STRATEGY_VARIANTS[1:]:
        fold_delta = np.array([d.mean() for d in differences[kind]])
        pivot10 = sens_df.loc[(sens_df.cost_bp == 10) & (sens_df.extra_lag == 0)].pivot(
            index="fold", columns="estimator", values="annualized_CE"
        )
        delta10 = (pivot10[kind] - pivot10.rolling20).to_numpy()
        outcome = volatility_strategy_research_gate(fold_delta, delta10, protocol["research_gate"])
        low, high = volatility_strategy_equal_fold_ci(differences[kind])
        gate_rows.append(
            dict(
                estimator=kind,
                positive_folds=int(np.sum(fold_delta > 0)),
                mean_CE_increment=float(fold_delta.mean()),
                worst_fold_increment=float(fold_delta.min()),
                mean_increment_at_10bp=float(delta10.mean()),
                equal_fold_CI_low=low,
                equal_fold_CI_high=high,
                passes_research_gate=outcome["passes"],
                **{f"check_{key}": value for key, value in outcome["checks"].items()},
            )
        )
    gate_df = pd.DataFrame(gate_rows)
    eligible = gate_df.loc[gate_df.passes_research_gate]
    advance = (
        None
        if eligible.empty
        else str(eligible.sort_values("mean_CE_increment", ascending=False).iloc[0].estimator)
    )
    decision = dict(
        round=2,
        experiment="R2-VOL",
        protocol_sha256=protocol_hash,
        candidate_count=3,
        new_candidate_count=2,
        sample_evaluated=False,
        baseline_reproduced=True,
        max_daily_replay_error=max(replay_errors),
        advance_research_candidate=advance,
        deployed_strategy_changed=False,
        stable_submission_round=1,
        gate_results=gate_rows,
        runtime_seconds=time.perf_counter() - started,
    )
    for filename, table in [
        ("fold_metrics.csv", metric_df),
        ("cost_lag_sensitivity.csv", sens_df),
        ("daily_predictions_positions.csv", pd.DataFrame(daily)),
        ("pairwise_intervals.csv", pd.DataFrame(pairwise)),
        ("regime_diagnostics.csv", pd.DataFrame(regimes)),
        ("garch_parameters.csv", pd.DataFrame(parameters)),
        ("gate_results.csv", gate_df),
    ]:
        table.to_csv(out / filename, index=False)
    np.savez_compressed(out / "final_model_round2_volatility.npz", **fitted_arrays)
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(gate_df.to_string(index=False), flush=True)
    print("Advance research candidate:", advance, "; incumbent submission unchanged.", flush=True)
    return decision


AAPL_TRAINING_DIAGNOSTICS_FEATURES = [f"lag_{i:02d}" for i in range(1, 21)] + [
    "short_1_5",
    "long_6_20",
]


AAPL_TRAINING_DIAGNOSTICS_GROUPS = ["short_1_5", "long_6_20"]


AAPL_TRAINING_DIAGNOSTICS_MIN_ROWS = 120


AAPL_TRAINING_DIAGNOSTICS_SIGN_EPS = 1e-15


def aapl_training_diagnostics_feature_matrix(x: np.ndarray) -> np.ndarray:
    lags = x[:, ::-1, 0].astype(float) / 100
    return np.column_stack([lags, lags[:, :5].mean(1), lags[:, 5:].mean(1)])


def aapl_training_diagnostics_sign(value: float) -> int:
    return (
        0
        if not np.isfinite(value) or abs(value) <= AAPL_TRAINING_DIAGNOSTICS_SIGN_EPS
        else 1 if value > 0 else -1
    )


def aapl_training_diagnostics_segments(idx: np.ndarray) -> dict:
    cut = len(idx) // 2
    return {"whole": idx, "early": idx[:cut], "late": idx[cut:]}


def aapl_training_diagnostics_calculate(banks: dict) -> dict:
    stocks_rows = []
    support = []
    pooled = []
    contributions = []
    stability = []
    pool_stability = []
    for fold in research_models.folds(banks["AAPL"]):
        inner, _ = neural_nested_indices(fold["fit"])
        stocks = aapl_prediction_eligible(banks, fold)
        for phase, idx in [("inner", inner), ("outer", fold["fit"])]:
            parts = aapl_training_diagnostics_segments(idx)
            stats = {}
            samples = {}
            for part, ii in parts.items():
                for stock in stocks:
                    b = banks[stock]
                    valid = ii[b["valid"][ii]]
                    x = aapl_training_diagnostics_feature_matrix(b["x"][valid])
                    y = b["y"][valid]
                    samples[(part, stock)] = (x, y)
                    support.append(
                        dict(
                            fold=fold["name"],
                            phase=phase,
                            part=part,
                            stock=stock,
                            n=len(y),
                            supported=len(y) >= AAPL_TRAINING_DIAGNOSTICS_MIN_ROWS,
                            calendar_first=str(b["dates"][ii[0]].date()),
                            calendar_last=str(b["dates"][ii[-1]].date()),
                            sample_first=str(b["dates"][valid[0]].date()) if len(valid) else "",
                            sample_last=str(b["dates"][valid[-1]].date()) if len(valid) else "",
                        )
                    )
                    for j, feature in enumerate(AAPL_TRAINING_DIAGNOSTICS_FEATURES):
                        if len(y):
                            xx = x[:, j]
                            xm = xx.mean()
                            ym = y.mean()
                            xv = xx.var()
                            yv = y.var()
                            cov = float(np.mean((xx - xm) * (y - ym)))
                            corr = cov / np.sqrt(xv * yv) if xv * yv > 0 else np.nan
                        else:
                            xm = ym = xv = yv = cov = corr = np.nan
                        row = dict(
                            fold=fold["name"],
                            phase=phase,
                            part=part,
                            stock=stock,
                            feature=feature,
                            n=len(y),
                            supported=len(y) >= AAPL_TRAINING_DIAGNOSTICS_MIN_ROWS,
                            x_mean=xm,
                            y_mean=ym,
                            x_variance=xv,
                            y_variance=yv,
                            covariance=cov,
                            correlation=corr,
                        )
                        stats[(part, stock, feature)] = row
                        stocks_rows.append(row)
            matched = [
                s
                for s in stocks
                if all(
                    len(samples[(part, s)][1]) >= AAPL_TRAINING_DIAGNOSTICS_MIN_ROWS
                    for part in ["early", "late"]
                )
            ]
            assert "AAPL" in matched
            pool_lookup = {}
            for cohort, part, group in [
                ("original", "whole", stocks),
                *[("matched", part, matched) for part in ["whole", "early", "late"]],
            ]:
                for feature in AAPL_TRAINING_DIAGNOSTICS_FEATURES:
                    rows = [stats[(part, s, feature)] for s in group]
                    k = len(group)
                    xm = float(np.mean([r["x_mean"] for r in rows]))
                    ym = float(np.mean([r["y_mean"] for r in rows]))
                    within = np.array([r["covariance"] / k for r in rows])
                    between = np.array([(r["x_mean"] - xm) * (r["y_mean"] - ym) / k for r in rows])
                    total = within + between
                    ycontrib = np.array(
                        [(r["y_variance"] + (r["y_mean"] - ym) ** 2) / k for r in rows]
                    )
                    xcontrib = np.array(
                        [(r["x_variance"] + (r["x_mean"] - xm) ** 2) / k for r in rows]
                    )
                    cov = float(total.sum())
                    yv = float(ycontrib.sum())
                    xv = float(xcontrib.sum())
                    abs_total = float(abs(total).sum())
                    abs_within = float(abs(within).sum())
                    shares = ycontrib / yv
                    covshares = abs(total) / abs_total if abs_total > 0 else np.zeros(k)
                    risk_order = sorted(range(k), key=lambda j: (-shares[j], group[j]))
                    cov_order = sorted(range(k), key=lambda j: (-covshares[j], group[j]))
                    aapl = stats[(part, "AAPL", feature)]
                    agree = np.mean(
                        [
                            aapl_training_diagnostics_sign(r["covariance"])
                            == aapl_training_diagnostics_sign(aapl["covariance"])
                            and aapl_training_diagnostics_sign(r["covariance"]) != 0
                            for r in rows
                        ]
                    )
                    row = dict(
                        fold=fold["name"],
                        phase=phase,
                        cohort=cohort,
                        part=part,
                        feature=feature,
                        stocks=",".join(group),
                        stock_count=k,
                        rows=sum(r["n"] for r in rows),
                        x_mean=xm,
                        y_mean=ym,
                        x_variance=xv,
                        y_variance=yv,
                        covariance=cov,
                        within_covariance=float(within.sum()),
                        between_covariance=float(between.sum()),
                        correlation=cov / np.sqrt(xv * yv),
                        mean_stock_correlation=float(np.mean([r["correlation"] for r in rows])),
                        AAPL_correlation=aapl["correlation"],
                        AAPL_sign_agreement_fraction=float(agree),
                        within_cancellation_ratio=(
                            abs(float(within.sum())) / abs_within if abs_within else np.nan
                        ),
                        top2_variance_stocks=",".join(group[j] for j in risk_order[:2]),
                        top2_variance_share=float(shares[risk_order[:2]].sum()),
                        top2_absolute_covariance_stocks=",".join(group[j] for j in cov_order[:2]),
                        top2_absolute_covariance_share=float(covshares[cov_order[:2]].sum()),
                    )
                    pooled.append(row)
                    pool_lookup[(cohort, part, feature)] = row
                    for j, stock in enumerate(group):
                        contributions.append(
                            dict(
                                fold=fold["name"],
                                phase=phase,
                                cohort=cohort,
                                part=part,
                                stock=stock,
                                feature=feature,
                                n=rows[j]["n"],
                                stock_weight=1 / k,
                                within_covariance=within[j],
                                between_covariance=between[j],
                                total_covariance=total[j],
                                absolute_covariance_share=covshares[j],
                                target_variance_contribution=ycontrib[j],
                                target_variance_share=shares[j],
                                input_variance_contribution=xcontrib[j],
                            )
                        )
            for stock in stocks:
                for feature in AAPL_TRAINING_DIAGNOSTICS_FEATURES:
                    a = stats[("early", stock, feature)]
                    b = stats[("late", stock, feature)]
                    supported = a["supported"] and b["supported"]
                    same = (
                        aapl_training_diagnostics_sign(a["covariance"])
                        == aapl_training_diagnostics_sign(b["covariance"])
                        and aapl_training_diagnostics_sign(a["covariance"]) != 0
                    )
                    stability.append(
                        dict(
                            fold=fold["name"],
                            phase=phase,
                            stock=stock,
                            feature=feature,
                            early_n=a["n"],
                            late_n=b["n"],
                            supported=supported,
                            early_correlation=a["correlation"],
                            late_correlation=b["correlation"],
                            early_covariance=a["covariance"],
                            late_covariance=b["covariance"],
                            same_sign=bool(supported and same),
                            correlation_change=b["correlation"] - a["correlation"],
                        )
                    )
            for feature in AAPL_TRAINING_DIAGNOSTICS_FEATURES:
                a = pool_lookup[("matched", "early", feature)]
                b = pool_lookup[("matched", "late", feature)]
                aa = stats[("early", "AAPL", feature)]
                ab = stats[("late", "AAPL", feature)]
                pool_stability.append(
                    dict(
                        fold=fold["name"],
                        phase=phase,
                        feature=feature,
                        stocks=",".join(matched),
                        stock_count=len(matched),
                        early_correlation=a["correlation"],
                        late_correlation=b["correlation"],
                        same_sign=bool(
                            aapl_training_diagnostics_sign(a["covariance"])
                            == aapl_training_diagnostics_sign(b["covariance"])
                            and aapl_training_diagnostics_sign(a["covariance"]) != 0
                        ),
                        AAPL_early_correlation=aa["correlation"],
                        AAPL_late_correlation=ab["correlation"],
                        AAPL_same_sign=bool(
                            aapl_training_diagnostics_sign(aa["covariance"])
                            == aapl_training_diagnostics_sign(ab["covariance"])
                            and aapl_training_diagnostics_sign(aa["covariance"]) != 0
                        ),
                        pool_AAPL_agree_both=bool(
                            aapl_training_diagnostics_sign(a["covariance"])
                            == aapl_training_diagnostics_sign(aa["covariance"])
                            and aapl_training_diagnostics_sign(b["covariance"])
                            == aapl_training_diagnostics_sign(ab["covariance"])
                            and aapl_training_diagnostics_sign(aa["covariance"]) != 0
                            and aapl_training_diagnostics_sign(ab["covariance"]) != 0
                        ),
                    )
                )
    tables = dict(
        stock_moments=pd.DataFrame(stocks_rows),
        support=pd.DataFrame(support),
        pooled_moments=pd.DataFrame(pooled),
        contributions=pd.DataFrame(contributions),
        stock_stability=pd.DataFrame(stability),
        pool_stability=pd.DataFrame(pool_stability),
    )
    summary = []
    for phase in ["inner", "outer"]:
        for feature in AAPL_TRAINING_DIAGNOSTICS_GROUPS:
            p = tables["pool_stability"]
            p = p[p.phase.eq(phase) & p.feature.eq(feature)]
            s = tables["stock_stability"]
            s = s[s.phase.eq(phase) & s.feature.eq(feature) & s.supported]
            full = tables["pooled_moments"]
            full = full[
                full.phase.eq(phase)
                & full.cohort.eq("original")
                & full.part.eq("whole")
                & full.feature.eq(feature)
            ]
            summary.append(
                dict(
                    phase=phase,
                    feature=feature,
                    windows=4,
                    matched_pool_same_sign_windows=int(p.same_sign.sum()),
                    AAPL_same_sign_windows=int(p.AAPL_same_sign.sum()),
                    pool_AAPL_agree_both_windows=int(p.pool_AAPL_agree_both.sum()),
                    supported_stock_window_pairs=len(s),
                    same_sign_stock_window_pairs=int(s.same_sign.sum()),
                    mean_top2_variance_share=float(full.top2_variance_share.mean()),
                    mean_top2_abs_covariance_share=float(
                        full.top2_absolute_covariance_share.mean()
                    ),
                    mean_AAPL_sign_agreement_fraction=float(
                        full.AAPL_sign_agreement_fraction.mean()
                    ),
                    mean_within_cancellation_ratio=float(full.within_cancellation_ratio.mean()),
                )
            )
    tables["summary"] = pd.DataFrame(summary)
    return tables


AAPL_CHANNEL_DIAGNOSTICS_CHANNELS = ("overnight", "intraday")


AAPL_CHANNEL_DIAGNOSTICS_STATES = ("all", "low", "mid", "high")


AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS = 120


def aapl_channel_diagnostics_channel_data(bank: dict, idx: np.ndarray) -> tuple:
    x = bank["x"][idx, -1][:, [3, 1]].astype(float) / 100
    vol = pd.Series(bank["y"]).shift(1).rolling(20, min_periods=20).std(ddof=0).to_numpy()[idx]
    return x, bank["y"][idx], vol


def aapl_channel_diagnostics_states(vol: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    if not np.isfinite(threshold).all():
        return np.full(len(vol), -1, int)
    return np.searchsorted(threshold, vol, side="right")


def aapl_channel_diagnostics_moments(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    n = len(y)
    mass = float(w.sum())
    if n == 0:
        return dict(
            n=0,
            mass=0.0,
            effective_n=0.0,
            **{
                k: np.nan
                for k in [
                    "x_mean",
                    "y_mean",
                    "x_variance",
                    "y_variance",
                    "covariance",
                    "correlation",
                ]
            },
        )
    a = w / mass
    xm = float(a @ x)
    ym = float(a @ y)
    dx = x - xm
    dy = y - ym
    xv = float(a @ (dx * dx))
    yv = float(a @ (dy * dy))
    cv = float(a @ (dx * dy))
    return dict(
        n=n,
        mass=mass,
        effective_n=float(1 / (a @ a)),
        x_mean=xm,
        y_mean=ym,
        x_variance=xv,
        y_variance=yv,
        covariance=cv,
        correlation=cv / np.sqrt(xv * yv) if xv * yv > 0 else np.nan,
    )


def aapl_channel_diagnostics_state_decomp(rows: dict, meta: dict) -> dict:
    total = rows["all"]
    groups = [rows[s] for s in AAPL_CHANNEL_DIAGNOSTICS_STATES[1:]]
    mass = sum(g["mass"] for g in groups)
    if total["n"] == 0 or not np.isclose(mass, total["mass"], rtol=0, atol=1e-12):
        return dict(
            **meta,
            classified=False,
            total_covariance=total["covariance"],
            within_covariance=np.nan,
            between_covariance=np.nan,
            within_x_variance=np.nan,
            between_x_variance=np.nan,
            within_y_variance=np.nan,
            between_y_variance=np.nan,
            within_cancellation_ratio=np.nan,
        )
    live = [g for g in groups if g["mass"] > 0]
    p = np.array([g["mass"] / mass for g in live])
    within = np.array([g["covariance"] for g in live]) * p
    return dict(
        **meta,
        classified=True,
        total_covariance=total["covariance"],
        within_covariance=float(within.sum()),
        between_covariance=float(
            sum(
                q * (g["x_mean"] - total["x_mean"]) * (g["y_mean"] - total["y_mean"])
                for q, g in zip(p, live)
            )
        ),
        within_x_variance=float(sum(q * g["x_variance"] for q, g in zip(p, live))),
        between_x_variance=float(
            sum(q * (g["x_mean"] - total["x_mean"]) ** 2 for q, g in zip(p, live))
        ),
        within_y_variance=float(sum(q * g["y_variance"] for q, g in zip(p, live))),
        between_y_variance=float(
            sum(q * (g["y_mean"] - total["y_mean"]) ** 2 for q, g in zip(p, live))
        ),
        within_cancellation_ratio=(
            float(abs(within.sum()) / abs(within).sum()) if abs(within).sum() > 0 else np.nan
        ),
    )


def aapl_channel_diagnostics_window(banks: dict, fold: dict, phase: str, idx: np.ndarray) -> dict:
    stocks = aapl_prediction_eligible(banks, fold)
    cut = len(idx) // 2
    parts = {"whole": idx, "early": idx[:cut], "late": idx[cut:]}
    meta = dict(fold=fold["name"], phase=phase)
    samples = {}
    thresholds = []
    support = []
    stats = []
    decomp = []
    pool = []
    poolstocks = []
    for stock in stocks:
        b = banks[stock]
        sample = {}
        for part, ii in parts.items():
            valid = ii[b["valid"][ii]]
            x, y, v = aapl_channel_diagnostics_channel_data(b, valid)
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(v).all()
            sample[part] = (x, y, v, valid)
        qs = {}
        for scope in ["whole", "early"]:
            v = sample[scope][2]
            q = np.quantile(v, [1 / 3, 2 / 3], method="linear") if len(v) else np.full(2, np.nan)
            qs[scope] = q
            thresholds.append(
                dict(
                    **meta,
                    stock=stock,
                    scope=scope,
                    n=len(v),
                    q_low=q[0],
                    q_high=q[1],
                    first_row=int(sample[scope][3][0]) if len(v) else -1,
                    last_row=int(sample[scope][3][-1]) if len(v) else -1,
                )
            )
        for part, (x, y, v, valid) in sample.items():
            st = aapl_channel_diagnostics_states(v, qs["whole" if part == "whole" else "early"])
            samples[(part, stock)] = (x, y, st)
            support.append(
                dict(
                    **meta,
                    part=part,
                    stock=stock,
                    n=len(y),
                    supported=len(y) >= AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS,
                    classified_n=int((st >= 0).sum()),
                    calendar_first_row=int(parts[part][0]),
                    calendar_last_row=int(parts[part][-1]),
                    sample_first_row=int(valid[0]) if len(valid) else -1,
                    sample_last_row=int(valid[-1]) if len(valid) else -1,
                )
            )
            for j, channel in enumerate(AAPL_CHANNEL_DIAGNOSTICS_CHANNELS):
                rows = {}
                for state in AAPL_CHANNEL_DIAGNOSTICS_STATES:
                    mask = (
                        np.ones(len(y), bool)
                        if state == "all"
                        else st == AAPL_CHANNEL_DIAGNOSTICS_STATES.index(state) - 1
                    )
                    weights = np.full(mask.sum(), 1 / len(y)) if len(y) else np.array([])
                    r = aapl_channel_diagnostics_moments(x[mask, j], y[mask], weights)
                    rows[state] = r
                    stats.append(
                        dict(
                            **meta,
                            part=part,
                            stock=stock,
                            channel=channel,
                            state=state,
                            supported=r["n"] >= AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS,
                            **r,
                        )
                    )
                decomp.append(
                    aapl_channel_diagnostics_state_decomp(
                        rows, dict(**meta, entity=stock, cohort="stock", part=part, channel=channel)
                    )
                )
    matched = [
        s
        for s in stocks
        if all(
            len(samples[(part, s)][1]) >= AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS
            for part in ["early", "late"]
        )
    ]
    assert "AAPL" in matched
    for cohort, part, group in [
        ("original", "whole", stocks),
        *[("matched", p, matched) for p in parts],
    ]:
        x = np.concatenate([samples[(part, s)][0] for s in group])
        y = np.concatenate([samples[(part, s)][1] for s in group])
        st = np.concatenate([samples[(part, s)][2] for s in group])
        labels = np.concatenate([np.full(len(samples[(part, s)][1]), s) for s in group])
        w = np.concatenate(
            [
                np.full(len(samples[(part, s)][1]), 1 / (len(group) * len(samples[(part, s)][1])))
                for s in group
            ]
        )
        assert (st >= 0).all()
        for j, channel in enumerate(AAPL_CHANNEL_DIAGNOSTICS_CHANNELS):
            rows = {}
            for state in AAPL_CHANNEL_DIAGNOSTICS_STATES:
                mask = (
                    np.ones(len(y), bool)
                    if state == "all"
                    else st == AAPL_CHANNEL_DIAGNOSTICS_STATES.index(state) - 1
                )
                r = aapl_channel_diagnostics_moments(x[mask, j], y[mask], w[mask])
                rows[state] = r
                within = between = xwithin = ywithin = 0.0
                thin = 0
                minn = len(y)
                for stock in group:
                    take = mask & (labels == stock)
                    q = float(w[take].sum() / r["mass"]) if r["mass"] else 0.0
                    n = int(take.sum())
                    thin += n < AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS
                    minn = min(minn, n)
                    sr = aapl_channel_diagnostics_moments(x[take, j], y[take], w[take])
                    wc = q * sr["covariance"] if n else 0.0
                    bc = (
                        q * (sr["x_mean"] - r["x_mean"]) * (sr["y_mean"] - r["y_mean"])
                        if n
                        else 0.0
                    )
                    within += wc
                    between += bc
                    xwithin += q * sr["x_variance"] if n else 0.0
                    ywithin += q * sr["y_variance"] if n else 0.0
                    poolstocks.append(
                        dict(
                            **meta,
                            cohort=cohort,
                            part=part,
                            channel=channel,
                            state=state,
                            stock=stock,
                            n=n,
                            supported=n >= AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS,
                            conditional_stock_weight=q,
                            within_covariance=wc,
                            between_covariance=bc,
                        )
                    )
                pool.append(
                    dict(
                        **meta,
                        cohort=cohort,
                        part=part,
                        channel=channel,
                        state=state,
                        stocks=",".join(group),
                        stock_count=len(group),
                        thin_stock_cells=thin,
                        min_stock_n=minn,
                        supported=r["n"] >= AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS and thin == 0,
                        within_stock_covariance=within,
                        between_stock_covariance=between,
                        within_stock_correlation=(
                            within / np.sqrt(xwithin * ywithin) if xwithin * ywithin > 0 else np.nan
                        ),
                        **r,
                    )
                )
            decomp.append(
                aapl_channel_diagnostics_state_decomp(
                    rows, dict(**meta, entity="POOL", cohort=cohort, part=part, channel=channel)
                )
            )
    return dict(
        thresholds=pd.DataFrame(thresholds),
        support=pd.DataFrame(support),
        stock_moments=pd.DataFrame(stats),
        pooled_moments=pd.DataFrame(pool),
        state_decomposition=pd.DataFrame(decomp),
        pool_stock_contributions=pd.DataFrame(poolstocks),
    )


def aapl_channel_diagnostics_sign(x: float) -> int:
    return int(np.sign(x)) if np.isfinite(x) and abs(x) > 1e-15 else 0


def aapl_channel_diagnostics_summaries(tables: dict) -> dict:
    rows = []
    for kind, name, keys in [
        ("stock", "stock_moments", ["fold", "phase", "stock", "channel", "state"]),
        ("pool", "pooled_moments", ["fold", "phase", "cohort", "channel", "state"]),
    ]:
        t = tables[name]
        t = t[t.part.isin(["early", "late"])]
        for key, g in t.groupby(keys):
            a = g.set_index("part").loc["early"]
            b = g.set_index("part").loc["late"]
            cv = "covariance" if kind == "stock" else "within_stock_covariance"
            rho = "correlation" if kind == "stock" else "within_stock_correlation"
            sgn = aapl_channel_diagnostics_sign(a[cv])
            supported = bool(a.supported and b.supported)
            rows.append(
                dict(
                    kind=kind,
                    **dict(zip(keys, key)),
                    early_n=a.n,
                    late_n=b.n,
                    supported=supported,
                    early_correlation=a[rho],
                    late_correlation=b[rho],
                    early_covariance=a[cv],
                    late_covariance=b[cv],
                    stable_sign=(
                        sgn if supported and sgn == aapl_channel_diagnostics_sign(b[cv]) else 0
                    ),
                )
            )
    stability = pd.DataFrame(rows)
    summary = []
    for phase in ["inner", "outer"]:
        for channel in AAPL_CHANNEL_DIAGNOSTICS_CHANNELS:
            for state in AAPL_CHANNEL_DIAGNOSTICS_STATES:
                z = stability[
                    stability.phase.eq(phase)
                    & stability.channel.eq(channel)
                    & stability.state.eq(state)
                ]
                a = z[z.kind.eq("stock") & z.stock.eq("AAPL")]
                pool = z[z.kind.eq("pool")]
                summary.append(
                    dict(
                        phase=phase,
                        channel=channel,
                        state=state,
                        AAPL_supported_windows=int(a.supported.sum()),
                        AAPL_positive_stable=int((a.stable_sign == 1).sum()),
                        AAPL_negative_stable=int((a.stable_sign == -1).sum()),
                        pool_supported_windows=int(pool.supported.sum()),
                        pool_positive_stable=int((pool.stable_sign == 1).sum()),
                        pool_negative_stable=int((pool.stable_sign == -1).sum()),
                    )
                )
    return dict(stability=stability, summary=pd.DataFrame(summary))


AAPL_PREDICTION_STOCKS = ("AAPL", "GOOG", "MA", "META", "MSFT", "NFLX", "NVDA", "V")


def aapl_prediction_data() -> tuple:
    frames = {
        s: pd.read_csv(f"Data/train/{s}.csv", parse_dates=["Dt"]) for s in AAPL_PREDICTION_STOCKS
    }
    banks = {}
    for s, f in frames.items():
        assert np.array_equal(f.Dt, frames["AAPL"].Dt)
        b = neural_sequence_bank(f)
        good = f[["Close", "Open", "High", "Low", "Volume", "Factor", "Div"]].notna().all(axis=1)
        good &= (f[["Close", "Open", "High", "Low", "Volume", "Factor"]] > 0).all(axis=1)
        b["valid"] = good.shift(1).rolling(40).sum().eq(40).to_numpy() & np.isfinite(b["y"])
        banks[s] = b
    return frames, banks


def aapl_prediction_eligible(banks: dict, fold: dict) -> list:
    inner, dev = neural_nested_indices(fold["fit"])
    # Stock selection never uses outer outcomes/validity; AAPL evaluation is fixed.
    return [
        s
        for s in AAPL_PREDICTION_STOCKS
        if banks[s]["valid"][inner].sum() >= 600 and banks[s]["valid"][dev].all()
    ]


def aapl_linear_control_features(x: np.ndarray) -> np.ndarray:
    return x[:, :, [0, 5]].reshape(len(x), 40).astype(float)


AAPL_TAIL_AUDIT_MODELS = ("local_channels", "grouped_local", "training_mean", "returns_ensemble")


AAPL_TAIL_AUDIT_GROUPS = ("all", "ordinary", "tail")


AAPL_TAIL_AUDIT_COMPONENTS = ("return_refit", "overnight", "intraday")


def aapl_tail_audit_threshold(bank: dict, idx: np.ndarray) -> tuple:
    valid = idx[bank["valid"][idx]]
    y = bank["y"][valid]
    mu = float(y.mean())
    q = float(np.quantile(abs(y - mu), 0.95, method="linear"))
    return mu, q, valid


def aapl_tail_audit_window(
    bank: dict,
    pred: pd.DataFrame,
    components: pd.DataFrame,
    fold: dict,
    phase: str,
    stage: str,
    idx: np.ndarray,
    test: np.ndarray,
) -> dict:
    mu, q, valid = aapl_tail_audit_threshold(bank, idx)
    meta = dict(fold=fold["name"], phase=phase, stage=stage)
    dates = bank["dates"][test].astype(str)
    y = bank["y"][test]
    tail = abs(y - mu) > q
    n = len(y)
    metric = []
    contrast = []
    attribution = []
    lookup = {}
    label = pd.DataFrame(
        dict(
            **meta,
            date=dates,
            target=y,
            train_mean=mu,
            threshold=q,
            absolute_deviation=abs(y - mu),
            tail=tail,
        )
    )
    th = pd.DataFrame(
        [
            dict(
                **meta,
                fit_n=len(valid),
                fit_first_row=int(valid[0]),
                fit_last_row=int(valid[-1]),
                train_mean=mu,
                threshold=q,
                score_n=n,
            )
        ]
    )
    for model in AAPL_TAIL_AUDIT_MODELS:
        g = (
            pred[
                pred.fold.eq(fold["name"])
                & pred.stage.eq(stage)
                & pred.model.eq(model)
                & pred.seed.eq(-1)
            ]
            .set_index("date")
            .loc[dates]
        )
        np.testing.assert_allclose(g.target, y, atol=1e-15)
        error = g.prediction.to_numpy() - y
        lookup[model] = error
        for group in AAPL_TAIL_AUDIT_GROUPS:
            mask = np.ones(n, bool) if group == "all" else tail if group == "tail" else ~tail
            ng = int(mask.sum())
            sse = float(np.sum(error[mask] ** 2))
            sae = float(np.sum(abs(error[mask])))
            metric.append(
                dict(
                    **meta,
                    model=model,
                    group=group,
                    n=ng,
                    total_n=n,
                    frequency=ng / n,
                    MSE=sse / ng if ng else np.nan,
                    MAE=sae / ng if ng else np.nan,
                    MSE_contribution=sse / n,
                    MAE_contribution=sae / n,
                    SSE=sse,
                    SAE=sae,
                    loss_share=sse / np.sum(error**2) if np.sum(error**2) > 0 else np.nan,
                )
            )
    for baseline in AAPL_TAIL_AUDIT_MODELS[1:]:
        e = lookup["local_channels"]
        b = lookup[baseline]
        for group in AAPL_TAIL_AUDIT_GROUPS:
            mask = np.ones(n, bool) if group == "all" else tail if group == "tail" else ~tail
            ng = int(mask.sum())
            ds = e[mask] ** 2 - b[mask] ** 2
            da = abs(e[mask]) - abs(b[mask])
            den = float(np.sum(b[mask] ** 2))
            contrast.append(
                dict(
                    **meta,
                    model="local_channels",
                    baseline=baseline,
                    group=group,
                    n=ng,
                    total_n=n,
                    conditional_MSE_difference=float(ds.mean()) if ng else np.nan,
                    conditional_MAE_difference=float(da.mean()) if ng else np.nan,
                    MSE_difference_contribution=float(ds.sum() / n),
                    MAE_difference_contribution=float(da.sum() / n),
                    relative_MSE_improvement=float(-ds.sum() / den) if den else np.nan,
                )
            )
    c = (
        components[components.fold.eq(fold["name"]) & components.stage.eq(stage)]
        .set_index("date")
        .loc[dates]
    )
    np.testing.assert_allclose(c.target, y, atol=1e-15)
    for component in AAPL_TAIL_AUDIT_COMPONENTS:
        d = c[component].to_numpy()
        allocation = 2 * lookup["grouped_local"] * d + d * c.total_delta.to_numpy()
        for group in AAPL_TAIL_AUDIT_GROUPS:
            mask = np.ones(n, bool) if group == "all" else tail if group == "tail" else ~tail
            ng = int(mask.sum())
            attribution.append(
                dict(
                    **meta,
                    component=component,
                    group=group,
                    n=ng,
                    total_n=n,
                    conditional_loss_attribution=float(allocation[mask].mean()) if ng else np.nan,
                    loss_attribution_contribution=float(allocation[mask].sum() / n),
                )
            )
    return dict(
        thresholds=th,
        labels=label,
        metrics=pd.DataFrame(metric),
        contrasts=pd.DataFrame(contrast),
        component_attribution=pd.DataFrame(attribution),
    )


def aapl_tail_audit_summarize(tables: dict) -> tuple:
    summary = []
    for (stage, baseline, group), g in tables["contrasts"].groupby(["stage", "baseline", "group"]):
        summary.append(
            dict(
                stage=stage,
                baseline=baseline,
                group=group,
                folds=len(g),
                supported_folds=int((g.n > 0).sum()),
                positive_folds=int((g.conditional_MSE_difference < -1e-15).sum()),
                mean_relative_MSE_improvement=float(g.relative_MSE_improvement.mean()),
                mean_conditional_MSE_difference=float(g.conditional_MSE_difference.mean()),
                mean_MSE_difference_contribution=float(g.MSE_difference_contribution.mean()),
                mean_MAE_difference_contribution=float(g.MAE_difference_contribution.mean()),
            )
        )
    summary = pd.DataFrame(summary)
    concentration = []
    for (stage, model), g in tables["metrics"].groupby(["stage", "model"]):
        tail = g[g.group.eq("tail")]
        allg = g[g.group.eq("all")]
        concentration.append(
            dict(
                stage=stage,
                model=model,
                mean_tail_frequency=float(tail.frequency.mean()),
                mean_tail_loss_share=float(tail.loss_share.mean()),
                ratio_equal_fold_tail_contribution_to_total=float(
                    tail.MSE_contribution.mean() / allg.MSE_contribution.mean()
                ),
                tail_days=int(tail.n.sum()),
                all_days=int(allg.n.sum()),
            )
        )
    flags = {}
    for stage in ["development", "outer"]:
        g = summary[summary.stage.eq(stage) & summary.baseline.eq("grouped_local")].set_index(
            "group"
        )
        ordinary = g.loc["ordinary"]
        tail = g.loc["tail"]
        checks = dict(
            ordinary_improves_at_least3periods=bool(ordinary.positive_folds >= 3),
            ordinary_mean_loss_lower=bool(ordinary.mean_MSE_difference_contribution < 0),
            tail_mean_loss_higher=bool(tail.mean_MSE_difference_contribution > 0),
            tail_penalty_exceeds_ordinary_gain=bool(
                tail.mean_MSE_difference_contribution
                > abs(ordinary.mean_MSE_difference_contribution)
            ),
        )
        flags[stage] = dict(checks=checks, pattern_supported=all(checks.values()))
    decision = dict(
        round=36,
        new_training=False,
        new_predictions=0,
        deployed_model_changed=False,
        model_promotion=False,
        diagnostic_patterns=flags,
        robust_loss_followup_motivated=bool(all(v["pattern_supported"] for v in flags.values())),
        interpretation="Descriptive fixed-threshold audit, no subgroup selection or significance claim. Robust-loss motivation requires the ordinary-benefit/tail-penalty pattern in both development and outer. Even if true, original MSE must validate any later training.",
    )
    return dict(summary=summary, concentration=pd.DataFrame(concentration)), decision


def rl_experiment_digest(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rl_experiment_write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rl_experiment_summarize(out: Path, protocol: dict, reports: list[dict]) -> dict:
    folders = [out / f["name"] for f in protocol["folds"]]
    tables = {}
    for name in [
        "fold_metrics",
        "daily_actions",
        "cost_lag_sensitivity",
        "tabular_coverage",
        "learning_curves",
        "regime_diagnostics",
        "training_resources",
    ]:
        parts = []
        for folder in folders:
            frame = read_experiment_table("rl", f"{folder.name}/{name}.csv")
            if "fold" not in frame:
                frame["fold"] = folder.name
            parts.append(frame)
        tables[name] = pd.concat(parts, ignore_index=True)
        tables[name].to_csv(out / f"{name}.csv", index=False)
    m, d, s = tables["fold_metrics"], tables["daily_actions"], tables["cost_lag_sensitivity"]

    def matrix(family: str, cost: int = 5) -> np.ndarray:
        frame = s[s.family.eq(family) & s.cost_bp.eq(cost) & s.extra_lag.eq(0)]
        return (
            frame.pivot(index="fold", columns="seed", values="annualized_CE")
            .sort_index()
            .to_numpy()
        )

    gates = []
    for kind in ["linear_q_replay", "dqn_replay"]:
        gates.append(
            dict(
                family=kind,
                **rl_research_gate(
                    matrix(kind),
                    matrix("tabular_q_original"),
                    matrix("trend20_vol15")[:, 0],
                    matrix(kind, 10),
                    matrix("tabular_q_original", 10),
                    matrix("trend20_vol15", 10)[:, 0],
                    protocol["research_gate"],
                ),
            )
        )
    pairs, aggregate = [], []
    comparisons = [
        ("linear_q_replay", "trend20_vol15"),
        ("dqn_replay", "trend20_vol15"),
        ("linear_q_replay", "tabular_q_original"),
        ("dqn_replay", "tabular_q_original"),
        ("dqn_replay", "linear_q_replay"),
    ]
    for challenger, baseline in comparisons:
        fold_deltas = []
        for folder in folders:
            period = d[d.fold.eq(folder.name)]
            seed_deltas = []
            for seed in protocol["seeds"]:
                a = (
                    period[period.family.eq(challenger) & period.seed.eq(seed)]
                    .set_index("date")
                    .sort_index()
                )
                b = (
                    period[
                        period.family.eq(baseline)
                        & period.seed.eq(seed if baseline in protocol["families"] else -1)
                    ]
                    .set_index("date")
                    .sort_index()
                )
                assert a.index.equals(b.index)
                delta = 252 * (a.daily_utility - b.daily_utility).to_numpy()
                low, high = paired_ci(delta)
                pairs.append(
                    dict(
                        fold=folder.name,
                        challenger=challenger,
                        baseline=baseline,
                        seed=seed,
                        mean_CE_difference=float(delta.mean()),
                        CI_low=low,
                        CI_high=high,
                    )
                )
                seed_deltas.append(delta)
            fold_deltas.append(np.mean(seed_deltas, axis=0))
        low, high = volatility_strategy_equal_fold_ci(fold_deltas)
        aggregate.append(
            dict(
                challenger=challenger,
                baseline=baseline,
                mean_CE_difference=float(np.mean([x.mean() for x in fold_deltas])),
                CI_low=low,
                CI_high=high,
            )
        )
    pd.DataFrame(pairs).to_csv(out / "paired_intervals.csv", index=False)
    pd.DataFrame(aggregate).to_csv(out / "aggregate_intervals.csv", index=False)
    pd.DataFrame(gates).to_csv(out / "gate_results.csv", index=False)
    family = m.groupby(["family", "fold"]).annualized_CE.median().unstack()
    family["equal_fold_mean"] = family.mean(axis=1)
    family.to_csv(out / "family_summary.csv")
    decision = dict(
        round="4A",
        experiment="R4A-RL",
        protocol_sha256=rl_experiment_digest(out / "protocol.json"),
        fold_reports=reports,
        total_runtime_seconds=sum(r["runtime_seconds"] for r in reports),
        new_fits=sum(r["new_fits"] for r in reports),
        original_q_replays=sum(r["original_q_replays"] for r in reports),
        sample_evaluated=False,
        deployed_model_changed=False,
        stable_model_round=1,
        research_gate_passers=[r["family"] for r in gates if r["passes_research_gate"]],
        gate_results=gates,
    )
    rl_experiment_write_json(out / "decision.json", decision)
    print(family.to_string(), flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    return decision


def rl_experiment_run(output_dir: str, fold_records: dict, reuse: bool = True) -> dict:
    """Load recorded fold results and regenerate aggregate tables.

    Run All uses the saved predictions and training records; it does not
    require precomputed aggregate CSVs or a separate verification suite.
    """
    if not reuse:
        raise ValueError(
            "This submission reader replays frozen fits; it is not a historical CLI training driver."
        )
    torch.set_num_threads(1)
    out = Path(output_dir)
    protocol = json.loads((out / "protocol.json").read_text())
    reports = []
    for declared in protocol["folds"]:
        folder = out / declared["name"]
        cache = fold_records[declared["name"] + "/manifest.json"]
        reports.append(cache["report"])
        print("Loaded frozen fold:", declared["name"], flush=True)
    assert len(reports) == 4
    return rl_experiment_summarize(out, protocol, reports)


def neural_experiment_digest(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def neural_experiment_write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def neural_experiment_summarize(out: Path, protocol: dict, fold_reports: list[dict]) -> dict:
    folders = [out / row["name"] for row in protocol["folds"]]
    predictions = pd.concat(
        [
            read_experiment_table("neural", f"{p.name}/predictions.csv", parse_dates=["date"])
            for p in folders
        ],
        ignore_index=True,
    )
    curves = pd.concat(
        [
            read_experiment_table("neural", f"{p.name}/learning_curves.csv").assign(fold=p.name)
            for p in folders
        ],
        ignore_index=True,
    )
    selections = pd.concat(
        [
            read_experiment_table("neural", f"{p.name}/selected_config.csv").assign(fold=p.name)
            for p in folders
        ],
        ignore_index=True,
    )
    metrics, paired, groups = [], [], []
    baseline_names = ["zero", "training_mean", "AR1", "Ridge_flat120"]
    for (fold, name, seed), group in predictions.groupby(["fold", "model", "seed"], sort=False):
        y, pred = group.target.to_numpy(), group.prediction.to_numpy()
        row = dict(
            fold=fold,
            model=name,
            seed=int(seed),
            n=len(y),
            **neural_diagnostics(y, pred, float(group.train_mean.iloc[0])),
        )
        for baseline in baseline_names:
            base = predictions.loc[predictions.fold.eq(fold) & predictions.model.eq(baseline)]
            assert np.array_equal(base.date.to_numpy(), group.date.to_numpy())
            base_loss = (base.target.to_numpy() - base.prediction.to_numpy()) ** 2
            difference = (y - pred) ** 2 - base_loss
            row["relative_MSE_vs_" + baseline] = float(np.mean((y - pred) ** 2) / base_loss.mean())
            if name != baseline:
                low, high = rm.paired_ci(difference)
                paired.append(
                    dict(
                        fold=fold,
                        model=name,
                        seed=int(seed),
                        baseline=baseline,
                        mean_loss_difference=float(difference.mean()),
                        CI_low=low,
                        CI_high=high,
                    )
                )
        metrics.append(row)
        tags = {
            "year": group.date.dt.year.astype(str).to_numpy(),
            "past_volatility": np.where(
                group.past_vol.to_numpy() >= 0.02, "high_ge_2pct", "low_lt_2pct"
            ),
        }
        for dimension, values in tags.items():
            for value in np.unique(values):
                mask = values == value
                groups.append(
                    dict(
                        fold=fold,
                        model=name,
                        seed=int(seed),
                        dimension=dimension,
                        group=value,
                        n=int(mask.sum()),
                        MSE=float(np.mean((y[mask] - pred[mask]) ** 2)),
                        mean_baseline_MSE=float(
                            np.mean((y[mask] - group.train_mean.to_numpy()[mask]) ** 2)
                        ),
                    )
                )
    metrics = pd.DataFrame(metrics)
    gates = []
    for name in protocol["neural"]["kinds"]:
        median = metrics.loc[metrics.model.eq(name)].groupby("fold").MSE.median()
        ratios = []
        for baseline in ["zero", "training_mean"]:
            base = metrics.loc[metrics.model.eq(baseline)].set_index("fold").MSE
            ratios.append((median / base).to_numpy())
        gates.append(dict(model=name, **neural_research_gate(*ratios, protocol["research_gate"])))
    aggregate_intervals = []
    for name in predictions.model.unique():
        for baseline in baseline_names:
            if name == baseline:
                continue
            differences = []
            for folder in folders:
                section = predictions.loc[predictions.fold.eq(folder.name)]
                candidate = section.loc[section.model.eq(name)].copy()
                candidate["loss"] = (candidate.target - candidate.prediction) ** 2
                # Average seed LOSSES (not predictions); no unregistered ensemble.
                losses = candidate.groupby("date").loss.mean()
                base = section.loc[section.model.eq(baseline)].set_index("date").sort_index()
                baseline_loss = (base.target - base.prediction) ** 2
                differences.append((losses - baseline_loss).to_numpy())
            low, high = volatility_strategy_equal_fold_ci(differences)
            aggregate_intervals.append(
                dict(
                    model=name,
                    baseline=baseline,
                    mean_loss_difference=float(np.mean([a.mean() for a in differences])),
                    CI_low=low,
                    CI_high=high,
                )
            )
    predictions.to_csv(out / "oof_predictions.csv", index=False)
    metrics.to_csv(out / "fold_seed_metrics.csv", index=False)
    curves.to_csv(out / "learning_curves.csv", index=False)
    selections.to_csv(out / "selected_config.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired_intervals.csv", index=False)
    pd.DataFrame(groups).to_csv(out / "group_diagnostics.csv", index=False)
    pd.DataFrame(gates).to_csv(out / "gate_results.csv", index=False)
    pd.DataFrame(aggregate_intervals).to_csv(out / "aggregate_intervals.csv", index=False)
    summary = (
        metrics.groupby(["model", "fold"])[
            ["MSE", "relative_MSE_vs_zero", "relative_MSE_vs_training_mean"]
        ]
        .median()
        .groupby("model")
        .mean()
    )
    summary.to_csv(out / "family_summary.csv")
    decision = dict(
        round=3,
        experiment="R3-FAIR",
        protocol_sha256=neural_experiment_digest(out / "protocol.json"),
        sample_evaluated=False,
        deployed_model_changed=False,
        stable_model_round=1,
        research_gate_passers=[r["model"] for r in gates if r["passes_research_gate"]],
        gate_results=gates,
        fold_reports=fold_reports,
        total_training_seconds=sum(r["runtime_seconds"] for r in fold_reports),
        inner_nn_fits=sum(r["inner_nn_fits"] for r in fold_reports),
        outer_nn_refits=sum(r["outer_nn_refits"] for r in fold_reports),
    )
    neural_experiment_write_json(out / "decision.json", decision)
    print(summary.to_string(), flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    return decision


def neural_experiment_run(output_dir: str, fold_records: dict, reuse: bool = True) -> dict:
    """Load recorded fold results and regenerate aggregate tables.

    Run All uses the saved predictions and training records; it does not
    require precomputed aggregate CSVs or a separate verification suite.
    """
    if not reuse:
        raise ValueError(
            "This submission reader replays frozen fits; it is not a historical CLI training driver."
        )
    torch.set_num_threads(1)
    out = Path(output_dir)
    protocol = json.loads((out / "protocol.json").read_text())
    reports = []
    for declared in protocol["folds"]:
        folder = out / declared["name"]
        cache = fold_records[declared["name"] + "/manifest.json"]
        reports.append(cache["report"])
        print("Loaded frozen fold:", declared["name"], flush=True)
    assert len(reports) == 4
    return neural_experiment_summarize(out, protocol, reports)


run_research = SimpleNamespace(run=classical_experiment_run)


run_volatility_round = SimpleNamespace(run=volatility_experiment_run)


run_neural_round = SimpleNamespace(run=neural_experiment_run)


aapl_prediction_research = SimpleNamespace(
    data=aapl_prediction_data, nr=neural_research, rm=research_models
)


aapl_linear_control = SimpleNamespace(features=aapl_linear_control_features)


aapl_training_diagnostics = SimpleNamespace(calculate=aapl_training_diagnostics_calculate)


aapl_channel_diagnostics = SimpleNamespace(
    MIN_ROWS=AAPL_CHANNEL_DIAGNOSTICS_MIN_ROWS,
    summaries=aapl_channel_diagnostics_summaries,
    window=aapl_channel_diagnostics_window,
)


aapl_tail_audit = SimpleNamespace(
    summarize=aapl_tail_audit_summarize, window=aapl_tail_audit_window
)


run_rl_round = SimpleNamespace(run=rl_experiment_run)
