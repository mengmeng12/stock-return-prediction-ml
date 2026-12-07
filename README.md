# Predicting next-day stock returns, honestly

Final project for a graduate machine learning course, Fall 2026. The required task is to predict AAPL's next-day simple return from prices up to the previous day, with GRU, LSTM and causal-CNN models, an honest 2024 test year, and a final model that runs offline one day at a time on a hidden later period. The optional part asks what, if anything, can be turned into a cost-aware trading decision.

## Findings

- **Return forecasts do not beat simple baselines.** On the 252 trading days of 2024 the frozen CNN has an MSE of 2.10e-4, against 2.05e-4 for predicting zero and 2.03e-4 for the historical mean. Paired block-bootstrap intervals exclude zero in the baselines' favor.
- **Risk is more predictable than the mean.** Volatility and tail forecasts show more consistent gains than conditional-mean forecasts, but better risk accuracy does not automatically become better strategy utility.
- **The primary strategy does not beat buy-and-hold.** A trend and volatility long/cash rule, fixed before 2024, earns a net risk-adjusted utility of 0.044 against 0.164 for buy-and-hold (interval for the difference −0.36 to +0.15), with 11 completed trades. Its cumulative return is 8.3% against 30.7%, with a maximum drawdown of 9.6%. Applied unchanged to the other 13 tickers, its development-period edge on AAPL does not generalize.
- **A small pretrained language model adds nothing here.** A SmolLM2 numeric adapter shows no advantage over a randomly initialized backbone or a GRU with a matched trainable budget, and a before/after-checkpoint comparison shows no sign of memorized prices.

Every experiment, failed ones included, stays in the notebook with its hypothesis, budget and the decision it led to.

## What is in the notebook

| Part | Question |
|---|---|
| 2 | The full eight-step ML recipe for the required regression: data checks and corporate actions, causal features, baselines, GRU/LSTM/CNN with declared hypotheses and matched budgets, error analysis, the frozen 2024 test |
| 3 | From return forecasts to risk-aware exposure decisions; the frozen primary rule on other tickers |
| 4 | Where forecast error comes from: shared-stock training, pooling, ablations, loss decomposition, statistical power, seed sensitivity |
| 5 | Reinforcement learning: state, action, costs and how much results depend on exposure |
| 6 | SmolLM2 numeric representations, a budget-matched GRU control and a memorization check |
| 7 | Mapping forecasts to positions: shrinkage, discrete positions, coarse probabilities, risk budgets |
| 8 | Conditional risk and economic mechanisms: robust loss, tail information, calibration, market-relative features, trading costs |

## Repository

```text
Stock_Prediction_Assignment.ipynb   main notebook, with outputs
final_model.py, final_model.npz     standalone offline model: predict_next(history)
strategy_model.py                   the primary long/cash rule and its metric test
research_models.py, notebook_models.py, notebook_experiments.py
                                    models and experiment code called by the notebook
research_config.json                frozen research protocol (folds, gaps, costs)
*_evidence.npz, experiments/        saved tables and records behind the notebook
```

## Running it

```sh
python -m pip install -r requirements.txt
```

The daily price data (14 tickers, 2005–2024) and two evaluation scripts were provided by the course and are not redistributed here, so the notebook cannot be re-run from this repository alone. The notebook is saved with all outputs. `final_model.py` needs only NumPy, pandas and PyTorch: `predict_next(history)` takes a dict of ticker to daily OHLCV DataFrame with rows up to day *t−1* and returns AAPL's predicted simple return for day *t*.
