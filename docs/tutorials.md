# Tutorials

Run the examples from the project directory after `uv sync --all-extras`.
Each script generates its own synthetic data with a fixed seed.

<!-- fmt:off -->

## Detect a shift in a Gaussian signal

Run `uv run python examples/mean_shift.py`. To generate a run-length heatmap,
run `uv run python examples/mean_shift.py --output mean_shift.png` with the
`plot` extra installed.

```python
--8<-- "examples/mean_shift.py"
```

## Detect a change in counts

Run `uv run python examples/poisson_counts.py`. The Poisson model assumes
equal exposure in every observation period.

```python
--8<-- "examples/poisson_counts.py"
```

## Estimate the hazard parameters

Run `uv run python examples/fit_hazard.py`. This example fits the Weibull
hazard using observations with unknown boundaries and checks the optimizer's
status before reporting uncertainty.

```python
--8<-- "examples/fit_hazard.py"
```

## Forecast the next change

Run `uv run python examples/forecast.py`. The forecast returns a probability
for each future step, a cumulative probability, and the remaining tail.

```python
--8<-- "examples/forecast.py"
```

<!-- fmt:on -->
