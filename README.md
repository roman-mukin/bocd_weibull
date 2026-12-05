# bocd_weibull

`bocd_weibull` provides Bayesian online change-point detection for univariate
streams. It supports constant and age-dependent Weibull hazards, Gaussian and
count observations, hazard fitting, and forecasts of the next boundary.

Start with the [quick start](docs/index.md) and the four [tutorials](docs/tutorials.md).
The [theory](docs/theory.md) describes the model assumptions and recursion.

## Development setup

Run these commands from the project directory with Python 3.10 or newer and
`uv` installed.

```sh
uv sync --all-extras
uv run python -c 'import bocd_weibull; print(bocd_weibull.__version__)'
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run mkdocs serve
```

## License

MIT. See [LICENSE](LICENSE).
