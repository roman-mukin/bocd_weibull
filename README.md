# bocd_weibull

`bocd_weibull` is a Python package under development for Bayesian online
change-point detection with an age-dependent Weibull hazard. It targets
reliability engineers and data scientists monitoring sequential measurements.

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
```

## License

MIT. See [LICENSE](LICENSE).
