# Python change-point packages

These packages share some terminology and have different model assumptions
and APIs. The versions and features below come from the project listings or
linked upstream documentation.

| Project | Documented scope |
| --- | --- |
| `bocd_weibull` 0.1.0 | Univariate streaming BOCPD with constant or Weibull segment durations, three conjugate observation models, hazard estimates with standard errors, and residual-time forecasts. |
| `bocd` 0.1.2 | Python implementation of Adams–MacKay BOCPD with example notebooks. [PyPI](https://pypi.org/project/bocd/0.1.2/) |
| `bocpd` 0.0.4 | Bayesian change-point detection project with univariate and multivariate demonstrations in its repository. [PyPI](https://pypi.org/project/bocpd/0.0.4/) · [Upstream repository](https://github.com/phamquiluan/BOCPD) |
| `bayesian-changepoint-detection` 0.2.dev1 | Historical NumPy release of a project with online and offline detection. Its maintained successor, `bayesian-changepoint`, documents univariate and multivariate models and uses PyTorch. [Historical release](https://pypi.org/project/bayesian-changepoint-detection/0.2.dev1/) · [Upstream package history](https://github.com/hildensia/bayesian_changepoint_detection#package-names) |

Use the [model and duration assumptions](theory.md) to assess whether
`bocd_weibull` is appropriate for your data. Exact hazard fitting is quadratic
in series length and the library accepts one scalar observation per step.
