# Python change-point packages

Several other Python packages implement Bayesian change-point detection.
The table lists what each one documents at the version shown, taken from its
PyPI listing or its upstream documentation.

| Project | Documented scope |
| --- | --- |
| `bocd_weibull` 0.1.0 | Univariate streaming BOCD with constant or Weibull hazards on a run-length or device-age clock, three conjugate observation models, missing samples, hazard estimates with confidence intervals, and residual-time forecasts. |
| `bocd` 0.1.2 | Python implementation of Adams–MacKay BOCD with example notebooks. [PyPI](https://pypi.org/project/bocd/0.1.2/) |
| `bocpd` 0.0.4 | Bayesian change-point detection project with univariate and multivariate demonstrations in its repository. [PyPI](https://pypi.org/project/bocpd/0.0.4/) · [Upstream repository](https://github.com/phamquiluan/BOCPD) |
| `bayesian-changepoint-detection` 0.2.dev1 | Historical NumPy release of a project with online and offline detection. Its maintained successor, `bayesian-changepoint`, documents univariate and multivariate models and uses PyTorch. [Historical release](https://pypi.org/project/bayesian-changepoint-detection/0.2.dev1/) · [Upstream package history](https://github.com/hildensia/bayesian_changepoint_detection#package-names) |

Read the [theory](theory.md) to judge whether the assumptions of
`bocd_weibull` fit your data. Two practical limits: exact hazard fitting
needs time and memory quadratic in the series length, and the detector takes
one scalar observation per step.
