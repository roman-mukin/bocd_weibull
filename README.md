# bocd_weibull

`bocd_weibull` is a Python package for Bayesian online change-point
detection (BOCD) in a single signal. It has two main applications.

1. **Signal averaging.** BOCD finds the change points of a noisy signal and
   estimates the current level mainly from the samples after the last
   change. After a step it starts a new average, where a moving average
   mixes the old and the new level.
2. **Prognostics and health management (PHM).** BOCD finds the point after
   which a device starts to degrade. This matters most for highly reliable
   devices that degrade slowly, where a small change comes late in a long
   healthy life. A Weibull hazard on the device's age lets the detector use
   the device's lifetime model.

The package handles Gaussian data and counts, fits the hazard to data,
dates the start of a change with a credible interval and forecasts the next
change. Its only dependencies are NumPy and SciPy.

## Signal averaging

![A stream with four steps tracked by a moving average of the last 10
samples and by BOCD, and the weight each gives to past
samples](docs/assets/moving_average_demo.gif)

A moving average has a fixed window. A short window follows a step quickly
but stays noisy, and a long one is smooth but lags. BOCD weights each past
sample by the probability that it belongs to the current segment, so its
window grows during a segment and restarts after a change (right panel of
the animation).

Over 200 simulated streams with steps of 1.5 to 3 noise sd, the
root-mean-square error of the level was 0.43 sd for BOCD and 0.55 sd for the
best moving average, over 6 samples. A 5-sample average was slightly more
accurate three to six samples after a step. From 20 samples on, BOCD's error
was 0.21–0.23 sd, as low as a 20-sample average. The streams follow BOCD's
model, Gaussian noise of known size. The
[theory](docs/theory.md#estimating-the-current-level) gives the estimate and
the error at each distance from a step, and
[`examples/moving_average_animation.py`](examples/moving_average_animation.py)
computes both.

## Degradation onset

![One simulated device that starts to degrade late in life: its health
indicator, BOCD's probability that degradation has started, the prior
probability of degradation by each age, each detector's alarm, and the
median delays over 200 simulated devices](docs/assets/bocd_demo.gif)

The simulated device starts to degrade at age 2000, after which its mean
drifts by 0.005 noise sd per sample. Its lifetime model, a Weibull law with
scale 1800 and shape 4, gives a 78% probability that degradation has started
by age 2000. A constant hazard with the same mean onset age gives 71%. Each
detector's threshold gives it a 5% chance of a false alarm before an onset
drawn from the lifetime model. On this device BOCD with the Weibull hazard
alarmed 95 samples after the onset, and the other detectors needed 135 to
385. The device is the first seed on which every detector's delay falls
within its interquartile range in the study below.

Median delay in samples at the same 5% risk, from
[`benchmarks/onset/lifetime.py`](benchmarks/onset/lifetime.py):

| Onset age | BOCD, Weibull hazard | BOCD, constant hazard | CUSUM | 3σ rule |
|---|---|---|---|---|
| Drawn from the lifetime model | **118** | 126 | 140 | 354 |
| 2000 | **110** | 126 | 146 | 361 |
| 500, which the model gives 0.6% | 146 | **131** | 142 | 357 |

Without this calibration, BOCD's documented threshold of 0.99 raised a false
alarm before the onset on 1% of the devices. The textbook thresholds of the
3σ rule (3 sd) and CUSUM (*h* = 5) raised one on 73–81%.

To use a lifetime model, put the Weibull hazard on the device clock:

```python
import numpy as np

from bocd_weibull import BOCD, GaussianUnknownMean, WeibullHazard

rng = np.random.default_rng(0)
signal = rng.normal(size=2400)
signal[2000:] += 0.005 * np.arange(1, 401)  # Degradation starts at age 2000.

detector = BOCD(
    GaussianUnknownMean(mu0=0, prior_variance=9, observation_variance=1),
    WeibullHazard(scale=1800, shape=4),  # Lifetime model of the onset age.
    clock="device",
    device_age=0,  # Age of the device at the first sample.
)
for age, sample in enumerate(signal):
    step = detector.update(sample)
    if step.change_since_start_probability() > 0.99:
        print(f"Degradation detected at age {age}")
        break
```

### Why a Weibull hazard

A constant hazard gives a new device and an old one the same chance of
starting to degrade. A Weibull hazard with a shape above one makes early
onsets unlikely and late ones likely. With `clock="device"` it follows the
age of the device instead of the time since the last change, and
`device_age` sets the age at the first sample if monitoring starts on a used
device.

The gain comes from when the false alarms happen. Before age 1000 a healthy
device had a 0.5% chance of a false alarm with the Weibull hazard and
2.7–3.6% with the other detectors, so the Weibull detector can be more
sensitive at the ages when most onsets occur. Devices that do not follow the
model pay for it. An early onset is found later (last row of the table), and
a device that outlives its model collects more false alarms: 17.6% before
age 2500, against 6.8–7.7%. The model should describe when degradation
starts, not when the device fails. `fit_weibull_durations` fits it to the
onset ages of a fleet, with devices that are still healthy as censored data.

### Limits

- In a study of linear drifts, a CUSUM tuned to a half-sd shift came within
  4–13% of BOCD, but that tuning needs the drift rate in advance.
- On NASA's C-MAPSS turbofan data, whose degradation accelerates, a CUSUM
  tuned to a one-sd shift alarmed first on 82 of 100 engines.
- On real bearing vibration, run-in, restarts and spikes triggered every
  detector.
- BOCD dates a step accurately but dates a slow drift late, about halfway
  between the onset and the alarm.

The [benchmark](benchmarks/onset/README.md) has the details.

## Documentation

- [Quick start](docs/index.md)
- [Tutorials](docs/tutorials.md)
- [Theory](docs/theory.md)
- [Comparison with other Python packages](docs/comparison.md)
- [Benchmarks on public run-to-failure data and simulations](benchmarks/onset/README.md)

## Installation

With Python 3.10 or newer, from GitHub:

```sh
python -m pip install "bocd_weibull @ git+https://github.com/roman-mukin/bocd_weibull"
```

or from a clone of the repository:

```sh
python -m pip install .            # the detector
python -m pip install ".[plot]"    # with the plotting helpers
```

## Development

```sh
uv sync --all-extras
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run mkdocs serve
```

## Citation

The method is described in this paper:

> Mukin, R., Hencken, K., & Cilibrasi, M. (2026). Bayesian Online Changepoint
> Detection Algorithm for Degradation Monitoring and Prognostics of Electrical
> Devices. *PHM Society European Conference*, *9*(1), 1–10.
> https://doi.org/10.36001/phme.2026.v9i1.4973

To cite this software, reference it separately:

> Mukin, R. (2026). *bocd_weibull: Bayesian online change-point detection
> with a Weibull hazard* (Version 0.1.0) [Computer software]. GitHub.
> https://github.com/roman-mukin/bocd_weibull

```bibtex
@article{mukin2026bocd,
  author  = {Mukin, R. and Hencken, K. and Cilibrasi, M.},
  title   = {Bayesian Online Changepoint Detection Algorithm for Degradation
             Monitoring and Prognostics of Electrical Devices},
  journal = {PHM Society European Conference},
  volume  = {9},
  number  = {1},
  pages   = {1--10},
  year    = {2026},
  doi     = {10.36001/phme.2026.v9i1.4973}
}

@software{mukin2026bocdweibull,
  author  = {Mukin, Roman},
  title   = {bocd\_weibull: Bayesian online change-point detection with a
             Weibull hazard},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/roman-mukin/bocd_weibull}
}
```

[CITATION.cff](CITATION.cff) holds the same references for GitHub's "Cite
this repository" button.

## License

MIT. See [LICENSE](LICENSE).
