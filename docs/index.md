# bocd_weibull

`bocd_weibull` detects change points in a signal as samples arrive. It has
two main applications:

1. **Signal averaging.** After a change, the estimate of the current level
   starts again from the new samples instead of mixing the old and new
   levels as a moving average does. See
   [estimating the current level](theory.md#estimating-the-current-level).
2. **Prognostics and health management.** The detector gives the
   probability that a device has started to degrade and dates the start. A
   Weibull hazard on the device's age carries its lifetime model, which
   matters most for reliable devices that degrade late and slowly. See
   [a lifetime model for a reliable device](theory.md#a-lifetime-model-for-a-reliable-device).

The start of degradation can begin a degradation or remaining-useful-life
model; the package does not predict remaining useful life itself. See
[the role of change detection in prognostics](theory.md#role-in-prognostics).

## Install from the project directory

```sh
python -m pip install .
```

## Quick start

The example streams two Gaussian regimes. It raises an alert when a new
segment has probably begun within the last ten samples, dates the start of
that segment, and prints the probability of another change within ten
samples.

```python
import numpy as np

from bocd_weibull import BOCD, GaussianUnknownMean, WeibullHazard, prob_change_within

rng = np.random.default_rng(812)
# The mean shifts at index 50.
data = np.repeat([0.0, 3.0], 50) + rng.normal(0, 0.3, size=100)

detector = BOCD(
    GaussianUnknownMean(mu0=0, prior_variance=9, observation_variance=0.09),
    WeibullHazard(scale=50, shape=2),
    max_run_length=100,
)

alarm = False
for index, sample in enumerate(data):
    step = detector.update(sample)
    # Probability that a new segment began within the last 10 samples.
    probability = step.recent_change_probability(10)
    if probability > 0.9 and not alarm:
        start = index - int(np.argmax(step.run_length_posterior[:10]))
        print(f"Change detected at sample {index}; segment starts at sample {start}")
    alarm = probability > 0.9
print(f"P(change within 10 steps) = {prob_change_within(detector, 10):.3f}")
```

Choose the window and threshold on data without changes so the false-alarm
rate suits the application. See the [theory](theory.md#alerts) for the
trade-off.

A ten-sample window suits abrupt shifts like this one, which the detector
confirms within a few samples. A slow drift is confirmed later, after its
start has left a short window, so the windowed alert can miss it. For
gradual degradation, alert on `change_since_start_probability()` instead.
See [gradual degradation](theory.md#gradual-degradation) and the
[tutorial](tutorials.md#detect-slow-degradation).

See the [tutorials](tutorials.md) for counts, fitting, and forecast examples.
The [theory](theory.md) explains how run lengths and change probabilities are
indexed.
