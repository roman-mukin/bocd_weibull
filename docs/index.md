# bocd_weibull

Detect changes as samples arrive and estimate how soon the next change may
occur. A Weibull hazard lets the probability of a change rise or fall with
segment age. A constant hazard gives the geometric-duration baseline.

## Install from the project directory

```sh
python -m pip install .
```

## Quick start

The example streams two Gaussian regimes and prints the inferred boundary
and the probability of another change within ten samples.

```python
import numpy as np

from bocd_weibull import BOCPD, GaussianUnknownMean, WeibullHazard, prob_change_within

rng = np.random.default_rng(812)
# The mean shifts at index 50.
data = np.repeat([0.0, 3.0], 50) + rng.normal(0, 0.3, size=100)

detector = BOCPD(
    GaussianUnknownMean(mu0=0, prior_variance=9, observation_variance=0.09),
    WeibullHazard(scale=50, shape=2),
    max_run_length=100,
)

for index, sample in enumerate(data):
    step = detector.update(sample)
    # Score the boundary immediately before this sample.
    if (step.previous_change_probability or 0) > 0.6:
        print(f"Boundary before sample {index}")
print(f"P(change within 10 steps) = {prob_change_within(detector, 10):.3f}")
```

See the [tutorials](tutorials.md) for counts, fitting, and forecast examples.
The [theory](theory.md) explains how boundary probabilities are indexed.
