# Tutorials

Run the examples from the project directory after `uv sync --all-extras`.
Each script generates its own synthetic data with a fixed seed.

<!-- fmt:off -->

## Detect late degradation with a lifetime model

Run `uv run python examples/demo_animation.py --png device.png --gif device.gif`
with the `plot` extra installed. The script simulates a reliable device. Its
lifetime model, a Weibull law with scale 1800 and shape 4 for the age at
which degradation starts, puts 9% of onsets before age 1000 and 78% before
age 2000. This device starts to degrade at age 2000, after which its mean
drifts upward by 0.005 noise standard deviations per sample. Four detectors
read the same signal, standardized with its first 100 samples: the 3σ rule,
CUSUM with the textbook reference value *k* = ½, and BOCD with a constant
hazard or with the Weibull law as its hazard on the device clock. Each uses
a threshold that gives it a 5% probability of a false alarm before an onset
drawn from the lifetime model.

![A reliable device that degrades late in life, followed by four
detectors](assets/bocd_demo.gif)

Read the panels from top left:

- **Health indicator.** The grey line is the signal and the black line its
  true mean. The shaded ages appear enlarged in the alarm panel.
- **BOCD: probability that degradation has started.** The probability of a
  change after the first 100 samples, with each hazard, against its
  threshold. Before about age 1000 the Weibull hazard keeps the probability
  lower, because the lifetime model says degradation is unlikely then.
- **Prior.** The probability that degradation has started by each age under
  the lifetime model, and under a constant hazard with the same mean onset
  age. The dots follow the device's age. The lifetime model's curve
  overtakes the other at about age 1860, and at the onset it reads 0.78
  against 0.71.
- **Alarms.** Each detector's alarm (filled) and the onset it reports
  (open), with the delay after the true onset. The band is BOCD's 90%
  interval for the onset.
- **Median delay over 200 simulated devices.** The same comparison repeated
  by `benchmarks/onset/lifetime.py` on devices with the same onset age, with
  the interquartile range. The device in the animation is the first seed on
  which every detector's delay falls within that range.

The figure saved with `--png` shows the device's whole life:

![The device's whole life with every detector's alarm](assets/bocd_demo.png)

The settings and the detectors are below. The rest of
`examples/demo_animation.py` draws the figures. The
[theory](theory.md#a-lifetime-model-for-a-reliable-device) discusses the
results and the cost of a wrong lifetime model.

```python
--8<-- "examples/demo_animation.py:settings"

--8<-- "examples/demo_animation.py:detectors"
```

## Watch the detector work

Run `uv run python examples/run_length_animation.py --png demo.png --gif demo.gif`
with the `plot` extra installed. The stream has four mean shifts of 1.8 to
2.9 noise standard deviations. Its segment lengths come from the Weibull
hazard that the detector uses.

![Animation of the detector](assets/run_length_demo.gif)

Read the panels from top left:

- **Observations.** The grey line is the data and the orange step is the true
  segment mean. A blue triangle marks the start of each new segment as dated
  by an alert.
- **Run-length posterior.** Column `t` is `P(r_t = r | x_1..t)` on a log
  colour scale. Within a segment the mass climbs one step per sample along a
  diagonal. After a change it drops back to zero, and the posterior keeps some
  mass on the old run for a few samples until the evidence settles.
- **Alert.** The probability that a new segment began within the last ten
  samples. Each true change, the orange line, is followed by an alert within
  three samples. At sample 236 a few low observations push the statistic to
  0.88 without a change. This is why thresholds are calibrated on data without
  changes.
- **Run-length posterior now.** The same posterior at the current sample, on
  a linear scale, against the true run length.
- **Forecast of the next change.** The probability that each upcoming sample
  starts a new segment. The full-blue bars sum to the printed probability of
  a change within 20 samples. As the segment ages, the Weibull hazard moves
  the mass toward the present.

The summary figure shows the whole stream at once:

![Summary of the detector on the whole stream](assets/run_length_demo.png)

The detector part of the script is below. The rest of
`examples/run_length_animation.py` draws the figures.

```python
--8<-- "examples/run_length_animation.py:settings"

--8<-- "examples/run_length_animation.py:simulate"
```

## Detect a shift in a Gaussian signal

Run `uv run python examples/mean_shift.py`. The script raises an alert when a
new segment has probably begun within the last ten samples and dates its
start. To generate a run-length heatmap on a logarithmic colour scale, run
`uv run python examples/mean_shift.py --output mean_shift.png` with the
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
hazard using observations with unknown boundaries. It uses `NormalGamma`, so
the noise variance is learned rather than assumed, and checks the optimizer's
status before reporting 95% confidence intervals.

```python
--8<-- "examples/fit_hazard.py"
```

## Model an aging device

Run `uv run python examples/aging_device.py`. The simulated device changes
more often as it ages, so the hazard should follow the device age rather
than restart after each change. The script fits the hazard under both clocks
and compares their evidence. It then runs the detector with
`clock="device"`. The probability of a change within 20 samples rises from
about 0.3 at age 200 to nearly one at age 600. See the
[theory](theory.md#device-age-clock) for the model.

```python
--8<-- "examples/aging_device.py"
```

## Detect slow degradation

Run `uv run python examples/slow_degradation.py`. After 400 healthy samples,
the mean drifts upward by 0.01 noise standard deviations per sample. The
detector needs tens of samples to become confident. By then the start of
the drift has left a ten-sample window, so the windowed alert never exceeds
0.25. `change_since_start_probability()` keeps counting the drift. It passes
0.99 at sample 491, 91 samples after the drift began, when the mean has
moved 0.91 noise standard deviations.

The script dates the start by the median of the posterior start, given a
change since the first sample. It reports sample 440, 40 samples late,
because a step fitted to a drift lies partway up it. Add
`--output slow.png` with the `plot` extra to draw the figure below, and
`--runs 100` to repeat the experiment over five drift rates. The
[theory](theory.md#gradual-degradation) explains the results.

![A slow drift: the signal, the run-length posterior on a log scale, and
both alert probabilities](assets/slow_degradation.png)

After the alarm, the run-length posterior shows the drift cut into a
staircase of short segments. Those later change points continue the same
drift rather than mark new states.

The detector part of the script is below. The rest of
`examples/slow_degradation.py` runs the study and draws the figure.

```python
--8<-- "examples/slow_degradation.py:detector"
```

## Forecast the next change

Run `uv run python examples/forecast.py`. The forecast returns a probability
for each future step, a cumulative probability, and the remaining tail.

```python
--8<-- "examples/forecast.py"
```

<!-- fmt:on -->
