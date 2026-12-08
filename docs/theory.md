# Theory

This page gives the model behind the detector: the hazard, the observation
models, the run-length recursion, and the alert statistics built on it. It
also states where the package approximates the exact recursion.

## Discrete hazards

Let `D` be the positive integer number of samples in a segment. The run
length `r` of a sample is the number of earlier samples in its segment, so
`r = 0` means that the sample starts a new segment. With survival
`S(r) = P(D > r)`, the probability that the segment ends after its current
sample is `H(r) = P(D = r + 1 | D > r) = 1 - S(r + 1) / S(r)`.
The two hazard methods return `log(H(r))` and
`log(1 - H(r)) = log(S(r + 1) / S(r))` at each supplied age.
[Adams and MacKay, Eqs. 4, 5, and 7](https://arxiv.org/abs/0710.3742)

`ConstantHazard(lam)` has geometric durations with mean `lam` samples and
hazard `1 / lam`. At `lam = 1`, the log probability of continuing is
negative infinity because continuation is impossible.

`WeibullHazard(scale, shape)` uses `S(r) = exp(-(r / scale)**shape)`. The
hazard falls with age for shapes below one and rises for shapes above one.
At shape one, it is constant at `1 - exp(-1 / scale)`. The scale is in sample
steps. [Nakagawa and Osaki, *The Discrete Weibull Distribution*](https://doi.org/10.1109/TR.1975.5214915)

For small hazards the survival ratio `S(r + 1) / S(r)` rounds to one in
floating point, so `1 - S(r + 1) / S(r)` loses all precision. The code instead
works with the increment `Δ = Λ(r + 1) - Λ(r)` of the cumulative hazard
`Λ(r) = (r / scale)**shape`. It computes `log(Δ)` with the larger power
factored out, so nearby powers are never subtracted. Then
`log(1 - H(r)) = -Δ` and `log(H(r)) = log(1 - exp(-Δ))`, evaluated as
Mächler recommends. [Mächler, *Accurately Computing log(1 − exp(−|a|))*](https://CRAN.R-project.org/package=Rmpfr/vignettes/log1mexp-note.pdf)

## Observation models

Each hypothesis has its own conjugate posterior. Its predictive distribution
integrates out the segment parameters. After an observation, each continuing
run adds that observation to its sufficient statistics. Run length zero starts
from the prior. [Adams and MacKay, Eqs. 10–13](https://arxiv.org/abs/0710.3742)

| Model | Segment parameters | Predictive distribution |
| --- | --- | --- |
| `GaussianUnknownMean` | Gaussian prior on the mean, with known observation variance | Gaussian with variance equal to the sum of posterior mean variance and observation variance |
| `NormalGamma` | Gamma prior on precision and a conditional Gaussian prior on the mean | Student-t with `2 * alpha` degrees of freedom and squared scale `beta * (kappa + 1) / (alpha * kappa)` |
| `PoissonGamma` | Gamma prior on the Poisson rate, with one unit of exposure per sample | Negative binomial with size `alpha` and success probability `beta / (beta + 1)` |

Both Gamma models use a shape and a rate. [Murphy, Gaussian conjugacy](https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf) · [Gelman et al., §2.5](https://sites.stat.columbia.edu/gelman/book/)

## Run-length recursion

Before sample `t` arrives, the detector holds the predictive distribution
`P(r_t | x_{1:t-1})`. The update adds the predictive log density of `x_t` under
each age and normalizes, which gives the reported posterior
`P(r_t | x_{1:t})`. It then applies the hazard: each run grows with
probability `1 - H(r)` or ends with probability `H(r)`. The ending runs
combine at age zero through `logsumexp` to give `P(r_{t+1} | x_{1:t})`. The
recursion runs in log space and is exact without a cap or a cutoff.
[Adams and MacKay, Eqs. 1–5 and Algorithm 1](https://arxiv.org/abs/0710.3742)

`run_length_posterior[r]` is `P(r_t = r | x_{1:t})`. Its entry at zero is the
probability that the current sample started a segment.
`next_change_probability` is `P(r_{t+1} = 0 | x_{1:t})`, the probability that
the next sample starts a segment. It averages the hazard over the posterior,
so under a constant hazard it equals `1 / lam` after every sample. It is a
forecast, not an alert score.

## Alerts

`recent_change_probability(window)` is `P(r_t < window | x_{1:t})`, the
probability that the current segment began within the last `window` samples.
Only a change between two processed samples counts. The start of the stream
is not a change. A window of one scores only the latest sample. A single
sample must then outweigh the prior odds of a change on its own, so a
moderate shift, such as 1.5 noise standard deviations, rarely registers. A
longer window adds up evidence from several samples after the change.

A change counts only while its start lies inside the window. If the detector
needs more samples than the window to become confident, the start has left
the window by the time the evidence is in, and the alert never fires. A
shift of two noise standard deviations is confirmed within a few samples,
so a ten-sample window catches it. A slow drift is not: in the
[slow-degradation tutorial](tutorials.md#detect-slow-degradation), a
ten-sample alert fired in 1% to 14% of the drifting streams.

`change_since_start_probability()` is `P(r_t < t - 1 | x_{1:t})`, the
probability of at least one change since the first sample or the last
`reset()`. It is the windowed probability with a window that covers the
whole stream, so a change keeps counting however long the detector needs to
confirm it. Use it for gradual degradation and to ask whether a device has
left its healthy state. Call `reset()` when maintenance restores that state.

The window and threshold trade detection power for false alarms. A few
consecutive outlying samples look like a short new segment, so a longer
window or a lower threshold raises the false-alarm rate on stable data. The
change since the start is the longest window of all. Every stable sample
adds a little risk, so it needs a stricter threshold, such as 0.99 instead
of 0.9. Run the detector on data without changes, over a stretch as long as
the expected stable period, and choose the threshold that gives an
acceptable false-alarm rate. Then check the detection delay on simulated or
labelled shifts. Once a windowed alert fires, the most probable age below
the window dates the start of the new segment, as in the
[quick start](index.md). For the change since the start, the posterior of
the start given a change dates it, as in the
[slow-degradation tutorial](tutorials.md#detect-slow-degradation).

`map_run_length` is a weak summary. On a long stable stretch the posterior
over long runs spreads across many neighbouring ages. The single most
probable age can then be short even though most of the mass lies on long
runs. Prefer `expected_run_length`, `recent_change_probability`, or the full
posterior. `plot_run_length_posterior` uses a logarithmic colour scale by
default so that this diffuse mass stays visible.

## Estimating the current level

The run-length posterior also gives an estimate of the current level of the
signal. With `GaussianUnknownMean`, run length `r` puts the last `r + 1`
samples in the current segment, and the segment mean has the conjugate
posterior `N(m_r, v_r)`, where

- `1 / v_r = 1 / prior_variance + (r + 1) / observation_variance`,
- `m_r = v_r * (mu0 / prior_variance + (x_{t-r} + ... + x_t) / observation_variance)`.

Averaging over the run length, as Adams and MacKay do for the predictive
distribution, gives the posterior mean of the current level,
`sum_r P(r_t = r | x_{1:t}) * m_r`. The package does not return this
estimate. `examples/moving_average_animation.py` computes it from
`run_length_posterior`.
[Adams and MacKay, Eq. 1](https://arxiv.org/abs/0710.3742) · [Murphy, Eqs. 19–20](https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf)

The estimate is a weighted average of the past samples and the prior mean.
Sample `x_{t-j}` lies in the current segment under every run length of at
least `j`, so its weight is
`sum_{r >= j} P(r_t = r | x_{1:t}) * v_r / observation_variance`. A moving
average of `w` samples gives `1 / w` to each of the last `w`, whether or not
they belong to the current segment. BOCD's weights follow the posterior.
Within a long segment they spread almost evenly over it, and right after a
change they move onto the few samples that follow it.

![A stream with four steps tracked by a moving average of the last 10
samples and by BOCD, and the weight each gives to past
samples](assets/moving_average_demo.gif)

Run `uv run python examples/moving_average_animation.py --png level.png --gif
level.gif` with the `plot` extra installed to draw the figures. The stream is
the one of the [run-length animation](tutorials.md#watch-the-detector-work).
With `--runs 200` the script repeats the comparison on 200 simulated streams
from the same generator and prints the numbers below.

On these streams the root-mean-square error of BOCD's estimate was 0.43
noise standard deviations. No moving average of 1 to 40 samples did better
than 0.55, which a 6-sample window reached. Root-mean-square error in noise
standard deviations at a given number of samples after a change:

| Samples after the change | BOCD | 5-sample average | 10-sample average | 20-sample average |
|---|---|---|---|---|
| 0 | 1.82 | 1.94 | 2.12 | 2.23 |
| 2 | 1.05 | 1.06 | 1.67 | 2.00 |
| 5 | 0.57 | 0.47 | 0.99 | 1.65 |
| 10 | 0.35 | 0.46 | 0.33 | 1.07 |
| 20 | 0.23 | 0.45 | 0.32 | 0.22 |
| 40 | 0.22 | 0.45 | 0.32 | 0.23 |

A short window recovers from a step quickly but stays noisy, and a long one
is accurate only once the segment is longer than the window. The 5-sample
average is the more accurate of the two five samples after a step. From 20
samples on, BOCD is as accurate as the 20-sample average, because its
effective window grows with the segment.

The comparison favours BOCD in one respect: the streams follow its model,
with Gaussian noise of known size and segment lengths from its hazard.
Outliers and correlated noise affect the estimate as they affect the alerts
(see [Noise and dependence](#noise-and-dependence)). Near sample 236 of the
animation a few low samples make BOCD suspect a new segment, and its
estimate briefly follows them.

## Gradual degradation

The observation models assume a constant level within each segment. A slow
drift breaks this assumption, and the detector approximates the drift by
steps. `examples/slow_degradation.py --runs 100` measures the consequences.
Each stream has 400 healthy samples with unit noise, followed by a linear
drift of the mean. The detector uses `GaussianUnknownMean(0, 9, 1)`,
`ConstantHazard(500)`, and a threshold of 0.99 on the change since the
start.

| Drift (noise sd per sample) | Ten-sample alert fired | Median delay (samples) | Drift at the alarm (noise sd) | Start dated late by (samples) |
| --- | --- | --- | --- | --- |
| 0.0025 | 1% | 230 | 0.57 | 94 |
| 0.005 | 2% | 136 | 0.68 | 63 |
| 0.01 | 2% | 86 | 0.86 | 42 |
| 0.02 | 6% | 54 | 1.08 | 26 |
| 0.04 | 14% | 36 | 1.42 | 16 |

Each row covers 100 streams. Every stream raised the alarm after the drift
began, and none raised it before.

### Detection delay

Let the mean rise by `s` noise standard deviations per sample.
After `τ` samples of drift, a step at `u` samples into the drift, with the
best level after it, raises the expected log-likelihood over a constant
level by `(τ - u) s² (τ + u)² / 8` nats. The gain is largest at `u = τ / 3`,
where it equals `4 s² τ³ / 27`. The alarm fires once the gain exceeds a few
nats: the prior odds against a change plus the cost of learning a new
level. The delay therefore grows like `s^(-2/3)` and the drift at the alarm
like `s^(1/3)`. A slower drift is detected later, but at a smaller
amplitude. The delays in the table fall as `s^(-0.67)`. This argument is
not from the cited papers. A detector that knew the
drift was linear would gain `s² τ³ / 6`, an eighth more, which shortens the
delay by about 4% before the cost of its extra slope parameter. A linear
trend within each segment would therefore not detect a drift much sooner.

### Dating the start

The fitted step lies partway up the drift, so the estimated
start comes after the true start, by 40% to 50% of the delay in the table.
Treat it as a late estimate.

### After the alarm

The detector keeps cutting the drift into short
segments, as the run-length posterior in the
[tutorial](tutorials.md#detect-slow-degradation) shows. Change points after
the first alarm may continue the same drift rather than mark a new state.

### Noise and dependence

If degradation widens the noise instead of
shifting the level, `GaussianUnknownMean` with a fixed variance explains the
extra spread with level shifts. `NormalGamma` learns the variance of each
segment and can register a change of spread. All models assume independent
samples within a segment. Autocorrelated noise can look like a series of
small level shifts, so calibrate thresholds on recorded healthy data rather
than on simulated white noise.

## Role in prognostics

Lei et al. divide a machinery prognostic program into four processes: data
acquisition, health indicator construction, health stage division, and
remaining-useful-life prediction. This package addresses health stage
division. It gives the probability that the monitored signal has left its
current state, and when that happened. That point can start a degradation or
remaining-useful-life model fitted to the samples after the estimated start,
or a forecasting model suited to the new state. The detector does not model
degradation itself, and its forecasts give the time to the next change
point, not the time to failure. (Lei et al., *Machinery health prognostics:
A systematic review from data acquisition to RUL prediction*, Mechanical
Systems and Signal Processing 104, 2018.)

## Start of the stream

By default the detector assumes that a segment starts with the first sample.
`initial_run_length` changes that assumption:

- `"stationary"` treats the first sample as an arbitrary time in a long
  renewal process. In an uncapped process the age of the current run would
  follow the normalized survival function, the initial distribution that
  Adams and MacKay give when the last change before the data is unknown. The
  detector uses the stationary distribution of the capped age chain instead:
  weights proportional to `S(r)` below the cap and to `S(cap) / H(cap)` at
  the cap. This option requires `max_run_length`.
- An array gives `P(r_1 = r)` for `r = 0, 1, ...`, for example when a
  component is known to have been in service for a given number of samples.

`fit_hazard` accepts the same options. A stationary start suits a training
window cut from a longer record, whose first segment began before the window.
[Adams and MacKay, §2](https://arxiv.org/abs/0710.3742)

## Device-age clock

By default the hazard reads the run length, so it restarts after every
change. Each change leaves the device as good as new, and the change points
form a renewal process. That suits a process that switches between regimes,
but not a device that wears out: after a change the device is not new again.

With `clock="device"`, the hazard reads the age of the device instead. That
age keeps growing across changes, starting from `device_age` at the first
sample. A change between the samples at device ages `a` and `a + 1` has
probability `H(a)`, whatever the run length. The change points then form the
discrete-time version of a nonhomogeneous Poisson process with cumulative
intensity `Λ(a) = -log S(a)`. For `WeibullHazard(scale, shape)` this is
`Λ(a) = (a / scale)**shape`, the power law (Weibull) process that
reliability engineering uses for repairable systems under minimal repair,
where each change leaves the device as bad as old. (Crow, *Reliability
Analysis for Complex, Repairable Systems*, in *Reliability and Biometry*,
SIAM, 1974; Rigdon and Basu, *Statistical Methods for the Reliability of
Repairable Systems*, Wiley, 2000.)

The parameters read differently under this clock. `(a / scale)**shape` is
the expected number of changes by device age `a`, so `scale` is the age at
which one change is expected, not a segment length. With `shape > 1`, changes
become more frequent as the device ages, and the probability of a change
keeps rising after each detected change instead of falling back.

The recursion is the same as before with a different hazard argument. Some
consequences follow:

- `next_change_probability` is `H` at the current device age, whatever the
  data. The forecast `(S(a + k - 1) - S(a + k)) / S(a)` depends on the device
  age alone. The data still decide whether and where changes happened.
  Under this model, past changes carry no information about the timing of
  the next one beyond the device age and the fitted parameters.
- A constant hazard gives the same detector under both clocks.
- No assumption about the start of the stream is needed, because the hazard
  ignores the run length. `initial_run_length` applies only to the
  run-length clock. Set `device_age` when monitoring starts on a used device.
- `fit_hazard(..., clock="device", device_age=...)` maximizes the exact
  evidence. The segmentation prior multiplies `H` or `1 - H` at the device
  age of each pair of consecutive samples, a product partition prior whose
  cohesion depends on where each segment lies. (Barry and Hartigan,
  *Product Partition Models for Change Point Problems*, Annals of
  Statistics, 1992.)

Choose the clock by evidence. In `examples/aging_device.py`, changes cluster
near the end of a simulated device's life. The device clock wins by about
nine nats. The run-length clock instead fits a falling hazard, mistaking the
late burst of short segments for early failures.

### A lifetime model for a reliable device

The device clock lets the detector use a lifetime model. Suppose the age `T`
at which a device starts to degrade follows a Weibull law with a shape above
one. Then `WeibullHazard` on the device clock is the prior probability of the
onset at each age, given that it has not happened yet. That prior is near
zero while the device is new and rises with age, however long the healthy
period lasts. A constant hazard with the same mean onset age gives every age
the same prior probability. Alarming when the posterior probability of a
change exceeds a threshold is then Bayesian quickest detection with a prior on
the change time, as in Shiryaev (1963). (Shiryaev, *On Optimum Methods in
Quickest Detection Problems*, Theory of Probability and Its Applications 8,
1963.)

`benchmarks/onset/lifetime.py` tests this on simulated devices whose onset
age follows a Weibull law with scale 1800 and shape 4, after which the mean
drifts by 0.005 noise standard deviations per sample. Every detector has a
threshold that gives a 5% probability of a false alarm before the onset.
With the Weibull hazard, BOCD's median delay was 118 samples, against 126
with a constant hazard, 135 and 140 for two CUSUM tunings, and 354 for the 3σ
rule. The gain comes from when the false alarms happen. With the Weibull
hazard a healthy device had a 0.5% chance of a false alarm before age 1000,
against 2.7–3.6% for the other detectors, and the false alarms that did occur
came at a median age of 1337 rather than 480–961. That leaves the
detector more sensitive at the ages where degradation usually starts. For an
onset at age 2000, after the lifetime model's prior has overtaken the
constant hazard's, the median delay was 110 samples against 126.

A wrong lifetime model costs delay. Degradation that started at age 500, which
the model gives a 0.6% chance, took 146 samples to detect with the Weibull
hazard and 131 with a constant hazard. A device that stays healthy long past
its expected life collects more false alarms, because the prior keeps rising.
The lifetime model should describe the onset of degradation, not failure. In
the C-MAPSS benchmark, a hazard fitted to failure ages made the detector
slower by 2 cycles, because it gave little prior probability to the early
ages at which those engines start to degrade. `fit_weibull_durations` fits the model to observed
onset ages, with the ages of devices that are still healthy as censored
durations.
See the [tutorial](tutorials.md#detect-late-degradation-with-a-lifetime-model).

## Missing samples

With `nan_policy="missing"`, a NaN sample advances time without data. The
hazard still applies, so a change can occur during the gap, but the sample
adds no likelihood, no evidence, and no sufficient statistics. Observation
models implement this through `skip()`, which ages every run without
changing its posterior. A gap therefore spreads the run-length posterior in
the same way as a forecast.

## Approximations: cap and cutoff

Without a cap, the number of tracked ages grows by one per sample.
`max_run_length` bounds it by merging every run that would reach the cap into
a single bin labelled with the cap. The bin keeps the total probability of
its members and the sufficient statistics of its most probable member, and
its hazard age stays at the cap. The merge is exact while the merged runs
have seen the same data, as the initial runs of a stationary start have.
Otherwise it is an approximation introduced by this package, not by the
cited papers. Unlike dropping the oldest run, it never discards the dominant
hypothesis on a long stable stretch. Set the cap well above the durations of
interest. `recent_change_probability` accepts only windows up to the cap,
because the last bin mixes older runs. For the same reason,
`change_since_start_probability` raises an error once the stream is more
than one sample longer than the cap. Monitor a long stream with the longest
window the cap allows, chosen longer than the delay of the slowest change of
interest.

`prune_threshold` drops states whose predictive probability falls below the
threshold, keeping age zero and the most probable state, and renormalizes the
rest. `StepResult.discarded_mass` reports the mass removed in that step.
Approximation error from either mechanism can accumulate across steps,
including in `log_evidence`. [Adams and MacKay, §2.4](https://arxiv.org/abs/0710.3742)

## Estimating the hazard

`fit_hazard` estimates hazard parameters from an unlabeled series by
maximizing its exact marginal likelihood with fixed observation-model
hyperparameters. It integrates each possible segment once and uses a
log-space recursion over segmentations. The first segment follows the chosen
start of the stream, and the final segment contributes the probability of
surviving long enough to emit the last sample. Exact fitting stores a
quadratic table and is intended for moderate training series.
[Turner, Saatçi and Rasmussen](https://mlg.eng.cam.ac.uk/research/time/index.html) · [Fearnhead, Eqs. 1–3](https://doi.org/10.1007/s11222-006-8450-8)

The fit inherits every assumption of the observation model. If the known
variance of `GaussianUnknownMean` is smaller than the true noise variance,
extra change points absorb the excess noise. The fitted scale and shape then
shrink, and the standard errors do not reveal the bias. `NormalGamma` learns
the variance of each segment and gives stable estimates across a wide range
of noise priors, so prefer it for fitting unless the noise variance is known
well.

If durations are observable, `fit_weibull_durations` fits the same discrete
law directly. A complete duration `d` contributes `S(d-1) - S(d)`, while a
duration censored at age `c` contributes `S(c)`.

Both methods search in log parameters. `log_covariance` is the inverse
Hessian of the negative log likelihood in those coordinates.
`confidence_intervals(level)` returns Wald intervals
`exp(log θ ± z · se)`, which stay positive and are asymmetric on the
parameter scale. `standard_errors` are the delta-method values `θ · se`. All
of these are approximate and are available only for interior, converged fits
with well-conditioned curvature.

### Comparing hazards

A more flexible hazard is not automatically better. Compare hazards by their
evidence on the same data: the `log_evidence` of two detectors, or of
`fit_hazard` with `"weibull"` and `"constant"`. A difference of a few nats is
substantial. On a stable stream, for example, a wear-out hazard keeps
predicting changes that do not occur, and its evidence falls well below that
of a constant hazard. Fitted evidence is optimistic for the more flexible
family, so confirm large decisions on held-out data. [Kass and Raftery, *Bayes Factors*](https://doi.org/10.1080/01621459.1995.10476572)

## Forecasting the next change

Step `k` of a forecast is the event that the `k`-th upcoming sample starts a
segment. Step one has probability `next_change_probability`. For a run of age
`r` now, step `k` has probability `(S(r + k - 1) - S(r + k)) / S(r)`, and the
forecast mixes this over the run-length posterior. With a cap, ages stop at
the cap as they do in the detector. Before the first sample there is no
earlier sample, so step one has probability zero. The forecast includes the
tail beyond the requested horizon and equals the result of feeding missing
samples to the detector. Under a constant hazard it is geometric. The
forecast conditions on the supplied hazard parameters.
[Agudelo-España et al., §4.1](https://proceedings.mlr.press/v124/agudelo-espana20a.html)
