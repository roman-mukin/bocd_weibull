# Discrete hazards

Let `D` be the positive integer number of samples in a segment and let `r` be
its current age. With survival `S(r) = P(D > r)`, the next-step change
probability is `H(r) = P(D = r + 1 | D > r) = 1 - S(r + 1) / S(r)`.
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

The implementation factors the difference between consecutive cumulative
hazards before evaluating it. It computes each transition directly in log
space so small probabilities can be represented even when their complements
round to one. [Mächler, *Accurately Computing log(1 − exp(−|a|))*](https://CRAN.R-project.org/package=Rmpfr/vignettes/log1mexp-note.pdf)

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

The detector starts with all mass at run length zero. At each step it adds
the latest predictive log density to the previous log posterior for each age.
It splits each contribution into growth, weighted by `1 - H(r)`, and reset,
weighted by `H(r)`. The reset contributions combine through `logsumexp`.
The latest sample belongs to the previous segment even if the segment ends
immediately afterward. [Adams and MacKay, Eqs. 1–5 and Algorithm 1](https://arxiv.org/abs/0710.3742)

Under a constant hazard, `change_probability` equals the hazard after every
observation in the exact filter. For alerts, `previous_change_probability`
updates the probability of a boundary immediately before the current sample
using that sample's predictive likelihood. The first sample has no alert score
because its preceding boundary is fixed at initialization.

An inclusive age cap or a per-state probability cutoff can discard
hypotheses. The retained states are renormalized, and `StepResult` reports the
mass discarded before renormalization. This measures the effect of that
step's pruning on its posterior. Approximation error can accumulate across
steps, including in the accumulated evidence. [Adams and MacKay, §2.4](https://arxiv.org/abs/0710.3742)

## Estimating the hazard

`fit_hazard` estimates hazard parameters from an unlabeled series by
maximizing its exact marginal likelihood with fixed observation-model
hyperparameters. It integrates each possible segment once and uses a
log-space recursion over segmentations. The final segment contributes the
probability of surviving long enough to emit the last sample. Exact fitting
stores a quadratic table and is intended for moderate training series.
[Turner, Saatçi and Rasmussen](https://mlg.eng.cam.ac.uk/research/time/index.html) · [Fearnhead, Eqs. 1–3](https://doi.org/10.1007/s11222-006-8450-8)

If durations are observable, `fit_weibull_durations` fits the same discrete
law directly. A complete duration `d` contributes `S(d-1) - S(d)`, while a
duration censored at age `c` contributes `S(c)`. Both methods search in log
parameters. Standard errors use the inverse Hessian of the negative log
likelihood and the delta method. They are approximate and are available for
interior, converged fits with well-conditioned curvature.

## Forecasting the next change

For an age `r`, surviving the next `h` steps has probability
`S(r + h) / S(r)`. The detector mixes this conditional survival over its
current run-length posterior. The forecast mass at step `h` multiplies
survival through step `h - 1` by the hazard at age `r + h - 1` before mixing.
The forecast includes the tail beyond the requested horizon. Under a constant
hazard it is geometric at every run length. The forecast conditions on the
supplied hazard parameters. [Agudelo-España et al., §4.1](https://proceedings.mlr.press/v124/agudelo-espana20a.html)
