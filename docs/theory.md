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
