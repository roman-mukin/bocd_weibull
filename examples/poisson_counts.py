"""Detect a step change in counts per unit exposure."""

import numpy as np

from bocd_weibull import BOCPD, ConstantHazard, PoissonGamma


def main() -> None:
    rng = np.random.default_rng(242)
    counts = rng.poisson(np.repeat([2, 18], 45))
    detector = BOCPD(PoissonGamma(alpha=1.0, beta=0.2), ConstantHazard(lam=45))
    scores = [
        step.previous_change_probability or 0.0 for step in detector.detect(counts)
    ]
    index = int(np.argmax(scores))
    print(f"Most probable boundary before sample {index}: {scores[index]:.3f}")


if __name__ == "__main__":
    main()
