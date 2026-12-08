"""Detect a step change in counts per unit exposure."""

import numpy as np

from bocd_weibull import BOCD, ConstantHazard, PoissonGamma

WINDOW = 5


def main() -> None:
    rng = np.random.default_rng(242)
    counts = rng.poisson(np.repeat([2, 18], 45))
    detector = BOCD(
        PoissonGamma(alpha=1.0, beta=0.2), ConstantHazard(lam=45), max_run_length=90
    )
    history = detector.detect(counts)
    scores = [step.recent_change_probability(WINDOW) for step in history]
    index = int(np.argmax(scores))
    age = int(np.argmax(history[index].run_length_posterior[:WINDOW]))
    print(
        f"Most probable recent change: a segment starts at sample {index - age} "
        f"(P = {scores[index]:.3f} at sample {index})"
    )


if __name__ == "__main__":
    main()
