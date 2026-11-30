"""
Sequential probability ratio test (SPRT) for the arena promotion gate.

The SPRT (Wald) tests two competing hypotheses, accumulating evidence game by
game, and stops as soon as one of them is supported well enough:

    H0: the candidate is NOT better   (expected score s0, typically 0.50)
    H1: the candidate IS better       (expected score s1, typically 0.55)

Type I and type II errors are bounded by alpha and beta.

MODEL. The normal approximation on the score (GSPRT), with the variance
estimated from the observed win/draw/loss counts.
"""
from __future__ import annotations
import math
from dataclasses import dataclass


@dataclass
class SprtResult:
    decision: str        # "H1" (promote), "H0" (reject), "continue"
    llr: float           # current log-likelihood ratio
    lower: float         # lower bound (accept H0)
    upper: float         # upper bound (accept H1)
    games: int
    score: float         # observed score in [0,1]


def bounds(alpha: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    """Wald bounds for the type I (alpha) and type II (beta) errors."""
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    return lower, upper


def llr(wins: int, draws: int, losses: int,
        s0: float = 0.50, s1: float = 0.55) -> float:
    """Log-likelihood ratio between H1 (score s1) and H0 (score s0).

    Normal approximation with an EMPIRICAL variance: the spread of the score is
    estimated from the observed results, not assumed binomial.
    """
    n = wins + draws + losses
    if n == 0:
        return 0.0

    score = (wins + 0.5 * draws) / n

    # REGULARIZED VARIANCE: half a fictitious outcome is added to each
    # category before estimating the spread, so a unanimous sample is not free
    # of uncertainty; the larger the sample, the less the correction weighs.
    e = 0.5
    nr = n + 3.0 * e
    sr = ((wins + e) + 0.5 * (draws + e)) / nr
    var = ((wins + e) * (1.0 - sr) ** 2 +
           (draws + e) * (0.5 - sr) ** 2 +
           (losses + e) * (0.0 - sr) ** 2) / nr

    # LLR of the normal approximation between two hypothesized means, with the
    # regularized score, as in the variance.
    return n * (s1 - s0) * (sr - 0.5 * (s0 + s1)) / var


def evaluate(wins: int, draws: int, losses: int,
             s0: float = 0.50, s1: float = 0.55,
             alpha: float = 0.05, beta: float = 0.05) -> SprtResult:
    """Current SPRT verdict on the counts accumulated so far."""
    lo, up = bounds(alpha, beta)
    value = llr(wins, draws, losses, s0, s1)
    n = wins + draws + losses
    score = (wins + 0.5 * draws) / n if n else 0.0

    if value >= up:
        decision = "H1"
    elif value <= lo:
        decision = "H0"
    else:
        decision = "continue"
    return SprtResult(decision, value, lo, up, n, score)


def decide(wins: int, draws: int, losses: int, promote_min: float,
           s0: float = 0.50, s1: float = 0.55,
           alpha: float = 0.05, beta: float = 0.05) -> bool:
    """FINAL promotion decision, even if the SPRT has not concluded.

    If the test has closed, its verdict is followed; if the game budget ran out
    first, the score is compared with the threshold.
    """
    res = evaluate(wins, draws, losses, s0, s1, alpha, beta)
    if res.decision == "H1":
        return True
    if res.decision == "H0":
        return False
    return res.score >= promote_min
def score_ci(w: int, d: int, l: int, n_eff: int | None = None) -> tuple[float, float]:
    """Score of a match and the half-width of its 95% interval.

    The variance is EMPIRICAL, computed on the observed win/draw/loss counts,
    and REGULARIZED with half a fictitious outcome per category, so a unanimous
    sample does not get an interval of zero width. The reported score stays the
    observed one.

    `n_eff` is the number of DIFFERENT games, as opposed to the number played:
    without noise and with deterministic networks, two games that start the same
    stay the same to the end.
    """
    n = w + d + l
    if n == 0:
        return 0.0, 0.0
    s = (w + 0.5 * d) / n
    e = 0.5
    nr = n + 3.0 * e
    sr = ((w + e) + 0.5 * (d + e)) / nr
    var = ((w + e) * (1.0 - sr) ** 2 + (d + e) * (0.5 - sr) ** 2 +
           (l + e) * sr ** 2) / nr
    return s, 1.96 * math.sqrt(var / max(1, min(n_eff or n, n)))
