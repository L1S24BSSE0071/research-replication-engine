"""Statistical verdict engine.

Execution decides, never the LLM: reproduced values across seeds are compared
with the claimed value using a 95% confidence interval and relative
tolerance bands.
"""
import math
import statistics
import sys

REPLICATED = "Replicated"
PARTIALLY = "Partially Replicated"
NOT_REPLICATED = "Not Replicated"
NOT_REPRODUCIBLE = "Not Reproducible"

# Two-sided 95% Student-t critical values by degrees of freedom.  Seed
# counts are small (often 3-5), where the normal 1.96 understates the
# interval badly (df=2 -> 4.303).  Above df=30 a Cornish-Fisher style
# expansion around z=1.959964 is accurate to ~1e-4 and tends to 1.96.
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
# Boundary slack: a mean sitting exactly on a tolerance edge in decimal
# (claimed 1.0, mean 1.02, tol 2%) must not fail on binary rounding
# (0.020000000000000018 > 0.02).  Far below any meaningful difference.
_EPS = 1e-12
_MAX = sys.float_info.max


def t_critical_95(df: int) -> float:
    """Two-sided 95% t critical value for *df* degrees of freedom."""
    if df < 1:
        return float("inf")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    z = 1.959963984540054
    return (z + (z ** 3 + z) / (4 * df)
            + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2))


def _finite_float(value):
    """float(value) for a real finite number, else None.

    Booleans are not numbers here (True is not a reproduced 1.0), and
    neither are numeric strings.  Huge ints (10**400) overflow float()
    and math.isfinite alike; they are simply not gradeable values.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except (OverflowError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clean(values):
    if values is None:
        return []
    try:
        items = list(values)
    except TypeError:
        return []
    return [v for v in (_finite_float(v) for v in items) if v is not None]


def _cap(value: float) -> float:
    """Clamp an overflowed magnitude to the largest finite float."""
    if math.isnan(value):
        return 0.0
    return max(-_MAX, min(_MAX, value))


def summarise(values) -> dict:
    """Mean/std/95% t-interval for reproduced values.

    A single run has no degrees of freedom, so its CI is None (not a
    zero-width point interval pretending certainty); callers and the
    frontend already render null CIs.  Extreme finite values are
    summarised in scaled units so fmean/stdev overflow (e.g. two
    1e308 values) can never raise; a true std/CI bound beyond the
    float range is capped at +-float_info.max rather than inf, so the
    result stays JSON-serialisable.
    """
    vals = _clean(values)
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None,
                "ci_low": None, "ci_high": None}
    scale = max(abs(v) for v in vals) or 1.0
    scaled = [v / scale for v in vals]
    mean_s = statistics.fmean(scaled)
    mean = _cap(mean_s * scale)
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0,
                "ci_low": None, "ci_high": None}
    std_s = statistics.stdev(scaled)
    std = _cap(std_s * scale)
    half_s = t_critical_95(n - 1) * std_s / math.sqrt(n)
    return {"n": n, "mean": mean, "std": std,
            "ci_low": _cap((mean_s - half_s) * scale),
            "ci_high": _cap((mean_s + half_s) * scale)}


def _expected_seed_count(expected_seeds):
    """Normalise an expected-seed specification to a positive int/None.

    Accepts a count (``5``) or the seed list itself (``[0, 1, 2, 3, 4]``,
    as stored in ``run.config["seeds"]``).  Anything else -- None,
    booleans, strings, non-integral or non-positive numbers, an empty
    seed list -- means "unknown", never a partial flag.
    """
    if isinstance(expected_seeds, (list, tuple, set, frozenset)):
        return len(expected_seeds) or None
    if isinstance(expected_seeds, bool) \
            or not isinstance(expected_seeds, (int, float)):
        return None
    try:
        count = float(expected_seeds)
    except OverflowError:
        return None
    if not math.isfinite(count) or count <= 0 or count != int(count):
        return None
    return int(count)


def seed_completion(results, config=None) -> dict:
    """Completed/expected/partial seed counts for a stored run.

    ``seeds_completed`` is ``len(results)``; ``seeds_expected`` comes
    from ``config["seeds"]`` (a seed list or a count) and is None when
    the config carries no usable seed specification (legacy runs), in
    which case ``partial_seeds`` is False rather than guessed.
    """
    completed = len(results) if isinstance(results, (list, tuple)) else 0
    expected = _expected_seed_count(
        config.get("seeds") if isinstance(config, dict) else None)
    return {"seeds_completed": completed, "seeds_expected": expected,
            "partial_seeds": expected is not None and completed < expected}


def _fmt_pct(rel_diff: float) -> str:
    if not math.isfinite(rel_diff) or rel_diff > 1e6:
        return "over 100,000,000%"
    return f"{rel_diff:.2%}"


def judge(claimed: float, values, replicated_tol: float = 0.02,
          partial_tol: float = 0.06, expected_seeds=None) -> dict:
    """Grade a claim against reproduced values.

    Tolerances are relative to |claimed| (with a floor so near-zero claims
    still get a sane band).  A claim inside the 95% CI counts as
    replicated only when the mean is also within the partial band: a
    very wide interval (few seeds, huge spread) that merely happens to
    cover the claim while the mean is far away is not a replication.

    ``expected_seeds`` (a count or the seed list) flags a partial run:
    when fewer values arrived than expected, the mean/CI rest on the
    completed seeds only and the reason says so prominently.  Omitted
    or unusable, the result carries ``seeds_expected=None`` and
    ``partial_seeds=False`` (back-compatible defaults).
    """
    vals = _clean(values)
    expected = _expected_seed_count(expected_seeds)
    seeds = {"seeds_completed": len(vals), "seeds_expected": expected,
             "partial_seeds": expected is not None and len(vals) < expected}
    partial_note = ""
    if seeds["partial_seeds"]:
        partial_note = (
            f" PARTIAL: based on {len(vals)} of {expected} seeds "
            f"({expected - len(vals)} failed/timed out); mean/CI use "
            "completed seeds only.")
    claimed_f = _finite_float(claimed)
    if claimed_f is None:
        return {"verdict": NOT_REPRODUCIBLE, "mean": None, "std": None,
                "ci_low": None, "ci_high": None,
                "reason": "Claimed value is not a finite number; "
                          "cannot grade the reproduction." + partial_note,
                **seeds}
    if not vals:
        return {"verdict": NOT_REPRODUCIBLE, "mean": None, "std": None,
                "ci_low": None, "ci_high": None,
                "reason": "No successful reproduction runs; artifacts or "
                          "environment are missing." + partial_note,
                **seeds}
    s = summarise(vals)
    mean = s["mean"]
    # Relative difference computed in scaled units: mean - claimed can
    # overflow for opposite-sign extremes (1e308 vs -1e308).
    scale = max(abs(claimed_f), 0.05)
    rel_diff = abs(mean / scale - claimed_f / scale)
    ci_low, ci_high = s["ci_low"], s["ci_high"]
    ci_eps = _EPS * max(abs(claimed_f), 1.0)
    in_ci = (ci_low is not None and ci_high is not None
             and ci_low - ci_eps <= claimed_f <= ci_high + ci_eps)
    if rel_diff <= replicated_tol + _EPS \
            or (in_ci and rel_diff <= partial_tol + _EPS):
        verdict = REPLICATED
        reason = (f"Reproduced mean {mean:.4f} matches claim {claimed_f:.4f} "
                  f"within tolerance (relative difference "
                  f"{_fmt_pct(rel_diff)}).")
        if in_ci and rel_diff > replicated_tol + _EPS:
            reason = (f"Reproduced mean {mean:.4f} differs from claim "
                      f"{claimed_f:.4f} by {_fmt_pct(rel_diff)}, but the "
                      f"claim falls inside the 95% confidence interval "
                      f"[{ci_low:.4f}, {ci_high:.4f}].")
    elif rel_diff <= partial_tol + _EPS:
        verdict = PARTIALLY
        if mean < claimed_f:
            direction = ("below the claim; the headline appears "
                         "optimistic for a higher-is-better metric")
        elif mean > claimed_f:
            direction = ("above the claim; the reproduction exceeds the "
                         "headline rather than falling short of it")
        else:  # pragma: no cover - rel_diff > tol implies mean != claimed
            direction = "at the claim"
        reason = (f"Method works but reproduced mean {mean:.4f} differs from "
                  f"claim {claimed_f:.4f} by {_fmt_pct(rel_diff)}, "
                  f"{direction}.")
    else:
        verdict = NOT_REPLICATED
        side = "below" if mean < claimed_f else "above"
        reason = (f"Reproduced mean {mean:.4f} differs from claim "
                  f"{claimed_f:.4f} by {_fmt_pct(rel_diff)} ({side} the "
                  f"claim), outside all tolerance bands.")
        if in_ci:
            reason += (" The claim falls inside the wide 95% confidence "
                       "interval, but the mean is too far away for that "
                       "to count as a replication.")
    if s["n"] == 1:
        reason += (" Based on a single run, so no confidence interval "
                   "can be computed.")
    reason += partial_note
    return {"verdict": verdict, "reason": reason, **s, **seeds}
