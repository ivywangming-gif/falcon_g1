"""Proposal-only candidate and final-command boundaries; no physics dependency.

PUSH/ordinary STOP delegate to the supplied original limiter. Reposition alone
uses the explicitly selected envelope, with one state commit per 10 Hz update.
"""
from dataclasses import dataclass
import numpy as np

ENVELOPES = {
    "original_reposition": np.array([.36, .12, .30], dtype=np.float32),
    "candidate_wide": np.array([.36, .30, .30], dtype=np.float32),
}


def finite_command(command):
    value = np.asarray(command, dtype=np.float32)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("command must be finite shape (3,)")
    return value.copy()


@dataclass
class CandidateCommand:
    requested: np.ndarray
    effective: np.ndarray
    rate_limited: bool = False


class SharedC4Limiter:
    """Legacy executor API, now candidate-only: no clip, slew, or state write."""
    def __init__(self, limiter):
        self.limiter = limiter
        self.last_requested = np.zeros(3, dtype=np.float32)
        self.last_effective = limiter.previous.copy()
        self.last_generic_candidate = np.zeros(3, dtype=np.float32)

    def apply(self, requested, *, push=False):
        if push:
            raise ValueError("executor candidate boundary cannot issue PUSH")
        candidate = finite_command(requested)
        self.last_generic_candidate = candidate.copy()
        self.last_requested = candidate.copy()
        return CandidateCommand(candidate, candidate.copy())

    def record_final(self, requested, effective):
        self.last_requested = finite_command(requested)
        self.last_effective = finite_command(effective)


class FinalCommandLimiter:
    """Own final REPOSITION commit; delegate original PUSH/STOP untouched.

    The sole additional state write is inside apply_reposition, never inside
    a Supervisor guard or the executor candidate path. The original limiter
    remains the shared state store for seamless phase transitions.
    """
    schema = "ADAPT_REPOSITION_SINGLE_FINAL_LIMITER.v1"

    def __init__(self, original_limiter, envelope="original_reposition"):
        if envelope not in ENVELOPES:
            raise ValueError(f"unknown command envelope: {envelope}")
        self.original = original_limiter
        self.envelope = envelope
        self.max_abs = ENVELOPES[envelope].copy()
        self.LIMITS = np.asarray(original_limiter.LIMITS, dtype=np.float32).copy()
        np.testing.assert_array_equal(self.LIMITS, np.array([.03, .04, .08], dtype=np.float32))
        self.last_reposition_time = None
        self.records = []

    @property
    def previous(self):
        # Returning a copy forbids accidental inplace writes through callers.
        return self.original.previous.copy()

    def apply(self, requested, *, push):
        return self.original.apply(requested, push=push)

    def zero(self):
        # Authoritative original zero() slews toward zero via apply(False).
        return self.original.zero()

    def apply_reposition(self, candidate, *, now_s):
        now = float(now_s)
        if not np.isfinite(now):
            raise ValueError("nonfinite command timestamp")
        if abs(now / .1-round(now / .1)) > 1e-5:
            raise RuntimeError("REPOSITION_COMMIT_OFF_10HZ_GRID")
        if self.last_reposition_time is not None and now-self.last_reposition_time < .1-1e-6:
            raise RuntimeError("DUPLICATE_OR_OUT_OF_ORDER_REPOSITION_COMMIT")
        raw = finite_command(candidate)
        before = self.previous
        clipped = np.clip(raw, -self.max_abs, self.max_abs)
        # Zero takes this exact same path. There is no full-zero exception.
        effective = (before + np.clip(clipped-before, -self.LIMITS, self.LIMITS)).astype(np.float32)
        self.original.previous = effective.copy()
        self.last_reposition_time = now
        record = dict(schema=self.schema, time_s=now, envelope=self.envelope,
                      candidate_before_clip=raw.tolist(), clipped_candidate=clipped.tolist(),
                      previous_command=before.tolist(), issued_command=effective.tolist(),
                      delta=(effective-before).tolist(), max_abs=self.max_abs.tolist(),
                      slew_per_0p1s=self.LIMITS.tolist(),
                      rate_limited=bool(np.any(np.abs(effective-clipped) > 1e-6)),
                      update_index=len(self.records)+1)
        self.records.append(record)
        return effective
