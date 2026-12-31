"""Pure, stateless ensemble verdict aggregation reusable across comparison and multi-face modes."""

from __future__ import annotations

from collections.abc import Sequence
import math

from src.app.schemas import (
    EnsembleAgreement,
    EnsembleVerdict,
    EnsembleVerdictSchema,
    PredictResponse,
    UncertaintyReason,
)


def _build_rationale(
    *,
    verdict: EnsembleVerdict,
    agreement: EnsembleAgreement,
    uncertainty_reason: UncertaintyReason | None,
    models_evaluated: int,
    count_fake: int,
    count_real: int,
    fake_prob: float,
) -> str:
    pct = f"{fake_prob * 100:.1f}%"
    if agreement == "single_model":
        voted_label = f"1 {'FAKE' if count_fake == 1 else 'REAL'}"
        if uncertainty_reason == "ambiguous_probability":
            return (
                f"Uncertain: single model ({voted_label}, 1/1 backbone) in ambiguous "
                f"probability band (mean P(fake) = {pct}) — inspect XAI map."
            )
        return (
            f"Single model {verdict.upper()} ({voted_label}, 1/1 backbone evaluated; "
            f"mean P(fake) = {pct})."
        )

    if agreement == "unanimous":
        majority_label = "FAKE" if count_fake == models_evaluated else "REAL"
        if uncertainty_reason == "ambiguous_probability":
            return (
                f"Uncertain: unanimous {majority_label} votes ({models_evaluated}/{models_evaluated}) "
                f"within ambiguous probability band (mean P(fake) = {pct}) — inspect per-model XAI maps."
            )
        return (
            f"Unanimous {verdict.upper()} across {models_evaluated}/{models_evaluated} "
            f"backbones (mean P(fake) = {pct})."
        )

    tally = f"{count_fake} FAKE vs {count_real} REAL"
    if uncertainty_reason == "ambiguous_probability":
        return (
            f"Uncertain: split {tally} with ambiguous mean probability "
            f"(mean P(fake) = {pct}) — inspect per-model XAI maps."
        )
    if uncertainty_reason == "model_disagreement":
        return (
            f"Uncertain: split {tally} with narrow confidence "
            f"(mean P(fake) = {pct}) — inspect per-model XAI maps."
        )
    return (
        f"Split {verdict.upper()} ({tally}; mean P(fake) = {pct}) — "
        f"inspect dissenting model's XAI map."
    )


_BOUNDARY_EPS = 1e-12


def compute_ensemble_verdict(
    results: Sequence[PredictResponse],
    *,
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
    split_min_confidence: float = 0.70,
) -> EnsembleVerdictSchema:
    """Aggregate per-model predictions into a tri-state ensemble verdict."""

    if not results:
        raise ValueError("Cannot compute ensemble verdict from empty results.")

    models_evaluated = len(results)
    mean_fake = math.fsum(float(item.probabilities["fake"]) for item in results) / models_evaluated
    fake_prob = min(1.0, max(0.0, mean_fake))
    real_prob = 1.0 - fake_prob
    confidence = max(real_prob, fake_prob)

    count_real = sum(1 for item in results if item.predicted_class == "real")
    count_fake = sum(1 for item in results if item.predicted_class == "fake")
    if models_evaluated == 1:
        agreement: EnsembleAgreement = "single_model"
    elif count_real == models_evaluated or count_fake == models_evaluated:
        agreement = "unanimous"
    else:
        agreement = "split"

    uncertainty_reason: UncertaintyReason | None = None
    if uncertain_low - _BOUNDARY_EPS <= fake_prob <= uncertain_high + _BOUNDARY_EPS:
        verdict: EnsembleVerdict = "uncertain"
        uncertainty_reason = "ambiguous_probability"
    elif agreement == "split" and confidence < split_min_confidence - _BOUNDARY_EPS:
        verdict = "uncertain"
        uncertainty_reason = "model_disagreement"
    else:
        verdict = "fake" if fake_prob >= 0.5 else "real"

    rationale = _build_rationale(
        verdict=verdict,
        agreement=agreement,
        uncertainty_reason=uncertainty_reason,
        models_evaluated=models_evaluated,
        count_fake=count_fake,
        count_real=count_real,
        fake_prob=fake_prob,
    )
    return EnsembleVerdictSchema(
        verdict=verdict,
        probabilities={"real": real_prob, "fake": fake_prob},
        confidence=confidence,
        strategy="mean_probability",
        models_evaluated=models_evaluated,
        votes={"real": count_real, "fake": count_fake},
        agreement=agreement,
        uncertainty_reason=uncertainty_reason,
        rationale=rationale,
    )
