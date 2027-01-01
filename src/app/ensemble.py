"""Pure, stateless ensemble verdict aggregation reusable across comparison and multi-face modes."""

from __future__ import annotations

from collections.abc import Sequence
import math

from src.app.schemas import (
    EnsembleAgreement,
    EnsembleVerdict,
    EnsembleVerdictSchema,
    FaceAnalysisSchema,
    MultiFaceOverallVerdictSchema,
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


def _format_face_labels(indices: Sequence[int]) -> str:
    return ", ".join(f"Face #{idx}" for idx in indices)


def aggregate_multi_face_verdict(
    faces: Sequence[FaceAnalysisSchema],
) -> MultiFaceOverallVerdictSchema:
    """Roll up per-face ensemble verdicts into a single whole-image forensic verdict."""

    if not faces:
        raise ValueError("Cannot compute multi-face overall verdict from empty faces.")

    manipulated = sorted(face.face_index for face in faces if face.ensemble.verdict == "fake")
    uncertain = sorted(face.face_index for face in faces if face.ensemble.verdict == "uncertain")
    real = sorted(face.face_index for face in faces if face.ensemble.verdict == "real")
    total = len(faces)

    if manipulated:
        verdict: EnsembleVerdict = "fake"
        label = "face" if len(manipulated) == 1 else "faces"
        rationale = (
            f"Manipulated {label} detected ({_format_face_labels(manipulated)} "
            f"of {total} flagged FAKE)."
        )
        if uncertain:
            rationale += (
                f" Also flagged {len(uncertain)} uncertain face(s) for review "
                f"({_format_face_labels(uncertain)})."
            )
    elif uncertain:
        verdict = "uncertain"
        if len(uncertain) == 1:
            rationale = (
                f"No face confirmed FAKE, but {_format_face_labels(uncertain)} "
                f"of {total} requires manual review (UNCERTAIN)."
            )
        else:
            rationale = (
                f"No face confirmed FAKE, but {len(uncertain)} of {total} faces "
                f"require manual review ({_format_face_labels(uncertain)} UNCERTAIN)."
            )
    else:
        verdict = "real"
        rationale = f"All {total} evaluated face(s) verified REAL."

    return MultiFaceOverallVerdictSchema(
        verdict=verdict,
        manipulated_face_indices=manipulated,
        uncertain_face_indices=uncertain,
        real_face_indices=real,
        rationale=rationale,
    )
