"""Pure offline TDD unit tests for the reusable ensemble verdict module (Issue #21)."""

from __future__ import annotations

import pytest

from src.app.ensemble import compute_ensemble_verdict
from src.app.schemas import ModelShortName, PredictResponse

_MODEL_IDS: dict[ModelShortName, str] = {
    "efficientnetv2_m": "tf_efficientnetv2_m.in21k_ft_in1k",
    "convnext_small": "convnext_small.fb_in22k_ft_in1k",
    "swinv2_small": "swinv2_small_window8_256.ms_in1k",
}


def _make_result(model: ModelShortName, fake_prob: float) -> PredictResponse:
    real_prob = 1.0 - fake_prob
    predicted_class = "fake" if fake_prob >= 0.5 else "real"
    return PredictResponse(
        model=model,
        model_name=_MODEL_IDS[model],
        predicted_class=predicted_class,
        probabilities={"real": real_prob, "fake": fake_prob},
        confidence=max(real_prob, fake_prob),
        xai_method="none",
        inference_latency_ms=12.0,
        xai_latency_ms=0.0,
        peak_ram_mb=420.0,
        device="cpu",
    )


def test_empty_results_raises_value_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_ensemble_verdict([])


def test_unanimous_fake_across_three_models() -> None:
    results = [
        _make_result("efficientnetv2_m", 0.95),
        _make_result("convnext_small", 0.90),
        _make_result("swinv2_small", 0.97),
    ]
    verdict = compute_ensemble_verdict(results)

    assert verdict.verdict == "fake"
    assert verdict.strategy == "mean_probability"
    assert verdict.models_evaluated == 3
    assert verdict.votes == {"real": 0, "fake": 3}
    assert verdict.agreement == "unanimous"
    assert verdict.uncertainty_reason is None
    assert verdict.probabilities["fake"] == pytest.approx(0.94, abs=1e-9)
    assert verdict.probabilities["real"] == pytest.approx(0.06, abs=1e-9)
    assert verdict.probabilities["real"] + verdict.probabilities["fake"] == pytest.approx(1.0)
    assert verdict.confidence == pytest.approx(0.94, abs=1e-9)
    assert "Unanimous FAKE" in verdict.rationale
    assert "3/3" in verdict.rationale
    assert "94.0%" in verdict.rationale


def test_unanimous_real_across_three_models() -> None:
    results = [
        _make_result("efficientnetv2_m", 0.05),
        _make_result("convnext_small", 0.10),
        _make_result("swinv2_small", 0.03),
    ]
    verdict = compute_ensemble_verdict(results)

    assert verdict.verdict == "real"
    assert verdict.strategy == "mean_probability"
    assert verdict.models_evaluated == 3
    assert verdict.votes == {"real": 3, "fake": 0}
    assert verdict.agreement == "unanimous"
    assert verdict.uncertainty_reason is None
    assert verdict.probabilities["fake"] == pytest.approx(0.06, abs=1e-9)
    assert verdict.probabilities["real"] == pytest.approx(0.94, abs=1e-9)
    assert verdict.probabilities["real"] + verdict.probabilities["fake"] == pytest.approx(1.0)
    assert verdict.confidence == pytest.approx(0.94, abs=1e-9)
    assert "Unanimous REAL" in verdict.rationale
    assert "3/3" in verdict.rationale
    assert "6.0%" in verdict.rationale


@pytest.mark.parametrize(
    "fake_probs",
    [
        (0.40, 0.40, 0.40),
        (0.30, 0.40, 0.50),
        (0.50, 0.50, 0.50),
        (0.60, 0.60, 0.60),
        (0.50, 0.60, 0.70),
    ],
)
def test_ambiguous_probability_band_including_exact_boundaries(
    fake_probs: tuple[float, float, float],
) -> None:
    models: list[ModelShortName] = ["efficientnetv2_m", "convnext_small", "swinv2_small"]
    results = [_make_result(m, p) for m, p in zip(models, fake_probs)]

    verdict = compute_ensemble_verdict(results)

    assert verdict.verdict == "uncertain"
    assert verdict.uncertainty_reason == "ambiguous_probability"
    assert verdict.probabilities["real"] + verdict.probabilities["fake"] == pytest.approx(1.0)
    assert "Uncertain" in verdict.rationale
    assert "P(fake)" in verdict.rationale


def test_just_outside_ambiguous_band_stays_decisive_when_unanimous() -> None:
    real_verdict = compute_ensemble_verdict(
        [
            _make_result("efficientnetv2_m", 0.39),
            _make_result("convnext_small", 0.39),
            _make_result("swinv2_small", 0.39),
        ]
    )
    assert real_verdict.verdict == "real"
    assert real_verdict.agreement == "unanimous"
    assert real_verdict.uncertainty_reason is None

    fake_verdict = compute_ensemble_verdict(
        [
            _make_result("efficientnetv2_m", 0.61),
            _make_result("convnext_small", 0.61),
            _make_result("swinv2_small", 0.61),
        ]
    )
    assert fake_verdict.verdict == "fake"
    assert fake_verdict.agreement == "unanimous"
    assert fake_verdict.uncertainty_reason is None


def test_narrow_split_two_vs_one_returns_uncertain_model_disagreement() -> None:
    fake_leaning = compute_ensemble_verdict(
        [
            _make_result("efficientnetv2_m", 0.85),
            _make_result("convnext_small", 0.65),
            _make_result("swinv2_small", 0.35),
        ]
    )
    assert fake_leaning.verdict == "uncertain"
    assert fake_leaning.agreement == "split"
    assert fake_leaning.votes == {"real": 1, "fake": 2}
    assert fake_leaning.uncertainty_reason == "model_disagreement"
    assert fake_leaning.confidence == pytest.approx((0.85 + 0.65 + 0.35) / 3.0, abs=1e-9)
    assert "2 FAKE vs 1 REAL" in fake_leaning.rationale
    assert "61.7%" in fake_leaning.rationale

    real_leaning = compute_ensemble_verdict(
        [
            _make_result("efficientnetv2_m", 0.15),
            _make_result("convnext_small", 0.35),
            _make_result("swinv2_small", 0.65),
        ]
    )
    assert real_leaning.verdict == "uncertain"
    assert real_leaning.agreement == "split"
    assert real_leaning.votes == {"real": 2, "fake": 1}
    assert real_leaning.uncertainty_reason == "model_disagreement"
    assert "1 FAKE vs 2 REAL" in real_leaning.rationale
    assert "38.3%" in real_leaning.rationale


def test_strong_split_two_vs_one_keeps_decisive_verdict_with_split_agreement() -> None:
    results = [
        _make_result("efficientnetv2_m", 0.90),
        _make_result("convnext_small", 0.90),
        _make_result("swinv2_small", 0.30),
    ]
    verdict = compute_ensemble_verdict(results)

    assert verdict.verdict == "fake"
    assert verdict.agreement == "split"
    assert verdict.votes == {"real": 1, "fake": 2}
    assert verdict.uncertainty_reason is None
    assert verdict.confidence == pytest.approx(0.70, abs=1e-9)
    assert "Split FAKE" in verdict.rationale
    assert "2 FAKE vs 1 REAL" in verdict.rationale
    assert "70.0%" in verdict.rationale


def test_partial_availability_single_model_and_two_model_tie() -> None:
    single_fake = compute_ensemble_verdict([_make_result("convnext_small", 0.92)])
    assert single_fake.models_evaluated == 1
    assert single_fake.agreement == "single_model"
    assert single_fake.verdict == "fake"
    assert single_fake.votes == {"real": 0, "fake": 1}
    assert single_fake.uncertainty_reason is None
    assert "Single model FAKE" in single_fake.rationale

    single_ambiguous = compute_ensemble_verdict([_make_result("convnext_small", 0.50)])
    assert single_ambiguous.models_evaluated == 1
    assert single_ambiguous.agreement == "single_model"
    assert single_ambiguous.verdict == "uncertain"
    assert single_ambiguous.uncertainty_reason == "ambiguous_probability"
    assert "1 FAKE" in single_ambiguous.rationale
    assert "1/1 backbone" in single_ambiguous.rationale
    assert "50.0%" in single_ambiguous.rationale

    single_ambiguous_real = compute_ensemble_verdict([_make_result("convnext_small", 0.45)])
    assert single_ambiguous_real.verdict == "uncertain"
    assert single_ambiguous_real.uncertainty_reason == "ambiguous_probability"
    assert "1 REAL" in single_ambiguous_real.rationale
    assert "1/1 backbone" in single_ambiguous_real.rationale
    assert "45.0%" in single_ambiguous_real.rationale

    two_model_tie = compute_ensemble_verdict(
        [
            _make_result("efficientnetv2_m", 0.85),
            _make_result("swinv2_small", 0.15),
        ]
    )
    assert two_model_tie.models_evaluated == 2
    assert two_model_tie.agreement == "split"
    assert two_model_tie.votes == {"real": 1, "fake": 1}
    assert two_model_tie.verdict == "uncertain"
    assert two_model_tie.uncertainty_reason == "ambiguous_probability"
    assert two_model_tie.probabilities["fake"] == pytest.approx(0.50, abs=1e-9)
    assert two_model_tie.probabilities["real"] + two_model_tie.probabilities["fake"] == pytest.approx(1.0)
    assert "1 FAKE vs 1 REAL" in two_model_tie.rationale

    two_model_decisive = compute_ensemble_verdict(
        [
            _make_result("efficientnetv2_m", 0.95),
            _make_result("swinv2_small", 0.48),
        ]
    )
    assert two_model_decisive.models_evaluated == 2
    assert two_model_decisive.agreement == "split"
    assert two_model_decisive.votes == {"real": 1, "fake": 1}
    assert two_model_decisive.verdict == "fake"
    assert two_model_decisive.uncertainty_reason is None
    assert two_model_decisive.probabilities["fake"] == pytest.approx(0.715, abs=1e-9)
    assert "1 FAKE vs 1 REAL" in two_model_decisive.rationale
    assert "dissenting model's" in two_model_decisive.rationale
