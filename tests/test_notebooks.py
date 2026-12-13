"""Behavioral checks for the three thin Phase 2 Colab runner notebooks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE2_NOTEBOOKS = [
    REPO_ROOT / "notebooks" / "02_train_efficientnetv2_m.ipynb",
    REPO_ROOT / "notebooks" / "03_train_convnext_small.ipynb",
    REPO_ROOT / "notebooks" / "04_train_swinv2_small.ipynb",
]
PHASE3_NOTEBOOK = REPO_ROOT / "notebooks" / "05_evaluation_and_error_analysis.ipynb"
NOTEBOOKS = [*PHASE2_NOTEBOOKS, PHASE3_NOTEBOOK]

CREDENTIAL_URL = re.compile(r"https://[^\s/'\"]*@github\.com")


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_is_valid_json_with_clean_outputs(notebook_path: Path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

    assert notebook.get("nbformat") == 4
    assert isinstance(notebook.get("cells"), list) and notebook["cells"]
    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code":
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None
            compile("".join(cell["source"]), str(notebook_path), "exec")


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_uses_hardened_ephemeral_credentials(notebook_path: Path):
    text = notebook_path.read_text(encoding="utf-8")

    assert "GITHUB_TOKEN" in text
    assert "GIT_ASKPASS" in text
    assert "del token" in text
    assert "finally:" in text
    assert "_run_streaming" in text
    assert not CREDENTIAL_URL.search(text)
    assert "auth_url" not in text


@pytest.mark.parametrize("notebook_path", PHASE2_NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_wires_phase2_training_and_resume(notebook_path: Path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")

    assert "src.training.train" in code
    assert "--resume" in code
    assert "RESUME" in code
    assert "BATCH_SIZE" in code
    assert "GRAD_ACCUM_STEPS" in code
    assert "--batch-size" in code
    assert "--grad-accum-steps" in code
    assert "/content/cache" in code
    assert "deepfake-image-detection/artifacts" in code
    assert "_inference.pt" in code
    assert "drive.mount" in code


def test_notebook_wires_phase3_evaluation():
    notebook = json.loads(PHASE3_NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert "src.training.evaluate" in code
    assert "/content/cache" in code
    assert "deepfake-image-detection/artifacts" in code
    assert "test_benchmark_report.json" in code
    assert "index.json" in code
    assert "drive.mount" in code
