import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "resolution_matched_256_benchmark_v1_1.json"

def test_resolution_matched_256_locked_aggregate_contract():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["status"] == "LOCKED_AGGREGATE_RESULTS"
    assert data["test_cases"] == 301
    b1 = data["2.5d_256"]
    d3 = data["3d_256"]
    paired = data["paired_b1_minus_3d"]

    assert abs(b1["primary_mean_bacc"] - 0.8698979687350819) < 1e-12
    assert abs(b1["macro4_bacc"] - 0.8664121230279913) < 1e-12
    assert abs(b1["macro4_auroc"] - 0.9343324787127578) < 1e-12
    assert abs(b1["macro4_auprc"] - 0.9290601707820021) < 1e-12

    assert abs(d3["primary_mean_bacc"] - 0.6068313459165966) < 1e-12
    assert abs(d3["macro4_bacc"] - 0.6034391508002674) < 1e-12
    assert abs(d3["macro4_auroc"] - 0.6476682309972467) < 1e-12
    assert abs(d3["macro4_auprc"] - 0.5764285384295692) < 1e-12

    assert abs(paired["primary_bacc_difference"] - 0.26306662281848525) < 1e-12
    assert abs(paired["macro4_bacc_difference"] - 0.26297297222772387) < 1e-12
    assert paired["bootstrap_replicates"] == 2000
    assert data["mcnemar_holm"]["holm_significant_targets"] == 4

    assert data["safety"]["case_level_predictions_in_repository"] is False
    assert data["safety"]["test_labels_in_repository"] is False
    assert data["safety"]["checkpoints_in_repository"] is False

def test_resolution_matched_docs_do_not_claim_dimensionality_isolation():
    text = (ROOT / "docs" / "RESOLUTION_MATCHED_BENCHMARK.md").read_text(
        encoding="utf-8"
    ).lower()
    assert "matches in-plane resolution" in text
    assert "does not equate backbone" in text
    assert "inherent advantage" in text
