"""Graph rejection diagnostics use generated photos and one fake request only."""

from copy import deepcopy
from contextlib import closing

import pytest

from meijian_v2.vision_contract import CandidateData
from test_paired_report_session import pictures, offline, paired_candidate, prepare, inject_backend_candidate


@pytest.mark.parametrize("kind,rule", [
    ("photo", "photo_binding"), ("union", "region_evidence"),
    ("coverage", "complete_coverage"), ("view", "evidence_view"),
    ("capability", "evidence_support"), ("side", "orientation_required"),
    ("conflict", "comparable_conflict"), ("provider", "provider_failure_reserved"),
    ("retake", "missing_view_retake"),
])
def test_graph_failure_reaches_signed_report_without_salvage_or_retry(
        pictures, monkeypatch, caplog, capsys, kind, rule):
    data = paired_candidate()
    if kind == "photo":
        data["photos"][1]["photo_id"] = "SYNTHETIC-PRIVATE"
    elif kind == "union":
        data["regions"]["B07"]["evidence_photo_ids"] = ["P01"]
        inject_backend_candidate(monkeypatch, data)
    elif kind == "coverage":
        data["photos"][1]["region_checks"]["B07"]["supported_features"][0]["features"] = ["shadow"]
    elif kind == "view":
        data["observations"][-1]["evidence"][0]["view"] = "front"
    elif kind == "capability":
        data["photos"][0]["region_checks"]["B04"]["supported_features"][0]["features"] = ["contour"]
    elif kind == "side":
        data["observations"][0]["side"] = "left"
    elif kind == "conflict":
        other = deepcopy(data["observations"][-1])
        other.update(observation_id="SYNTHETIC-PRIVATE", appearance="posterior")
        data["observations"].append(other)
        data["regions"]["C08"]["observation_ids"].append("SYNTHETIC-PRIVATE")
    elif kind == "provider":
        data["photos"][0]["reason_codes"] = ["provider_failure"]
    elif kind == "retake":
        for retake in data["regions"]["B04"]["retake_requirements"]:
            retake["action_code"] = "even_lighting"
        inject_backend_candidate(monkeypatch, data)
    CandidateData.model_validate(data)  # These must get past candidate_contract.
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        view = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and result.failure_phase == "candidate_graph"
        assert result.remote_api_called and view.status == "failed"
        detail = result.contract_diagnostic
        assert detail is not None
        assert (detail.category, detail.location) == ("graph_rule", rule)
        assert rule in view.full_text and "关联规则诊断" in view.full_text
        if kind == "coverage":
            assert "完整覆盖检查：B07" in view.full_text
            assert "引用照片：P01, P02" in view.full_text
            assert "缺少目标子区或属性支持" in view.full_text
        assert all("可见候选：" not in r.text for r in view.regions)
        assert not session._photos.is_open
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
    assert len(calls) == 1
    captured = capsys.readouterr()
    exposed = repr(detail) + view.full_text + caplog.text + captured.out + captured.err
    assert "PRIVATE" not in exposed and "data:image" not in exposed


def test_graph_diagnostic_never_copies_untrusted_rule_or_overwrites_first():
    from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic, capture_graph_failure
    with collect_candidate_diagnostic() as state:
        capture_graph_failure("SYNTHETIC-PRIVATE")
        assert state.detail is None
        capture_graph_failure("evidence_view")
        first = state.detail
        capture_graph_failure("orientation_required")
        assert state.detail is first and first.location == "evidence_view"
    with collect_candidate_diagnostic() as state:
        assert state.detail is None


def test_evidence_support_uses_active_dictionary_and_anonymous_input_order():
    from meijian_v2.candidate_diagnostics import (
        capture_evidence_support_failure, collect_candidate_diagnostic,
    )
    from meijian_v2.vision_contract import ORAL_SUBREGIONS, SCHEMA_VERSION

    with collect_candidate_diagnostic(photo_ids=("SYNTHETIC-PRIVATE",),
                                      schema_version=SCHEMA_VERSION) as state:
        target = dict(photo_index=0, region_code="PHILTRUM",
                      subregion=next(iter(ORAL_SUBREGIONS["PHILTRUM"])), feature="contour")
        capture_evidence_support_failure(**target, reason="SYNTHETIC-PRIVATE")
        assert state.detail is None
        capture_evidence_support_failure(**target, reason="feature_not_supported")
        assert state.detail.support_context.photo_id == "P01"
        assert state.detail.support_context.region_code == "PHILTRUM"
        assert "SYNTHETIC-PRIVATE" not in repr(state.detail)


def test_coverage_diagnostic_allowlists_fields_and_uses_input_order():
    from meijian_v2.candidate_diagnostics import capture_coverage_failure, collect_candidate_diagnostic

    with collect_candidate_diagnostic() as state:
        fields = dict(region_code="B07", photo_indices=(1, 0), reason="target_support",
                      subregion="nasal_bridge", feature="contour")
        for key in fields:
            capture_coverage_failure(**(fields | {key: "SYNTHETIC-PRIVATE"}))
            assert state.detail is None
        capture_coverage_failure(**(fields | {"subregion": None, "feature": None, "reason": "front_view"}))
        assert state.detail.coverage_context.photo_ids == ("P01", "P02")
        first = state.detail
        capture_coverage_failure(**(fields | {"subregion": None, "feature": None, "reason": "profile_view"}))
        assert state.detail is first
