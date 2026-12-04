"""Readiness of expanded region reports with scoped quality markers."""

from dataclasses import replace

import pytest

from meijian_v2 import paired_report_session
from meijian_v2.candidate_diagnostics import (
    capture_backend_plan_failure, capture_retake_failure, collect_candidate_diagnostic,
)
from meijian_v2.media import PreprocessConfig
from meijian_v2.vision_validation import (
    ContractValidationError, incomplete_assessment_has_no_photo_gap, validate_response,
)
from test_face_pilot import cartoon
from test_jawline_paired_report import jawline_candidate
from test_oral_paired_report import oral_candidate
from test_paired_report_session import offline, pictures, prepare
from test_vision_provider import envelope


@pytest.mark.parametrize(("region", "index", "cause"), [
    ("JAWLINE", 0, "low_detail"), ("JAWLINE", 0, "local"),
    ("PHILTRUM", 1, "low_detail"), ("VERMILION", 1, "occluded"),
])
def test_v3_preserves_partial_when_quality_is_on_an_unrelated_view(pictures, monkeypatch, region, index, cause):
    data = jawline_candidate()
    if region == "VERMILION":
        part = data["photos"][0]["region_checks"][region]
        part.update(visibility="complete", reason_codes=[])
        part["visible_subregions"].append("lower_vermilion")
        part["supported_features"].append(dict(subregion="lower_vermilion", features=["contour"]))
    data["regions"][region]["assessment"] = "partial"
    if cause == "local":
        pictures[index].write_bytes(cartoon(size=(320, 240)))
    else:
        data["photos"][index]["region_checks"][region]["reason_codes"] = [cause]
    session, calls, _ = prepare(pictures, monkeypatch, jawline=True,
        preprocess_config=PreprocessConfig("max_edge_2048"), handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        found = next(r for r in report.regions if r.code == region)
        assert found.limitations == ("assessment_incomplete",), report.full_text
        assert found.assessment == "partial" and not found.retake_requirements
        assert [o.model_dump() for o in result._response.observations] == data["observations"]
        assert len(calls) == 1
    finally:
        session.close()


def test_v3_planning_failure_has_region_and_rule(pictures, monkeypatch):
    data = jawline_candidate()
    data["observations"] = [o for o in data["observations"] if o["region_code"] != "JAWLINE"]
    data["regions"]["JAWLINE"].update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
    session, _, _ = prepare(pictures, monkeypatch, jawline=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        detail = result.contract_diagnostic.backend_plan_context
        assert detail is not None
        assert (detail.region_code, detail.rule, detail.assessment) == (
            "JAWLINE", "limited_state_without_basis", "unassessable")
        assert "JAWLINE" in session.project(result).full_text
    finally:
        session.close()


def test_v3_revalidation_keeps_fixed_rule_and_binds_it_to_result(pictures, monkeypatch):
    original = paired_report_session.generate_retake_plan

    def wrong_view(candidate, context):
        plan = original(candidate, context)
        return replace(plan, items=tuple(replace(item, required_view="front")
            if item.region_code == "JAWLINE" else item for item in plan.items))

    monkeypatch.setattr(paired_report_session, "generate_retake_plan", wrong_view)
    session, _, _ = prepare(pictures, monkeypatch, jawline=True,
        handler=lambda _: envelope(jawline_candidate(partial=True)))
    try:
        result = session.execute_once(session.challenge)
        detail = result.contract_diagnostic.retake_context
        assert result.error_code == "MODEL_OUTPUT_INVALID" and detail is not None
        assert (detail.region_code, detail.validation_rule, detail.scope, detail.photo_id) == (
            "JAWLINE", "retake_view", "region", None)
        assert "retake_view" in session.project(result).full_text
        other, other_calls, _ = prepare(pictures, monkeypatch, jawline=True)
        try:
            with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
                other.project(result)
            assert not other_calls
        finally:
            other.close()
        object.__setattr__(detail, "validation_rule", "private-value")
        with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
            session.project(result)
    finally:
        session.close()


def test_v3_diagnostic_allowlist_rejects_arbitrary_codes_and_uses_input_photo_labels():
    item = dict(region_code="JAWLINE", subregion="jawline_segment", required_view="left_profile",
        action_code="increase_detail", scope="photo", photo_id="fixture-private-b",
        missing_targets=(("jawline_segment", "contour"),))
    with collect_candidate_diagnostic(photo_ids=("fixture-private-a", "fixture-private-b"),
            schema_version="meijian.vision.v3") as state:
        capture_backend_plan_failure("limited_state_without_basis", region_code="private", assessment="partial")
        capture_retake_failure("backend_retake_plan", validation_rule="private", **item)
        capture_retake_failure("retake_view", **(item | {"subregion": "private"}))
        assert state.detail is None
        capture_retake_failure("retake_view", **item)
        assert state.detail.retake_context.photo_id == "P02"
        assert "fixture-private" not in repr(state.detail)
    with collect_candidate_diagnostic(schema_version="meijian.vision.v2") as state:
        capture_backend_plan_failure("limited_state_without_basis", region_code="JAWLINE", assessment="partial")
        capture_retake_failure("retake_view", **item)
        assert state.detail is None


@pytest.mark.parametrize("blocker", ["relevant_quality", "unknown", "declaration", "orientation", "conflicting_views"])
def test_only_unrelated_quality_can_be_ignored(pictures, monkeypatch, blocker):
    data = jawline_candidate()
    data["regions"]["JAWLINE"]["assessment"] = "partial"
    session, _, _ = prepare(pictures, monkeypatch, jawline=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        response = result._response
        front, side = response.photos
        if blocker == "relevant_quality":
            payload = response.model_dump()
            payload["photos"][1]["region_checks"]["JAWLINE"]["reason_codes"] = ["occluded"]
            with collect_candidate_diagnostic() as diagnostic:
                with pytest.raises(ContractValidationError):
                    validate_response(payload, result._request)
                assert diagnostic.detail.location == "assessment_incomplete"
        else:
            changes = {
                "unknown": {"observed_view": "unknown", "declared_view": "unknown", "quality_reasons": ["low_resolution"]},
                "declaration": {"declared_view": "right_profile"},
                "orientation": {"orientation_status": "conflict"},
                "conflicting_views": {"reason_codes": ["conflicting_views"]},
            }[blocker]
            assert not incomplete_assessment_has_no_photo_gap("JAWLINE", response.regions["JAWLINE"],
                [front.model_copy(update=changes), side], schema_version=response.schema_version)
    finally:
        session.close()


def test_v2_keeps_legacy_quality_scope(pictures, monkeypatch):
    data = oral_candidate()
    data["regions"]["PHILTRUM"]["assessment"] = "partial"
    data["photos"][1]["region_checks"]["PHILTRUM"]["reason_codes"] = ["low_detail"]
    session, _, _ = prepare(pictures, monkeypatch, oral=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID"
        assert result.contract_diagnostic.backend_plan_context is None
    finally:
        session.close()
