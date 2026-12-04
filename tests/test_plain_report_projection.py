"""Structured photo evidence from synthetic strict artifacts, never real photos."""

from dataclasses import FrozenInstanceError

import pytest

from meijian_v2.structured_report import build_structured_report
from meijian_v2.vision_contract import BackendContext
from meijian_v2.vision_validation import validate_candidate
from test_paired_report_session import paired_candidate


def source(data=None):
    context = BackendContext(request=dict(schema_version="meijian.vision.v1",
        requested_regions=["B04", "B07", "B08", "C08"],
        photos=[dict(photo_id="P01", declared_view="front", declared_mirror="unknown"),
                dict(photo_id="P02", declared_view="left_profile", declared_mirror="not_mirrored")], declarations={}),
        photo_checks=[dict(photo_id=p, technical_quality="accepted", quality_reasons=[], orientation_status="unknown")
                      for p in ("P01", "P02")],
        provenance=dict(requested_model="synthetic-model", resolved_model_revision=None,
            prompt_version="test.v1", preprocess_version="test.v1", validator_version="v1.0"),
        origin="synthetic_fixture", remote_api_called=False, provider_config_id="test", authorization=None)
    return validate_candidate(data if data is not None else paired_candidate(), context), context.request


def test_observations_keep_their_own_evidence_and_input_order():
    data = paired_candidate()
    data["photos"].reverse()
    data["regions"]["C08"]["evidence_photo_ids"].reverse()
    response, request = source(data)
    report = build_structured_report(response, request)
    chin = report.regions[-1]
    assert hasattr(chin, "observations"), "report discards observation/evidence structure"
    assert chin.evidence_photo_ids == ("P01", "P02")
    assert [o.observation_id for o in chin.observations] == ["O_C08", "SIDE_C08"]
    assert [tuple(e.photo_id for e in o.evidence) for o in chin.observations] == [("P01",), ("P02",)]
    assert chin.observations[-1].reference == "lower_lip"
    assert "下唇" in chin.observations[-1].text and "仅为候选" in chin.observations[-1].text
    assert "candidate_only" not in chin.observations[-1].text
    assert [p.photo_id for p in report.photos] == ["P01", "P02"]
    assert report.display_version == "meijian.report.view.v1"


def test_deep_snapshot_preserves_photo_capabilities_and_retake_records():
    response, request = source()
    report = build_structured_report(response, request)
    assert hasattr(report, "photos"), "report discards photo capability records"
    photo = report.photos[1]
    assert photo.observed_view == "left_profile" and photo.orientation_status == "unknown"
    chin = photo.region_checks[-1]
    assert chin.code == "C08" and chin.visible_subregions == ("chin",)
    assert chin.supported_features == (("chin", ("contour", "transition", "relative_projection")),)
    assert report.regions[0].retake_requirements[0].region_code == "B04"
    original = repr(report)
    response.observations.clear()
    response.photos[1].region_checks["C08"].supported_features.clear()
    assert repr(report) == original
    with pytest.raises(FrozenInstanceError):
        chin.visibility = "none"
    with pytest.raises(FrozenInstanceError):
        report.regions[0].retake_requirements[0].action_code = "single_person"


def test_overview_distinguishes_partial_coverage_and_never_drops_reference():
    response, request = source()
    report = build_structured_report(response, request)
    assert "4个部位有候选观察" in report.overview
    assert "鼻基底：仅部分可评估" in report.overview
    assert "下巴/颏部：可评估" in report.overview
    assert "另有1条" in report.overview
    assert "实际模型版本" not in report.overview
    assert "实际模型版本：未知" in report.full_text


def test_explicit_empty_keeps_region_evidence_without_placeholder_observation():
    data = paired_candidate()
    data["observations"] = [o for o in data["observations"] if o["region_code"] != "B07"]
    data["regions"]["B07"].update(conclusion="no_candidate_returned", observation_ids=[])
    response, request = source(data)
    report = build_structured_report(response, request)
    region = report.regions[1]
    assert hasattr(region, "observations"), "empty result needs structural evidence too"
    assert region.observations == () and region.evidence_photo_ids == ("P01", "P02")
    assert "未返回候选" in report.overview and "不代表正常" in report.overview


def test_partial_undetermined_retains_photo_records_without_conclusion_evidence():
    data = paired_candidate()
    data["observations"] = [o for o in data["observations"] if o["region_code"] != "B08"]
    data["regions"]["B08"].update(conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    response, request = source(data)
    report = build_structured_report(response, request)
    region = report.regions[2]
    assert hasattr(region, "observations"), "undetermined must not acquire placeholder observations"
    assert region.observations == region.evidence_photo_ids == ()
    assert region.retake_requirements and report.photos[0].region_checks[2].visible_subregions
