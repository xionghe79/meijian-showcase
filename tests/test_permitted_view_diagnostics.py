"""Precise view diagnostics without real images, configuration or network."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import astuple

import pytest

from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic
from meijian_v2.vision_contract import CandidateData
from meijian_v2.vision_validation import ContractValidationError, permitted_view, validate_candidate
from test_paired_report_session import pictures, offline, paired_candidate, prepare


def invalid_view_candidate(kind):
    data = paired_candidate()
    if kind == "front":
        data["observations"][0].update(feature="contour", appearance="concave")
        data["photos"][0]["region_checks"]["B04"]["supported_features"][0]["features"].append("contour")
    elif kind == "profile":
        obs = next(o for o in data["observations"] if o["region_code"] == "B08")
        obs["evidence"].append(dict(photo_id="P02", view="left_profile", subregion="nasal_tip"))
        data["regions"]["B08"]["evidence_photo_ids"].append("P02")
        data["photos"][1]["region_checks"]["B08"] = dict(visibility="partial",
            visible_subregions=["nasal_tip"], supported_features=[dict(subregion="nasal_tip", features=["contour"])],
            reason_codes=["missing_view"])
    elif kind == "unknown":
        data["photos"][1]["observed_view"] = "unknown"
        for obs in data["observations"]:
            for evidence in obs["evidence"]:
                if evidence["photo_id"] == "P02":
                    evidence["view"] = "unknown"
        for code in ("B07", "C08"):
            data["regions"][code].update(assessment="partial", limitations=["missing_view"],
                retake_requirements=[dict(region_code=code, subregion=None, required_view=None, action_code="add_view")])
    else:
        raise AssertionError("unknown synthetic case")
    return data


@pytest.mark.parametrize("kind,expected", [
    ("front", ("P01", "B04", "alar_base", "contour", "front",
               ("left_oblique", "right_oblique", "left_profile", "right_profile"))),
    ("profile", ("P02", "B08", "nasal_tip", "contour", "left_profile", ("front",))),
    ("unknown", ("P02", "B07", "nasal_bridge", "contour", "unknown", ("left_profile", "right_profile"))),
])
def test_exact_rejected_tuple_survives_pipeline_without_salvage(
        pictures, monkeypatch, caplog, capsys, kind, expected):
    data = invalid_view_candidate(kind)
    CandidateData.model_validate(data)
    original = deepcopy(data)
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data, views=("front", "unknown"))
    with closing(session):
        result = session.execute_once(session.challenge)
        view = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and result.failure_phase == "candidate_graph"
        assert result.contract_diagnostic.location == "permitted_view"
        detail = getattr(result.contract_diagnostic, "view_context", None)
        assert detail is not None
        assert astuple(detail) == expected
        assert all(permitted_view(detail.region_code, detail.subregion, detail.feature, v)
                   for v in detail.allowed_views)
        assert f"照片：{expected[0]}" in view.full_text and "模型观察视角" in view.full_text
        assert "允许视角" in view.full_text and expected[2] in view.full_text
        assert view.status == "failed" and all("可见候选：" not in r.text for r in view.regions)
        assert not session._photos.is_open
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
    assert data == original and len(calls) == 1
    output = capsys.readouterr()
    text = view.full_text + repr(detail) + caplog.text + output.out + output.err
    assert "PRIVATE" not in text and "data:image" not in text and str(pictures[0]) not in text


@pytest.mark.parametrize("field,value", [
    ("photo_id", "PRIVATE"), ("region_code", "B08"), ("subregion", "nasal_tip"),
    ("feature", "shadow"), ("observed_view", "unknown"), ("allowed_views", ("front",)),
])
def test_each_view_diagnostic_field_is_bound_to_report_signature(pictures, monkeypatch, field, value):
    session, _, _ = prepare(pictures, monkeypatch, candidate=invalid_view_candidate("front"))
    with closing(session):
        result = session.execute_once(session.challenge)
        detail = getattr(result.contract_diagnostic, "view_context", None)
        assert detail is not None
        object.__setattr__(detail, field, value)
        with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
            session.project(result)


def test_backend_photo_order_anonymizes_arbitrary_ids_and_context_stays_thread_local(draft, context):
    draft["photos"][0].update(photo_id="PRIVATE-PHOTO", observed_view="left_profile")
    draft["observations"][0].update(observation_id="PRIVATE-OBSERVATION")
    draft["observations"][0]["evidence"][0].update(photo_id="PRIVATE-PHOTO", view="left_profile")
    draft["regions"]["B08"].update(observation_ids=["PRIVATE-OBSERVATION"], evidence_photo_ids=["PRIVATE-PHOTO"])
    context.request.photos[0].photo_id = "PRIVATE-PHOTO"
    context.request.photos[0].declared_view = "unknown"
    context.photo_checks[0].photo_id = "PRIVATE-PHOTO"
    context.photo_checks[0].orientation_status = "unknown"
    def run():
        with collect_candidate_diagnostic() as state:
            with pytest.raises(ContractValidationError, match="^VISION_CONTRACT_INVALID$"):
                validate_candidate(draft, context)
        assert state.detail.location == "permitted_view"
        detail = getattr(state.detail, "view_context", None)
        assert detail is not None and detail.photo_id == "P01"
        assert "PRIVATE" not in repr(state)
        return detail
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _: run(), range(2)))
    assert first == second and first is not second
    with collect_candidate_diagnostic() as state:
        assert state.detail is None


@pytest.mark.parametrize("bad_field", ["photo_index", "region_code", "subregion", "feature", "observed_view", "allowed_views"])
def test_unknown_context_values_never_escape_or_replace_first_failure(bad_field):
    from meijian_v2.candidate_diagnostics import capture_permitted_view_failure, capture_graph_failure
    values = dict(photo_index=0, region_code="B04", subregion="alar_base", feature="contour",
        observed_view="front", allowed_views=("left_profile", "right_profile"))
    values[bad_field] = ("PRIVATE",) if bad_field == "allowed_views" else "PRIVATE"
    with collect_candidate_diagnostic() as state:
        capture_permitted_view_failure(**values)
        assert state.detail is None
        capture_graph_failure("evidence_view")
        first = state.detail
        values.update(photo_index=0, region_code="B04", subregion="alar_base", feature="contour",
            observed_view="front", allowed_views=("left_profile", "right_profile"))
        capture_permitted_view_failure(**values)
        assert state.detail is first
