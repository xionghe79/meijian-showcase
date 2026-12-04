"""Retake consistency through the actual pair pipeline, synthetic photos only."""

from contextlib import closing
from copy import deepcopy

import pytest

from test_paired_report_session import pictures, offline, paired_candidate, prepare, inject_backend_candidate


def sample():
    data = paired_candidate()
    # P02 is already left_profile. These still-needed oblique views are absent.
    for code in ("B04", "B08"):
        data["regions"][code]["retake_requirements"][0]["required_view"] = "left_oblique"
    return data


def suggest(data, code, subregion, view, action="add_view", reasons=("missing_view",)):
    item = dict(region_code=code, subregion=subregion, required_view=view, action_code=action)
    data["regions"][code].update(assessment="partial", limitations=list(reasons), retake_requirements=[item])
    return item


def missing_chin_projection():
    data = sample()
    # This synthetic case has no projection candidate: only the original front
    # chin contour. Profile contour/transition are visible, projection is not.
    data["observations"] = [o for o in data["observations"] if o["observation_id"] != "SIDE_C08"]
    data["regions"]["C08"].update(observation_ids=["O_C08"], evidence_photo_ids=["P01"])
    data["photos"][1]["region_checks"]["C08"]["supported_features"][0]["features"].remove("relative_projection")
    return data


def run_pair(pictures, monkeypatch, data, *, rejected):
    original = deepcopy(data)
    inject_backend_candidate(monkeypatch, data)
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        report = session.project(result)
        if rejected:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_graph")
            assert result.contract_diagnostic.location == "backend_retake_plan"
            assert result.contract_diagnostic.retake_context is not None
            assert "规则说明：" in report.full_text
            assert all(not r.observations for r in report.regions)
        else:
            assert result.error_code is None and report.status == "partial"
            assert len(result._response.observations) == len(data["observations"])
            assert [r.model_dump() for r in result._response.regions.values()] == list(data["regions"].values())
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
    assert len(calls) == 1 and data == original
    return result


@pytest.mark.parametrize("code,subregion,view", [
    ("B08", "columella", "front"),
    ("B04", "alar_base", "front"), ("B04", "nasolabial_junction", "front"),
    ("B07", "nasal_bridge", "front"), ("B07", None, "front"),
    ("B08", "nasal_tip", "front"),
])
def test_wrong_or_already_present_view_cannot_publish(pictures, monkeypatch, code, subregion, view):
    data = sample()
    suggest(data, code, subregion, view)
    run_pair(pictures, monkeypatch, data, rejected=True)


def test_columella_contour_already_observed_in_profile_still_cannot_request_front(pictures, monkeypatch):
    data = sample()
    data["photos"][1]["region_checks"]["B08"] = dict(visibility="partial", visible_subregions=["columella"],
        supported_features=[dict(subregion="columella", features=["contour", "transition"])], reason_codes=["occluded"])
    data["observations"].append(dict(observation_id="COL", region_code="B08", subregion="columella",
        side="midline", feature="contour", appearance="flat", reference=None,
        evidence=[dict(photo_id="P02", view="left_profile", subregion="columella")], uncertainty_codes=["candidate_only"]))
    data["regions"]["B08"]["observation_ids"].append("COL")
    data["regions"]["B08"]["evidence_photo_ids"].append("P02")
    suggest(data, "B08", "columella", "front")
    run_pair(pictures, monkeypatch, data, rejected=True)


@pytest.mark.parametrize("view,action,reasons,local_reason,rejected", [
    ("front", "add_view", ("missing_view", "low_detail"), "low_detail", True),
    ("front", "increase_detail", ("low_detail",), "low_detail", False),
    ("front", "remove_occlusion", ("occluded",), "occluded", False),
    ("front", "increase_detail", ("occluded",), "occluded", True),
    ("front", "remove_occlusion", ("low_detail",), "low_detail", True),
    ("front", "increase_detail", ("low_detail",), "missing_view", True),
    ("left_profile", "increase_detail", ("low_detail",), "low_detail", True),
])
def test_same_angle_improvement_requires_the_right_action_and_local_basis(
        pictures, monkeypatch, view, action, reasons, local_reason, rejected):
    data = sample()
    data["photos"][0]["region_checks"]["B08"]["reason_codes"] = [local_reason]
    suggest(data, "B08", "nasal_tip", view, action, reasons)
    run_pair(pictures, monkeypatch, data, rejected=rejected)


@pytest.mark.parametrize("view,action,reasons,local_reason,rejected", [
    ("front", "add_view", ("missing_view",), "missing_view", True),
    ("right_profile", "add_view", ("missing_view",), "missing_view", False),
    ("left_profile", "increase_detail", ("low_detail",), "low_detail", False),
    ("front", "increase_detail", ("low_detail",), "low_detail", True),
])
def test_chin_retake_addresses_missing_projection_not_already_covered_front(
        pictures, monkeypatch, view, action, reasons, local_reason, rejected):
    data = missing_chin_projection()
    data["photos"][1]["region_checks"]["C08"].update(visibility="partial", reason_codes=[local_reason])
    suggest(data, "C08", "chin", view, action, reasons)
    run_pair(pictures, monkeypatch, data, rejected=rejected)


@pytest.mark.parametrize("code,subregion,view", [
    ("B04", "alar_base", "left_oblique"), ("B04", "nasolabial_junction", "right_oblique"),
    ("B07", "nasal_bridge", "right_profile"), ("B08", "columella", "right_oblique"),
])
def test_legal_missing_views_still_publish(pictures, monkeypatch, code, subregion, view):
    data = sample()
    if code == "B07":
        data["photos"][1]["region_checks"][code]["supported_features"][1]["features"].remove("transition")
    suggest(data, code, subregion, view)
    run_pair(pictures, monkeypatch, data, rejected=False)


@pytest.mark.parametrize("view", [None, "unknown"])
def test_unknown_view_is_preserved_without_guessing(pictures, monkeypatch, view):
    data = sample()
    suggest(data, "B08", "columella", view)
    result = run_pair(pictures, monkeypatch, data, rejected=False)
    assert result._response.regions["B08"].retake_requirements[0].required_view == view


@pytest.mark.parametrize("owner", [0, 1])
def test_photo_level_suggestions_use_collection_and_their_own_quality_basis(pictures, monkeypatch, owner):
    data = sample()
    data["photos"][0]["region_checks"]["B08"]["reason_codes"] = ["low_detail"]
    data["photos"][owner]["retake_requirements"] = [dict(region_code="B08", subregion="nasal_tip",
        required_view="front", action_code="increase_detail")]
    run_pair(pictures, monkeypatch, data, rejected=owner != 0)


def test_photo_level_wrong_angle_is_not_ignored(pictures, monkeypatch):
    data = sample()
    data["photos"][1]["retake_requirements"] = [dict(region_code="B08", subregion="columella",
        required_view="front", action_code="add_view")]
    run_pair(pictures, monkeypatch, data, rejected=True)


def test_unrelated_region_occlusion_cannot_justify_nose_tip_retake(pictures, monkeypatch):
    data = sample()
    data["photos"][0]["region_checks"]["B04"]["reason_codes"] = ["occluded"]
    suggest(data, "B08", "nasal_tip", "front", "remove_occlusion", ("occluded",))
    run_pair(pictures, monkeypatch, data, rejected=True)


@pytest.mark.parametrize("code,subregion", [("B07", "nasal_bridge"), ("C08", "chin")])
def test_real_front_quality_issue_cannot_mask_the_only_remaining_profile_gap(pictures, monkeypatch, code, subregion):
    data = missing_chin_projection() if code == "C08" else sample()
    if code == "B07":
        data["photos"][1]["region_checks"][code]["supported_features"][1]["features"].remove("transition")
    data["photos"][0]["region_checks"][code].update(visibility="partial", reason_codes=["low_detail"])
    suggest(data, code, subregion, "front", "increase_detail", ("low_detail",))
    run_pair(pictures, monkeypatch, data, rejected=True)


@pytest.mark.parametrize("code,subregion", [("B07", "nasal_bridge"), ("C08", "chin")])
def test_front_detail_improvement_is_legal_when_another_retake_covers_the_profile_gap(
        pictures, monkeypatch, code, subregion):
    data = missing_chin_projection() if code == "C08" else sample()
    if code == "B07":
        data["photos"][1]["region_checks"][code]["supported_features"][1]["features"].remove("transition")
    data["photos"][0]["region_checks"][code].update(visibility="partial", reason_codes=["low_detail"])
    suggest(data, code, subregion, "front", "increase_detail", ("low_detail", "missing_view"))
    data["regions"][code]["retake_requirements"].append(dict(region_code=code, subregion=subregion,
        required_view="right_profile", action_code="add_view"))
    run_pair(pictures, monkeypatch, data, rejected=False)


@pytest.mark.parametrize("view", [None, "unknown"])
@pytest.mark.parametrize("code,subregion", [("B07", "nasal_bridge"), ("C08", "chin")])
def test_scoped_unknown_add_view_can_accompany_a_justified_front_improvement(
        pictures, monkeypatch, view, code, subregion):
    data = missing_chin_projection() if code == "C08" else sample()
    if code == "B07":
        data["photos"][1]["region_checks"][code]["supported_features"][1]["features"].remove("transition")
    data["photos"][0]["region_checks"][code].update(visibility="partial", reason_codes=["low_detail"])
    suggest(data, code, subregion, "front", "increase_detail", ("low_detail", "missing_view"))
    data["regions"][code]["retake_requirements"].append(dict(region_code=code, subregion=subregion,
        required_view=view, action_code="add_view"))
    result = run_pair(pictures, monkeypatch, data, rejected=False)
    assert result._response.regions[code].retake_requirements[1].required_view == view


def test_unknown_retake_for_another_subregion_cannot_cover_the_bridge_gap(pictures, monkeypatch):
    data = sample()
    data["photos"][1]["region_checks"]["B07"]["supported_features"][1]["features"].remove("transition")
    data["photos"][0]["region_checks"]["B07"].update(visibility="partial", reason_codes=["low_detail"])
    suggest(data, "B07", "nasal_bridge", "front", "increase_detail", ("low_detail", "missing_view"))
    data["regions"]["B07"]["retake_requirements"].append(dict(region_code="B07", subregion="nasal_dorsum",
        required_view="unknown", action_code="add_view"))
    run_pair(pictures, monkeypatch, data, rejected=True)
