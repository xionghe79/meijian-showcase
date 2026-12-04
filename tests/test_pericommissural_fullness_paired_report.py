"""C06 paired report regression tests with mock provider and synthetic images."""

from copy import deepcopy
import json
import tkinter as tk

import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_contract import PericommissuralFullnessPhotoRetakes, PericommissuralFullnessRetakes
from test_evidence_viewer import tk_runtime
from test_paired_report_ui import finish, prepare as prepare_window, send

from test_mentolabial_paired_report import MISSING
from test_paired_report_session import pictures, prepare
from test_brow_tail_paired_report import brow_tail_candidate
from test_eye_shape_paired_report import eye_shape_candidate
from test_lateral_canthus_paired_report import candidate_with_observation_count
from test_marionette_lines_paired_report import marionette_candidate
from test_mentolabial_paired_report import mentolabial_candidate
from test_mouth_corner_paired_report import corner_candidate
from test_perioral_lines_paired_report import lines_candidate
from test_tear_trough_paired_report import tear_trough_candidate
from test_under_eye_paired_report import under_eye_candidate
from test_vision_provider import envelope

REGION = "PERICOMMISSURAL_FULLNESS"
TARGET = "lower_outer_mouth_corner"


def fullness_candidate(data=None):
    data = marionette_candidate() if data is None else data
    front, profile = data["photos"]
    front["region_checks"][REGION] = dict(
        visibility="complete", visible_subregions=[TARGET],
        supported_features=[dict(subregion=TARGET, features=["contour"])], reason_codes=[])
    profile["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(
        assessment="assessable", conclusion="candidate_observed",
        observation_ids=[TARGET], evidence_photo_ids=[])
    data["observations"].append(dict(
        observation_id=TARGET, region_code=REGION, subregion=TARGET,
        side="unknown", reference=None, feature="contour", appearance="visible",
        evidence=[dict(photo_id="P01", view="front", subregion=TARGET)],
        uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("case", ["observed", "swapped", "pending", "limited", "blocked",
                                  "profile", "neighbor", "c04", "c05", "c09", "multiface", "side_label", "duplicate", "empty", "v17"])
def test_c06_paired_report(pictures, monkeypatch, case):
    data = fullness_candidate()
    photo_check = data["photos"][0]["region_checks"][REGION]
    observation = data["observations"][-1]
    region = data["regions"][REGION]
    views = ("front", "left_profile")
    if case == "swapped":
        views = views[::-1]
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for result in data["regions"].values():
            result["evidence_photo_ids"] = [ids[pid] for pid in result["evidence_photo_ids"]]
        for finding in data["observations"]:
            for evidence in finding["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
    elif case in {"pending", "limited", "empty"}:
        data["observations"].pop()
        region["observation_ids"] = []
        if case == "pending":
            region.update(assessment="partial", conclusion="undetermined")
        elif case == "limited":
            region.update(assessment="unassessable", conclusion="undetermined")
            photo_check.update(visibility="partial", supported_features=[], reason_codes=["occluded"])
        else:
            region.update(conclusion="no_candidate_returned", evidence_photo_ids=["P01"])
    elif case == "blocked":
        photo_check["reason_codes"] = ["occluded"]
    elif case == "profile":
        observation["evidence"][0].update(photo_id="P02", view="left_profile")
    elif case in {"neighbor", "c04", "c05", "c09"}:
        observation["evidence"][0]["subregion"] = {
            "neighbor": "nasolabial_fold_segment", "c04": "mouth_corner_lower_crease",
            "c05": "oral_commissure", "c09": "jawline_segment",
        }[case]
    elif case == "multiface":
        front = data["photos"][0]
        front.update(face_count=2, face_assessability="multiple_faces")
        front["region_checks"] = {code: deepcopy(MISSING) for code in data["regions"]}
    elif case == "side_label":
        observation["side"] = "left"
    elif case == "duplicate":
        data["observations"].append(dict(observation, observation_id="duplicate"))
        region["observation_ids"].append("duplicate")

    session, calls, _ = prepare(pictures, monkeypatch, pericommissural_fullness=case != "v17",
        marionette_lines=case == "v17", views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case in {"profile", "neighbor", "c04", "c05", "c09", "multiface", "side_label", "duplicate", "empty", "v17"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID", report.full_text
            assert "观察条数超限" not in report.full_text
            return
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v18"
        assert len(report.regions) == 24
        request = json.loads(calls[0].content)
        prompt = request["messages"][0]["content"]
        schema, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 32
        assert "二十四部位合计最多 32 条观察" in rules
        assert request["max_tokens"] == 8192
        item = report.regions[-1]
        assert item.code == REGION
        if case in {"observed", "swapped"}:
            assert next(r for r in report.regions if r.code == "MARIONETTE_LINES").observations
            photo_id = "P02" if case == "swapped" else "P01"
            assert item.evidence_photo_ids == (photo_id,)
            session.evidence_image(result, region_code=REGION, observation_id=TARGET, photo_id=photo_id).close()
        elif case == "pending":
            assert item.limitations == ("assessment_incomplete",)
        else:
            assert (item.assessment, item.conclusion) == ("unassessable", "undetermined")
            assert not item.observations and not item.evidence_photo_ids
            assert any(i.basis.region_code == REGION and i.basis.action_code == "remove_occlusion"
                       for i in session.project_guidance(result).items)
    finally:
        session.close()


def test_c06_window_uses_fixed_size_and_displays_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), pericommissural_fullness=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(fullness_candidate()))
        assert window._session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        assert window.reduce_images is None
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "局部凸起轮廓" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P01"}
    finally:
        window.close()


def test_c06_rejects_v17_confirmation_without_sending(pictures, monkeypatch):
    earlier, earlier_calls, _ = prepare(pictures, monkeypatch, marionette_lines=True)
    try:
        session, calls, _ = prepare(pictures, monkeypatch, pericommissural_fullness=True)
        try:
            assert session.execute_once(earlier.challenge).error_code == "REMOTE_NOT_AUTHORIZED"
            assert not earlier_calls and not calls
        finally:
            session.close()
    finally:
        earlier.close()


def test_c06_retake_limits():
    item = dict(region_code=REGION, subregion=TARGET, required_view="front", action_code="add_view")
    for annotation, cap in ((PericommissuralFullnessPhotoRetakes, 73), (PericommissuralFullnessRetakes, 24)):
        adapter = TypeAdapter(annotation)
        assert len(adapter.validate_python([item] * cap)) == cap
        with pytest.raises(ValidationError):
            adapter.validate_python([item] * (cap + 1))


def test_c06_preserves_photo_scoped_retake_plan(pictures, monkeypatch):
    data = fullness_candidate()
    front, profile = data["photos"]
    for code, result in data["regions"].items():
        if code == "JAWLINE":
            continue
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
        front["region_checks"][code] = dict(MISSING, reason_codes=["occluded", "low_detail"])
        profile["region_checks"][code] = deepcopy(MISSING)
    data["observations"] = [o for o in data["observations"] if o["region_code"] == "JAWLINE"]
    session, calls, _ = prepare(pictures, monkeypatch, pericommissural_fullness=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        front, profile = report.photos
        assert 0 < len(front.retake_requirements) <= 73
        assert {item.action_code for item in front.retake_requirements if item.region_code == REGION} == {
            "remove_occlusion", "increase_detail"}
        assert not any(item.region_code == REGION for item in profile.retake_requirements)
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("count", [32, 33])
def test_c06_observation_budget_diagnostic(pictures, monkeypatch, count):
    draft = candidate_with_observation_count(count - 10)
    draft = eye_shape_candidate(brow_tail_candidate(under_eye_candidate(draft)))
    draft = corner_candidate(mentolabial_candidate(tear_trough_candidate(draft)))
    draft = fullness_candidate(marionette_candidate(lines_candidate(draft, include_c07=True)))
    assert len(draft["observations"]) == count
    session, calls, _ = prepare(pictures, monkeypatch, pericommissural_fullness=True,
        handler=lambda _: envelope(draft))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if count == 32:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == 32
            assert "观察条数超限" not in report.full_text
        else:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
            assert result.contract_diagnostic.category == "collection_constraint"
            assert result.contract_diagnostic.location == "PericommissuralFullnessPairedCandidate.observations"
            assert "观察条数超限，实际 33 条，上限 32 条。" in report.full_text
            assert not any(region.observations for region in report.regions)
    finally:
        session.close()
