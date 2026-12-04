"""C04 paired report regression tests with mock provider and synthetic images."""

from copy import deepcopy
import json
import tkinter as tk

import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_contract import MarionetteLinesPhotoRetakes, MarionetteLinesRetakes
from test_evidence_viewer import tk_runtime
from test_paired_report_ui import finish, prepare as prepare_window, send

from test_mentolabial_paired_report import MISSING
from test_paired_report_session import pictures, prepare
from test_perioral_lines_paired_report import lines_candidate
from test_vision_provider import envelope

REGION = "MARIONETTE_LINES"
TARGET = "mouth_corner_lower_crease"


def marionette_candidate(data=None):
    data = lines_candidate() if data is None else data
    front, profile = data["photos"]
    front["region_checks"][REGION] = dict(
        visibility="complete", visible_subregions=[TARGET],
        supported_features=[dict(subregion=TARGET, features=["crease"])], reason_codes=[])
    profile["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(
        assessment="assessable", conclusion="candidate_observed",
        observation_ids=[TARGET], evidence_photo_ids=[])
    data["observations"].append(dict(
        observation_id=TARGET, region_code=REGION, subregion=TARGET,
        side="unknown", reference=None, feature="crease", appearance="visible",
        evidence=[dict(photo_id="P01", view="front", subregion=TARGET)],
        uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("case", ["observed", "swapped", "pending", "limited", "blocked",
                                  "profile", "neighbor", "duplicate", "empty", "v16"])
def test_c04_paired_report(pictures, monkeypatch, case):
    data = marionette_candidate()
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
    elif case == "neighbor":
        observation["evidence"][0]["subregion"] = "nasolabial_fold_segment"
    elif case == "duplicate":
        data["observations"].append(dict(observation, observation_id="duplicate"))
        region["observation_ids"].append("duplicate")

    session, calls, _ = prepare(pictures, monkeypatch, marionette_lines=case != "v16",
        perioral_lines=case == "v16", views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case in {"profile", "neighbor", "duplicate", "empty", "v16"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID", report.full_text
            return
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v17"
        assert len(report.regions) == 23
        assert "二十三部位" in json.loads(calls[0].content)["messages"][0]["content"]
        item = report.regions[-1]
        assert item.code == REGION
        if case in {"observed", "swapped"}:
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


def test_c04_window_uses_fixed_size_and_displays_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), marionette_lines=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(marionette_candidate()))
        assert window._session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        assert window.reduce_images is None
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "一段皮肤折线" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P01"}
    finally:
        window.close()


def test_c04_rejects_v16_confirmation_without_sending(pictures, monkeypatch):
    earlier, earlier_calls, _ = prepare(pictures, monkeypatch, perioral_lines=True)
    try:
        session, calls, _ = prepare(pictures, monkeypatch, marionette_lines=True)
        try:
            assert session.execute_once(earlier.challenge).error_code == "REMOTE_NOT_AUTHORIZED"
            assert not earlier_calls and not calls
        finally:
            session.close()
    finally:
        earlier.close()


def test_c04_retake_limits():
    item = dict(region_code=REGION, subregion=TARGET, required_view="front", action_code="add_view")
    for annotation, cap in ((MarionetteLinesPhotoRetakes, 70), (MarionetteLinesRetakes, 24)):
        adapter = TypeAdapter(annotation)
        assert len(adapter.validate_python([item] * cap)) == cap
        with pytest.raises(ValidationError):
            adapter.validate_python([item] * (cap + 1))


def test_c04_preserves_photo_scoped_retake_plan(pictures, monkeypatch):
    data = marionette_candidate()
    front, profile = data["photos"]
    for code, result in data["regions"].items():
        if code == "JAWLINE":
            continue
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
        front["region_checks"][code] = dict(MISSING, reason_codes=["occluded", "low_detail"])
        profile["region_checks"][code] = deepcopy(MISSING)
    data["observations"] = [o for o in data["observations"] if o["region_code"] == "JAWLINE"]
    session, calls, _ = prepare(pictures, monkeypatch, marionette_lines=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        front, profile = report.photos
        assert 0 < len(front.retake_requirements) <= 70
        assert {item.action_code for item in front.retake_requirements if item.region_code == REGION} == {
            "remove_occlusion", "increase_detail"}
        assert not any(item.region_code == REGION for item in profile.retake_requirements)
        assert len(calls) == 1
    finally:
        session.close()
