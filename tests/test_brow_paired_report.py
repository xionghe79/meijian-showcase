"""Eleven-region integration with synthetic images and MockTransport."""

import json
import tkinter as tk

import pytest

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.structured_report import StructuredReportError
from meijian_v2.vision_provider import ProviderError
from test_evidence_viewer import tk_runtime
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_upper_lid_paired_report import upper_lid_candidate
from test_vision_provider import envelope


BROW = "BROW"
OUTLINE = "brow_hair_outline"


def brow_candidate():
    data = upper_lid_candidate()
    front, profile = data["photos"]
    front["region_checks"][BROW] = dict(visibility="complete", visible_subregions=[OUTLINE],
        supported_features=[dict(subregion=OUTLINE, features=["contour"])], reason_codes=[])
    profile["region_checks"][BROW] = dict(visibility="none", visible_subregions=[],
        supported_features=[], reason_codes=["missing_view"])
    data["regions"][BROW] = dict(assessment="assessable", conclusion="candidate_observed",
        evidence_photo_ids=[], observation_ids=[OUTLINE])
    data["observations"].append(dict(observation_id=OUTLINE, region_code=BROW, subregion=OUTLINE,
        side="unknown", reference=None, feature="contour", appearance="rounded",
        evidence=[dict(photo_id="P01", view="front", subregion=OUTLINE)],
        uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("swapped", [False, True])
def test_brow_binds_actual_front(pictures, monkeypatch, swapped):
    data = brow_candidate()
    views = ("unknown", "left_profile")
    if swapped:
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for observation in data["observations"]:
            for evidence in observation["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
        views = views[::-1]
    session, calls, _ = prepare(pictures, monkeypatch, brow=True, views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v6"
        assert len(report.regions) == 11
        assert [r.code for r in report.regions[-2:]] == ["UPPER_EYELID", BROW]
        brow = report.regions[-1]
        assert "一处可见眉缘呈圆缓弧线" in brow.observations[0].text
        photo, wrong = ("P02", "P01") if swapped else ("P01", "P02")
        assert brow.evidence_photo_ids == (photo,)
        session.evidence_image(result, region_code=BROW, observation_id=OUTLINE, photo_id=photo).close()
        with pytest.raises(StructuredReportError):
            session.evidence_image(result, region_code=BROW, observation_id=OUTLINE, photo_id=wrong)
        assert session.project_guidance(result).rules_version == "meijian.retake.rules.brow.v1"
        assert len(calls) == 1
        body = json.loads(calls[0].content)
        assert body["max_tokens"] == 8192 and "十一部位" in body["messages"][0]["content"]
    finally:
        session.close()


@pytest.mark.parametrize("case", ["side", "wrong_subregion", "direction", "attribute", "capability",
                                 "missing_key", "disabled_key", "declared_conflict", "duplicate"])
def test_brow_rejects_invalid_observations(pictures, monkeypatch, case):
    data = brow_candidate()
    observation = data["observations"][-1]
    views = ("front", "left_profile")
    if case == "side":
        observation["evidence"][0].update(photo_id="P02", view="left_profile")
    elif case == "wrong_subregion":
        observation["evidence"][0]["subregion"] = "upper_eyelid_fold"
    elif case == "direction":
        observation["side"] = "left"
    elif case == "attribute":
        observation["appearance"] = "angular"
    elif case == "capability":
        data["photos"][0]["region_checks"][BROW]["supported_features"] = []
    elif case == "missing_key":
        del data["photos"][1]["region_checks"][BROW]
    elif case == "disabled_key":
        data["regions"]["FOREHEAD"] = data["regions"][BROW]
    elif case == "declared_conflict":
        views = ("right_oblique", "left_profile")
    else:
        data["observations"].append(dict(observation, observation_id="duplicate"))
        data["regions"][BROW]["observation_ids"].append("duplicate")
    session, calls, _ = prepare(pictures, monkeypatch, brow=True, views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(calls) == 1
        assert len(session.project(result).regions) == 11
        assert not session.project_guidance(result).items
    finally:
        session.close()


@pytest.mark.parametrize("case", ["empty", "wrong_empty_photo", "occluded", "gap", "side_quality", "front_quality"])
def test_brow_limits_follow_the_actual_evidence(pictures, monkeypatch, case):
    data = brow_candidate()
    region = data["regions"][BROW]
    front, profile = [p["region_checks"][BROW] for p in data["photos"]]
    if case in {"empty", "wrong_empty_photo"}:
        data["observations"].pop()
        region.update(conclusion="no_candidate_returned", observation_ids=[],
                      evidence_photo_ids=["P01" if case == "empty" else "P02"])
    elif case in {"occluded", "gap"}:
        data["observations"].pop()
        front["supported_features"] = []
        region.update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
        if case == "occluded":
            front.update(visibility="none", visible_subregions=[], reason_codes=["occluded"])
    else:
        region["assessment"] = "partial"
        (profile if case == "side_quality" else front)["reason_codes"] = ["low_detail"]
    session, _, _ = prepare(pictures, monkeypatch, brow=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case == "wrong_empty_photo":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        brow = report.regions[-1]
        items = [i.basis for i in session.project_guidance(result).items if i.basis.region_code == BROW]
        if case == "empty":
            assert brow.conclusion == "no_candidate_returned" and not brow.observations and not items
        elif case == "side_quality":
            assert brow.limitations == ("assessment_incomplete",) and not items
        else:
            item, = items
            expected = {"occluded": ("front", "remove_occlusion", "P01"),
                        "gap": ("unknown", "add_view", None),
                        "front_quality": ("front", "increase_detail", "P01")}
            assert (item.required_view, item.action_code, item.photo_id) == expected[case]
    finally:
        session.close()


@pytest.mark.parametrize(("region", "case"), [
    (BROW, "valid"), (BROW, "observed"), (BROW, "empty"), ("UPPER_EYELID", "valid"),
])
def test_v6_conflict_preserves_other_observations(pictures, monkeypatch, region, case):
    data = brow_candidate()
    first, second = data["photos"]
    second["observed_view"] = "front"
    for code, result in data["regions"].items():
        if code in {"CHEEK", region}:
            continue
        for photo in data["photos"]:
            photo["region_checks"][code] = dict(visibility="none", visible_subregions=[],
                supported_features=[], reason_codes=["low_detail"])
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    second["region_checks"][region] = dict(first["region_checks"][region], reason_codes=["conflicting_views"])
    data["observations"] = [o for o in data["observations"]
        if o["region_code"] == "CHEEK" or (case == "observed" and o["region_code"] == region)]
    if case == "valid":
        data["regions"][region].update(assessment="partial", conclusion="undetermined", observation_ids=[])
    elif case == "empty":
        data["regions"][region].update(conclusion="no_candidate_returned", observation_ids=[], evidence_photo_ids=["P01"])
    session, _, _ = prepare(pictures, monkeypatch, brow=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case != "valid":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            assert result.contract_diagnostic.location == "brow_conflict"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        by_code = {r.code: r for r in report.regions}
        limited = by_code[region]
        assert limited.limitations == ("conflicting_views",) and limited.conclusion == "undetermined"
        assert not limited.evidence_photo_ids and not limited.retake_requirements
        assert by_code["CHEEK"].conclusion == "candidate_observed"
        assert all(i.basis.region_code != region for i in session.project_guidance(result).items)
    finally:
        session.close()


def test_v5_rejects_brow_and_v6_rejects_v5_confirmation(pictures, monkeypatch):
    old, old_calls, _ = prepare(pictures, monkeypatch, upper_lid=True, handler=lambda _: envelope(brow_candidate()))
    try:
        result = old.execute_once(old.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(old_calls) == 1
        assert len(old.project(result).regions) == 10
        old_challenge = old.challenge
    finally:
        old.close()
    new, new_calls, _ = prepare(pictures, monkeypatch, brow=True)
    try:
        assert new.execute_once(old_challenge).error_code == "REMOTE_NOT_AUTHORIZED"
        assert not new_calls
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            prepare(pictures, monkeypatch, upper_lid=True, brow=True)
    finally:
        new.close()


def test_brow_truncated_response_is_not_retried(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, brow=True,
        handler=lambda _: envelope(brow_candidate(), finish="length"))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "RESPONSE_TRUNCATED" and len(calls) == 1
        assert not session.project_guidance(result).items
    finally:
        session.close()


def test_brow_window_displays_bound_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), brow=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(brow_candidate()))
        assert "十一部位" in window.disclosure.get("1.0", "end") and not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "一处可见眉缘" in window.outputs[BROW].get("1.0", "end")
        assert set(window.evidence_buttons[BROW]) == {"P01"}
    finally:
        window.close()
