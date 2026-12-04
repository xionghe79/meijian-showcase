"""Ten-region integration with synthetic images and MockTransport."""

import json
import tkinter as tk

import pytest

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.structured_report import StructuredReportError
from test_evidence_viewer import tk_runtime
from test_midface_paired_report import midface_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


LID = "UPPER_EYELID"
FOLD = "upper_eyelid_fold"


def upper_lid_candidate():
    data = midface_candidate()
    front, profile = data["photos"]
    front["region_checks"][LID] = dict(visibility="complete", visible_subregions=[FOLD],
        supported_features=[dict(subregion=FOLD, features=["crease"])], reason_codes=[])
    profile["region_checks"][LID] = dict(visibility="none", visible_subregions=[],
        supported_features=[], reason_codes=["missing_view"])
    data["regions"][LID] = dict(assessment="assessable", conclusion="candidate_observed",
        evidence_photo_ids=[], observation_ids=[FOLD])
    data["observations"].append(dict(observation_id=FOLD, region_code=LID, subregion=FOLD,
        side="unknown", reference=None, feature="crease", appearance="visible",
        evidence=[dict(photo_id="P01", view="front", subregion=FOLD)],
        uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("swap", [False, True])
def test_upper_lid_uses_actual_front(pictures, monkeypatch, swap):
    data = upper_lid_candidate()
    views = ("unknown", "left_profile")
    if swap:
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for obs in data["observations"]:
            for evidence in obs["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
        views = views[::-1]
    session, calls, _ = prepare(pictures, monkeypatch, upper_lid=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v5"
        assert len(report.regions) == 10 and report.regions[-1].code == LID
        lid = report.regions[-1]
        correct, wrong = ("P02", "P01") if swap else ("P01", "P02")
        assert lid.evidence_photo_ids == (correct,)
        assert "一处上睑" in lid.observations[0].text
        session.evidence_image(result, region_code=LID, observation_id=FOLD, photo_id=correct).close()
        with pytest.raises(StructuredReportError):
            session.evidence_image(result, region_code=LID, observation_id=FOLD, photo_id=wrong)
        assert session.project_guidance(result).rules_version == "meijian.retake.rules.upper-lid.v1"
        body = json.loads(calls[0].content)
        assert len(calls) == 1 and body["max_tokens"] == 8192
        assert "十部位" in body["messages"][0]["content"]
        assert "原四部位assessable" in body["messages"][0]["content"]
    finally:
        session.close()


@pytest.mark.parametrize("case", ["side_photo", "wrong_subregion", "direction", "no_support",
                                 "missing_key", "disabled_key", "model_version", "wrong_view", "duplicate"])
def test_upper_lid_rejects_invalid_candidates(pictures, monkeypatch, case):
    data = upper_lid_candidate()
    obs = data["observations"][-1]
    views = ("front", "left_profile")
    if case == "side_photo":
        obs["evidence"][0].update(photo_id="P02", view="left_profile")
    elif case == "wrong_subregion":
        obs["evidence"][0]["subregion"] = "nasolabial_fold_segment"
    elif case == "direction":
        obs["side"] = "bilateral"
    elif case == "no_support":
        data["photos"][0]["region_checks"][LID]["supported_features"] = []
    elif case == "missing_key":
        del data["photos"][1]["region_checks"][LID]
    elif case == "disabled_key":
        data["regions"]["FOREHEAD"] = data["regions"][LID]
    elif case == "model_version":
        data["schema_version"] = "meijian.vision.v5"
    elif case == "wrong_view":
        views = ("right_oblique", "left_profile")
    else:
        data["observations"].append(dict(obs, observation_id="duplicate"))
        data["regions"][LID]["observation_ids"].append("duplicate")
    session, calls, _ = prepare(pictures, monkeypatch, upper_lid=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(calls) == 1
        assert len(session.project(result).regions) == 10
        assert not session.project_guidance(result).items
    finally:
        session.close()


def test_v4_rejects_upper_lid_candidate(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, midface=True, handler=lambda _: envelope(upper_lid_candidate()))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(calls) == 1
        assert len(session.project(result).regions) == 9
    finally:
        session.close()


@pytest.mark.parametrize("case", ["empty", "wrong_empty_photo", "occluded", "gap", "side_quality", "front_quality"])
def test_upper_lid_status_and_retake_follow_actual_capability(pictures, monkeypatch, case):
    data = upper_lid_candidate()
    region = data["regions"][LID]
    front, profile = [p["region_checks"][LID] for p in data["photos"]]
    if case in {"empty", "wrong_empty_photo"}:
        data["observations"].pop()
        region.update(conclusion="no_candidate_returned", observation_ids=[],
                      evidence_photo_ids=["P01" if case == "empty" else "P02"])
    elif case in {"occluded", "gap"}:
        data["observations"].pop()
        region.update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
        front["supported_features"] = []
        if case == "occluded":
            front.update(visibility="none", visible_subregions=[], reason_codes=["occluded"])
    else:
        region["assessment"] = "partial"
        (profile if case == "side_quality" else front)["reason_codes"] = ["low_detail"]
    session, _, _ = prepare(pictures, monkeypatch, upper_lid=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case == "wrong_empty_photo":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        lid = report.regions[-1]
        items = [i.basis for i in session.project_guidance(result).items if i.basis.region_code == LID]
        if case == "empty":
            assert lid.conclusion == "no_candidate_returned" and not lid.observations and not items
        elif case == "side_quality":
            assert lid.limitations == ("assessment_incomplete",) and not items
        else:
            item, = items
            expected = {"occluded": ("front", "remove_occlusion", "P01"),
                        "gap": ("unknown", "add_view", None),
                        "front_quality": ("front", "increase_detail", "P01")}
            assert (item.required_view, item.action_code, item.photo_id) == expected[case]
    finally:
        session.close()


@pytest.mark.parametrize(("code", "case"), [
    (LID, "valid"), (LID, "single"), (LID, "observed"), (LID, "empty"),
    ("NASOLABIAL_FOLD", "valid"),
])
def test_v5_conflict_gate_covers_new_and_inherited_targets(pictures, monkeypatch, code, case):
    data = upper_lid_candidate()
    first, second = data["photos"]
    second["observed_view"] = "front"
    keep = {"CHEEK", code}
    for region, result in data["regions"].items():
        if region in keep:
            continue
        for photo in data["photos"]:
            photo["region_checks"][region] = dict(visibility="none", visible_subregions=[],
                supported_features=[], reason_codes=["low_detail"])
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    second["region_checks"][code] = dict(first["region_checks"][code], reason_codes=["conflicting_views"])
    if case == "single":
        second["region_checks"][code]["supported_features"] = []
    data["observations"] = [o for o in data["observations"]
        if o["region_code"] == "CHEEK" or (case == "observed" and o["region_code"] == code)]
    if case in {"valid", "single"}:
        data["regions"][code].update(assessment="partial", conclusion="undetermined", observation_ids=[])
    elif case == "empty":
        data["regions"][code].update(conclusion="no_candidate_returned", observation_ids=[], evidence_photo_ids=["P01"])
    session, _, _ = prepare(pictures, monkeypatch, upper_lid=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        if case != "valid":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            if case != "single":
                assert result.contract_diagnostic.location == "upper_lid_conflict"
            return
        assert result.error_code is None, report.full_text
        regions = {r.code: r for r in report.regions}
        assert regions["CHEEK"].conclusion == "candidate_observed"
        assert regions[code].limitations == ("conflicting_views",)
        assert not regions[code].retake_requirements and not regions[code].evidence_photo_ids
        assert all(i.basis.region_code != code for i in session.project_guidance(result).items)
    finally:
        session.close()


def test_upper_lid_does_not_consume_v4_confirmation(pictures, monkeypatch):
    old, _, _ = prepare(pictures, monkeypatch, midface=True)
    session, calls, _ = prepare(pictures, monkeypatch, upper_lid=True)
    try:
        result = session.execute_once(old.challenge)
        assert result.error_code == "REMOTE_NOT_AUTHORIZED" and not calls
    finally:
        session.close()
        old.close()


def test_upper_lid_truncation_does_not_retry(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, upper_lid=True,
        handler=lambda _: envelope(upper_lid_candidate(), finish="length"))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "RESPONSE_TRUNCATED" and len(calls) == 1
        assert not session.project_guidance(result).items
    finally:
        session.close()


def test_upper_lid_tk_shows_bound_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), upper_lid=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(upper_lid_candidate()))
        assert "十部位" in window.disclosure.get("1.0", "end") and not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "一处上睑" in window.outputs[LID].get("1.0", "end")
        assert set(window.evidence_buttons[LID]) == {"P01"}
    finally:
        window.close()
