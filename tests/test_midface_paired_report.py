"""Nine-region integration with synthetic images and a mock transport."""

import json
import tkinter as tk

import pytest

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.structured_report import StructuredReportError
from test_evidence_viewer import tk_runtime
from test_jawline_paired_report import jawline_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


def midface_candidate():
    data = jawline_candidate()
    front, profile = data["photos"]
    for region, sub, feature, appearance in (
        ("CHEEK", "upper_cheek", "contour", "rounded"),
        ("NASOLABIAL_FOLD", "nasolabial_fold_segment", "crease", "visible"),
    ):
        front["region_checks"][region] = dict(visibility="complete", visible_subregions=[sub],
            supported_features=[dict(subregion=sub, features=[feature])], reason_codes=[])
        profile["region_checks"][region] = dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["missing_view"])
        data["regions"][region] = dict(assessment="assessable", conclusion="candidate_observed",
            evidence_photo_ids=[], observation_ids=[sub])
        data["observations"].append(dict(observation_id=sub, region_code=region, subregion=sub,
            side="unknown", reference=None, feature=feature, appearance=appearance,
            evidence=[dict(photo_id="P01", view="front", subregion=sub)],
            uncertainty_codes=["candidate_only"]))
    return data


def test_midface_projects_bound_front_observations(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, midface=True,
        handler=lambda _: envelope(midface_candidate()))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v4"
        assert len(calls) == 1
        body = json.loads(calls[0].content)
        assert len(calls[0].content) <= 16 * 1024 * 1024
        assert body["max_tokens"] == 8192
        assert "九部位" in body["messages"][0]["content"]
        assert "原四部位assessable" in body["messages"][0]["content"]
        assert [r.code for r in report.regions[-3:]] == ["JAWLINE", "CHEEK", "NASOLABIAL_FOLD"]
        for region, phrase in zip(report.regions[-2:], ("较圆缓", "皮肤表面折线")):
            obs, = region.observations
            assert phrase in obs.text and region.evidence_photo_ids == ("P01",)
            session.evidence_image(result, region_code=region.code,
                observation_id=obs.observation_id, photo_id="P01").close()
            with pytest.raises(StructuredReportError):
                session.evidence_image(result, region_code=region.code,
                    observation_id=obs.observation_id, photo_id="P02")
        assert session.project_guidance(result).rules_version == "meijian.retake.rules.midface.v1"
    finally:
        session.close()


@pytest.mark.parametrize("kind", [
    "empty", "incomplete", "front_limited", "occluded", "gap", "wrong_empty_photo", "swapped",
])
def test_midface_empty_limits_and_view_binding(pictures, monkeypatch, kind):
    data = midface_candidate()
    fold = data["regions"]["NASOLABIAL_FOLD"]
    check = data["photos"][0]["region_checks"]["NASOLABIAL_FOLD"]
    views = ("front", "left_profile")
    if kind in {"empty", "wrong_empty_photo"}:
        data["observations"].pop()
        fold.update(conclusion="no_candidate_returned", observation_ids=[],
            evidence_photo_ids=["P01" if kind == "empty" else "P02"])
    elif kind in {"incomplete", "front_limited"}:
        fold["assessment"] = "partial"
        index = 0 if kind == "front_limited" else 1
        data["photos"][index]["region_checks"]["NASOLABIAL_FOLD"]["reason_codes"] = ["low_detail"]
    elif kind in {"occluded", "gap"}:
        data["observations"].pop()
        fold.update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
        check["supported_features"] = []
        if kind == "occluded":
            check.update(visibility="none", visible_subregions=[], reason_codes=["occluded"])
    else:
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for obs in data["observations"]:
            for evidence in obs["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
        views = views[::-1]
    session, _, _ = prepare(pictures, monkeypatch, midface=True, views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if kind == "wrong_empty_photo":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        fold_view = report.regions[-1]
        guidance = session.project_guidance(result)
        if kind == "empty":
            assert fold_view.conclusion == "no_candidate_returned" and not fold_view.observations
        elif kind == "incomplete":
            assert fold_view.assessment == "partial" and fold_view.limitations == ("assessment_incomplete",)
            assert "NASOLABIAL_FOLD" in guidance.incomplete_regions
        elif kind == "front_limited":
            assert fold_view.assessment == "partial" and fold_view.limitations == ("low_detail",)
            item, = [i for i in guidance.items if i.basis.region_code == "NASOLABIAL_FOLD"]
            assert (item.basis.photo_id, item.basis.action_code) == ("P01", "increase_detail")
        elif kind in {"occluded", "gap"}:
            assert fold_view.assessment == "unassessable" and not fold_view.evidence_photo_ids
            item, = [i for i in guidance.items if i.basis.region_code == "NASOLABIAL_FOLD"]
            assert (item.basis.required_view, item.basis.action_code) == (
                ("front", "remove_occlusion") if kind == "occluded" else ("unknown", "add_view"))
        else:
            assert fold_view.evidence_photo_ids == ("P02",)
            assert report.regions[-2].evidence_photo_ids == ("P02",)
    finally:
        session.close()


def test_midface_does_not_consume_jawline_confirmation(pictures, monkeypatch):
    old, _, _ = prepare(pictures, monkeypatch, jawline=True)
    new, calls, _ = prepare(pictures, monkeypatch, midface=True)
    try:
        result = new.execute_once(old.challenge)
        assert result.error_code == "REMOTE_NOT_AUTHORIZED" and not calls
    finally:
        old.close()
        new.close()


@pytest.mark.parametrize("kind", ["valid", "single_capable", "unsafe_observation", "unsafe_empty"])
def test_midface_conflict_requires_two_capable_fronts_and_no_conclusion(pictures, monkeypatch, kind):
    data = midface_candidate()
    first, second = data["photos"]
    second["observed_view"] = "front"
    for code, region in data["regions"].items():
        if code in {"CHEEK", "NASOLABIAL_FOLD"}:
            continue
        for photo in data["photos"]:
            photo["region_checks"][code] = dict(visibility="none", visible_subregions=[],
                supported_features=[], reason_codes=["low_detail"])
        region.update(assessment="unassessable", conclusion="undetermined",
                      observation_ids=[], evidence_photo_ids=[])
    second["region_checks"]["NASOLABIAL_FOLD"] = dict(first["region_checks"]["NASOLABIAL_FOLD"],
        reason_codes=["conflicting_views"])
    if kind == "single_capable":
        second["region_checks"]["NASOLABIAL_FOLD"]["supported_features"] = []
    if kind != "unsafe_observation":
        data["observations"] = [obs for obs in data["observations"] if obs["region_code"] == "CHEEK"]
        if kind == "unsafe_empty":
            data["regions"]["NASOLABIAL_FOLD"].update(conclusion="no_candidate_returned",
                observation_ids=[], evidence_photo_ids=["P01"])
        else:
            data["regions"]["NASOLABIAL_FOLD"].update(
                assessment="partial", conclusion="undetermined", observation_ids=[])
    session, _, _ = prepare(pictures, monkeypatch, midface=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        if kind != "valid":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            if kind == "single_capable":
                assert "limited_state_without_basis" in report.full_text
            else:
                assert result.contract_diagnostic.location == "midface_conflict"
            return
        assert result.error_code is None, report.full_text
        assert report.regions[-2].conclusion == "candidate_observed"
        assert report.regions[-1].limitations == ("conflicting_views",)
        assert not report.regions[-1].retake_requirements
        session.project_guidance(result)
    finally:
        session.close()


def test_midface_truncation_does_not_retry(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, midface=True,
        handler=lambda _: envelope(midface_candidate(), finish="length"))
    try:
        result = session.execute_once(session.challenge)
        assert len(calls) == 1 and result.error_code == "RESPONSE_TRUNCATED"
        assert not session.project_guidance(result).items
    finally:
        session.close()


def test_midface_window_displays_bound_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), midface=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(midface_candidate()))
        assert "九部位" in window.disclosure.get("1.0", "end") and not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "皮肤表面折线" in window.outputs["NASOLABIAL_FOLD"].get("1.0", "end")
        assert set(window.evidence_buttons["NASOLABIAL_FOLD"]) == {"P01"}
    finally:
        window.close()


@pytest.mark.parametrize("change", ["photo", "side", "capability", "duplicate", "wrong_region", "missing_key"])
def test_midface_rejects_bad_candidates(pictures, monkeypatch, change):
    data = midface_candidate()
    obs = data["observations"][-1]
    part = data["photos"][0]["region_checks"]["NASOLABIAL_FOLD"]
    if change == "photo":
        obs["evidence"][0].update(photo_id="P02", view="left_profile")
    elif change == "side":
        obs["side"] = "left"
    elif change == "capability":
        part["supported_features"] = []
    elif change == "duplicate":
        data["observations"].append(dict(obs, observation_id="duplicate", uncertainty_codes=["low_detail"]))
        data["regions"]["NASOLABIAL_FOLD"]["observation_ids"].append("duplicate")
    elif change == "wrong_region":
        data["observations"][-2].update(feature="crease", appearance="visible")
    else:
        del data["photos"][1]["region_checks"]["CHEEK"]
    session, calls, _ = prepare(pictures, monkeypatch, midface=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert len(calls) == 1 and result.error_code == "MODEL_OUTPUT_INVALID"
        assert len(session.project(result).regions) == 9
    finally:
        session.close()
