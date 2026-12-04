"""Lower-face report through the existing session with synthetic files and Mock."""

import json
import tkinter as tk
import pytest

from meijian_v2.structured_report import StructuredReportError
from meijian_v2.paired_report_ui import PairedReportWindow
from test_evidence_viewer import tk_runtime
from test_oral_paired_report import oral_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


def jawline_candidate(*, partial=False):
    data = oral_candidate()
    front, profile = data["photos"]
    front["region_checks"]["JAWLINE"] = dict(visibility="none", visible_subregions=[],
        supported_features=[], reason_codes=["missing_view"])
    targets = [("jawline_segment", "contour", "rounded"),
               ("jawline_chin_transition", "transition", "continuous")]
    if partial:
        targets.pop()
    profile["region_checks"]["JAWLINE"] = dict(visibility="partial" if partial else "complete",
        visible_subregions=[sub for sub, _, _ in targets],
        supported_features=[dict(subregion=sub, features=[feature]) for sub, feature, _ in targets],
        reason_codes=["occluded"] if partial else [])
    data["regions"]["JAWLINE"] = dict(assessment="partial" if partial else "assessable",
        conclusion="candidate_observed", evidence_photo_ids=[], observation_ids=[sub for sub, _, _ in targets])
    for sub, feature, appearance in targets:
        data["observations"].append(dict(observation_id=sub, region_code="JAWLINE", subregion=sub,
            side="unknown", feature=feature, appearance=appearance, reference=None,
            evidence=[dict(photo_id="P02", view="left_profile", subregion=sub)],
            uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("partial", [False, True])
def test_jawline_projects_only_bound_profile(pictures, monkeypatch, partial):
    session, calls, _ = prepare(pictures, monkeypatch, jawline=True,
        handler=lambda _: envelope(jawline_candidate(partial=partial)))
    try:
        assert not calls
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result._response is not None, report.full_text
        assert result._response.schema_version == "meijian.vision.v3"
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        assert "七部位" in prompt
        assert "除 JAWLINE 外，完整覆盖必须由本次可用证据并集支持" in prompt
        jaw = report.regions[-1]
        assert jaw.code == "JAWLINE"
        assert jaw.assessment == ("partial" if partial else "assessable")
        assert jaw.evidence_photo_ids == ("P02",)
        assert "下颌缘" in jaw.observations[0].text
        assert session.project_guidance(result).rules_version
        session.evidence_image(result, region_code=jaw.code, observation_id="jawline_segment", photo_id="P02").close()
        with pytest.raises(StructuredReportError):
            session.evidence_image(result, region_code=jaw.code, observation_id="jawline_segment", photo_id="P01")
    finally:
        session.close()


@pytest.mark.parametrize("change", ["front", "side", "shape", "v2"])
def test_jawline_rejects_invalid_candidate(pictures, monkeypatch, change):
    data = jawline_candidate()
    if change == "front":
        data["observations"][-1]["evidence"][0].update(photo_id="P01", view="front")
    elif change == "side":
        data["observations"][-1]["side"] = "midline"
    elif change == "shape":
        data["observations"][-1]["appearance"] = "interrupted"
    else:
        data = oral_candidate()
    session, calls, _ = prepare(pictures, monkeypatch, jawline=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert len(calls) == 1 and result.error_code == "MODEL_OUTPUT_INVALID"
        assert len(session.project(result).regions) == 7
    finally:
        session.close()


@pytest.mark.parametrize("assessment", ["partial", "assessable"])
def test_jawline_split_targets_never_count_as_same_photo(pictures, monkeypatch, assessment):
    data = jawline_candidate()
    first, second = data["photos"]
    first["observed_view"] = "right_profile"
    for code in data["regions"]:
        if code == "JAWLINE":
            continue
        for photo in data["photos"]:
            photo["region_checks"][code] = dict(visibility="none", visible_subregions=[],
                supported_features=[], reason_codes=["missing_view"])
        data["regions"][code] = dict(assessment="unassessable", conclusion="undetermined",
            evidence_photo_ids=[], observation_ids=[])
    data["observations"] = data["observations"][-2:]
    segment, transition = data["observations"]
    first["region_checks"]["JAWLINE"] = dict(visibility="partial", visible_subregions=[transition["subregion"]],
        supported_features=[dict(subregion=transition["subregion"], features=["transition"])], reason_codes=["low_detail"])
    second["region_checks"]["JAWLINE"] = dict(visibility="partial", visible_subregions=[segment["subregion"]],
        supported_features=[dict(subregion=segment["subregion"], features=["contour"])], reason_codes=["low_detail"])
    transition["evidence"][0].update(photo_id="P01", view="right_profile")
    data["regions"]["JAWLINE"]["assessment"] = assessment
    if assessment == "partial":
        data["observations"].pop()
        data["regions"]["JAWLINE"]["observation_ids"].pop()
    session, _, _ = prepare(pictures, monkeypatch, jawline=True, views=("right_profile", "left_profile"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if assessment == "assessable":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
        else:
            report = session.project(result)
            assert report.regions[-1].assessment == "partial" and report.regions[-1].evidence_photo_ids == ("P02",)
            assert "缺少可用的同一张侧面照片支持记录" in report.overview
            assert any("同一张侧面照片" in item.why_text for item in session.project_guidance(result).items)
    finally:
        session.close()


@pytest.mark.parametrize("photo_ids", [("P02",), ("P01", "P02")])
def test_jawline_explicit_empty_uses_only_the_complete_side_photo(pictures, monkeypatch, photo_ids):
    data = jawline_candidate()
    data["observations"] = data["observations"][:-2]
    data["regions"]["JAWLINE"].update(conclusion="no_candidate_returned", observation_ids=[],
        evidence_photo_ids=list(photo_ids))
    session, _, _ = prepare(pictures, monkeypatch, jawline=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if len(photo_ids) == 2:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
        else:
            jaw = session.project(result).regions[-1]
            assert jaw.conclusion == "no_candidate_returned" and not jaw.observations
            session.evidence_image(result, region_code=jaw.code, observation_id=None, photo_id="P02").close()
    finally:
        session.close()


def test_jawline_evidence_follows_actual_photo_view(pictures, monkeypatch):
    data = jawline_candidate()
    photo_ids = {"P01": "P02", "P02": "P01"}
    for photo in data["photos"]:
        photo["photo_id"] = photo_ids[photo["photo_id"]]
    data["photos"].reverse()
    for observation in data["observations"]:
        for evidence in observation["evidence"]:
            evidence["photo_id"] = photo_ids[evidence["photo_id"]]
    session, _, _ = prepare(pictures, monkeypatch, jawline=True, views=("left_profile", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert session.project(result).regions[-1].evidence_photo_ids == ("P01",)
    finally:
        session.close()


@pytest.mark.parametrize("assessment", ["partial", "unassessable"])
def test_jawline_undetermined_retains_actual_partial_support(pictures, monkeypatch, assessment):
    data = jawline_candidate(partial=True)
    data["observations"].pop()
    data["regions"]["JAWLINE"].update(assessment=assessment, conclusion="undetermined", observation_ids=[])
    session, _, _ = prepare(pictures, monkeypatch, jawline=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if assessment == "unassessable":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
        else:
            jaw = session.project(result).regions[-1]
            assert (jaw.assessment, jaw.conclusion) == ("partial", "undetermined")
    finally:
        session.close()


def test_jawline_mode_cannot_consume_oral_confirmation(pictures, monkeypatch):
    old, _, _ = prepare(pictures, monkeypatch, oral=True)
    new, calls, _ = prepare(pictures, monkeypatch, jawline=True)
    try:
        result = new.execute_once(old.challenge)
        assert result.error_code == "REMOTE_NOT_AUTHORIZED" and not calls
    finally:
        old.close()
        new.close()


def test_jawline_window_shows_profile_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), jawline=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(jawline_candidate()))
        assert "七部位（含人中、唇红、下颌缘）" in window.disclosure.get("1.0", "end")
        assert not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "可见段轮廓较圆缓" in window.outputs["JAWLINE"].get("1.0", "end")
        assert set(window.evidence_buttons["JAWLINE"]) == {"P02"}
    finally:
        window.close()
