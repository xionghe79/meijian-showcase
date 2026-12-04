"""Six-region pair through the existing session and fake transport."""

from copy import deepcopy
import json
import tkinter as tk

import pytest

from meijian_v2.backend_retake_plan import PairedCandidate
from meijian_v2.structured_report import StructuredReportError
from meijian_v2.paired_report_ui import PairedReportWindow
from test_evidence_viewer import tk_runtime
from test_paired_report_session import offline, paired_wire_candidate, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


def oral_candidate():
    data = paired_wire_candidate()
    for code, visible in (("PHILTRUM", ["philtral_groove"]), ("VERMILION", ["upper_vermilion"])):
        front, profile = data["photos"]
        partial = code == "VERMILION"
        front["region_checks"][code] = dict(visibility="partial" if partial else "complete",
            visible_subregions=visible, supported_features=[dict(subregion=sub, features=["contour"]) for sub in visible],
            reason_codes=["occluded"] if partial else [])
        profile["region_checks"][code] = dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["missing_view"])
        data["regions"][code] = dict(assessment="partial" if partial else "assessable",
            conclusion="candidate_observed", evidence_photo_ids=[], observation_ids=[code])
        data["observations"].append(dict(observation_id=code, region_code=code, subregion=visible[0],
            side="midline", feature="contour", appearance="rounded" if partial else "concave",
            reference=None, evidence=[dict(photo_id="P01", view="front", subregion=visible[0])],
            uncertainty_codes=["candidate_only"]))
    return data


def test_oral_report_keeps_observation_evidence_and_partial_coverage(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, oral=True, handler=lambda _: envelope(oral_candidate()))
    try:
        assert not calls
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        instructions = json.loads(calls[0].content)["messages"][0]["content"]
        assert "六部位本次都已请求" in instructions
        assert "输出严格OralPairedCandidate" in instructions
        assert "新部位只允许实际正面图支撑 contour" in instructions
        assert "四部位本次都已请求" not in instructions
        assert "原四部位assessable要求引用证据" in instructions
        assert "每个新子区只要求 contour" in instructions
        assert result._response is not None, report.full_text
        assert result._response.schema_version == "meijian.vision.v2"
        philtrum, lip = report.regions[-2:]
        assert (philtrum.code, philtrum.assessment) == ("PHILTRUM", "assessable")
        assert (lip.code, lip.assessment, lip.limitations) == ("VERMILION", "partial", ("occluded",))
        assert "上唇红缘" in lip.observations[0].text
        assert session.project_guidance(result).items
        session.evidence_image(result, region_code=lip.code, observation_id="VERMILION", photo_id="P01").close()
        with pytest.raises(StructuredReportError):
            session.evidence_image(result, region_code=lip.code, observation_id="VERMILION", photo_id="P02")
    finally:
        session.close()


@pytest.mark.parametrize("change", [
    "side_photo", "cross_version", "illegal_shape", "missing_photo_region", "side_empty_evidence", "central_conflict",
])
def test_oral_rejects_invalid_candidate(pictures, monkeypatch, change):
    data = oral_candidate()
    if change == "side_photo":
        part = deepcopy(data["photos"][0]["region_checks"]["PHILTRUM"])
        data["photos"][1]["region_checks"]["PHILTRUM"] = part
        data["observations"][-2]["evidence"][0].update(photo_id="P02", view="left_profile")
    elif change == "cross_version":
        data = paired_wire_candidate()
    elif change == "illegal_shape":
        data["observations"][-2]["appearance"] = "rounded"
    elif change == "side_empty_evidence":
        data["photos"][1]["region_checks"]["PHILTRUM"] = deepcopy(data["photos"][0]["region_checks"]["PHILTRUM"])
        data["regions"]["PHILTRUM"].update(conclusion="no_candidate_returned",
            evidence_photo_ids=["P01", "P02"], observation_ids=[])
        del data["observations"][-2]
    elif change == "central_conflict":
        contradiction = deepcopy(data["observations"][-2])
        contradiction.update(observation_id="CONTRADICTION", side="unknown", appearance="flat")
        data["observations"].append(contradiction)
        data["regions"]["PHILTRUM"]["observation_ids"].append("CONTRADICTION")
    else:
        del data["photos"][1]["region_checks"]["PHILTRUM"]
    session, calls, _ = prepare(pictures, monkeypatch, oral=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert len(calls) == 1
        assert result.error_code == "MODEL_OUTPUT_INVALID"
        report = session.project(result)
        assert len(report.regions) == 6
        assert "字典版本：meijian.region.oral.v1" in report.full_text
    finally:
        session.close()


def test_oral_complete_lip_allows_explicit_empty_candidate(pictures, monkeypatch):
    data = oral_candidate()
    part = data["photos"][0]["region_checks"]["VERMILION"]
    part.update(visibility="complete", reason_codes=[])
    part["visible_subregions"].append("lower_vermilion")
    part["supported_features"].append(dict(subregion="lower_vermilion", features=["contour"]))
    data["regions"]["VERMILION"].update(assessment="assessable", conclusion="no_candidate_returned",
        evidence_photo_ids=["P01"], observation_ids=[])
    del data["observations"][-1]
    session, _, _ = prepare(pictures, monkeypatch, oral=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        lip = session.project(result).regions[-1]
        assert lip.conclusion == "no_candidate_returned" and not lip.observations
        session.evidence_image(result, region_code=lip.code, observation_id=None, photo_id="P01").close()
    finally:
        session.close()


def test_v1_candidate_rejects_oral_fields():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        PairedCandidate.model_validate(oral_candidate())


def test_oral_window_discloses_scope_and_shows_bound_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), oral=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(oral_candidate()))
        assert "人中、唇红" in window.disclosure.get("1.0", "end")
        assert calls == []
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "上唇红缘" in window.outputs["VERMILION"].get("1.0", "end")
        assert set(window.evidence_buttons["VERMILION"]) == {"P01"}
    finally:
        window.close()
