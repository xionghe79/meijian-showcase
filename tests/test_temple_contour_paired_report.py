"""E04 paired report with synthetic photos and mock transport."""
from copy import deepcopy
import json
import tkinter as tk

import httpx
import pytest
from meijian_v2.paired_report_ui import PairedReportWindow, filedialog
import test_preauricular_transition_paired_report as d01
from test_evidence_viewer import tk_runtime

from test_mentolabial_paired_report import MISSING
from test_paired_report_session import pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_preauricular_transition_paired_report import preauricular_candidate
from test_vision_provider import envelope

REGION = "TEMPLE_CONTOUR"
TARGET = "temple_contour_segment"


def temple_candidate(data=None):
    data = preauricular_candidate(data)
    front, profile = data["photos"]
    front["region_checks"][REGION] = deepcopy(MISSING)
    profile["region_checks"][REGION] = dict(visibility="complete", visible_subregions=[TARGET],
        supported_features=[dict(subregion=TARGET, features=["contour"])], reason_codes=[])
    data["regions"][REGION] = dict(assessment="assessable", conclusion="candidate_observed",
        observation_ids=[TARGET], evidence_photo_ids=[])
    data["observations"].append(dict(observation_id=TARGET, region_code=REGION, subregion=TARGET,
        side="unknown", feature="contour", appearance="visible", reference=None,
        evidence=[dict(photo_id="P02", view="left_profile", subregion=TARGET)],
        uncertainty_codes=["candidate_only"]))
    return data


PENDING_CASES = {"pending", "orientation_unknown", "unrelated_front"}


@pytest.mark.parametrize("case", ["valid", "swapped", "old", "pending", "orientation_unknown", "unrelated_front", "occluded", "low_detail", "blocked", "front", "oblique",
                                  "conflict", "wrong_target", "missing_capability", "duplicate", "empty"])
def test_e04_paired_report(pictures, monkeypatch, case):
    data = temple_candidate()
    region = data["regions"][REGION]
    profile = data["photos"][1]["region_checks"][REGION]
    observation = data["observations"][-1]
    if case in PENDING_CASES | {"occluded", "low_detail", "empty"}:
        data["observations"].pop()
        region.update(observation_ids=[], conclusion="undetermined", assessment="partial")
        if case == "orientation_unknown":
            profile["reason_codes"] = ["orientation_unknown"]
        if case == "unrelated_front":
            data["photos"][0]["region_checks"][REGION]["reason_codes"] = ["view_conflict"]
        if case in {"occluded", "low_detail"}:
            profile.update(visibility="partial", supported_features=[], reason_codes=[case])
            region["assessment"] = "unassessable"
        if case == "empty":
            region.update(conclusion="no_candidate_returned", assessment="assessable", evidence_photo_ids=["P02"])
    elif case == "blocked":
        profile["reason_codes"] = ["occluded"]
    elif case == "missing_capability":
        profile["supported_features"] = []
    elif case in {"front", "oblique"}:
        observation["evidence"][0]["view"] = "front" if case == "front" else "left_oblique"
    elif case == "wrong_target":
        observation["subregion"] = observation["evidence"][0]["subregion"] = "lateral_malar_contour"
    elif case == "duplicate":
        data["observations"].append(dict(observation, observation_id="duplicate"))
        region["observation_ids"].append("duplicate")
    views = ("front", "right_profile" if case == "conflict" else "left_profile")
    photo_id = "P02"
    if case == "swapped":
        ids = {"P01": "P02", "P02": "P01"}
        data["photos"].reverse()
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        for item in data["regions"].values():
            item["evidence_photo_ids"] = [ids[pid] for pid in item["evidence_photo_ids"]]
        for item in data["observations"]:
            for evidence in item["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
        views, photo_id, pictures = views[::-1], "P01", pictures[::-1]
    mode = {"preauricular_transition": True} if case == "old" else {"temple_contour": True}
    session, calls, _ = prepare(pictures, monkeypatch, views=views, handler=lambda _: envelope(data), **mode)
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case not in PENDING_CASES | {"valid", "swapped", "occluded", "low_detail"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID", report.full_text
            return
        assert result.error_code is None, report.full_text
        assert session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        assert result._response.schema_version == "meijian.vision.v26"
        assert len(report.regions) == 32 and report.regions[-1].code == REGION
        assert report.fullness_summary and report.contour_overview
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        schema, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 40
        assert "三十二部位合计最多 40 条观察" in rules
        if case in {"valid", "swapped"}:
            with session.evidence_image(result, region_code=REGION, observation_id=TARGET, photo_id=photo_id) as image:
                assert image.size == (400, 300)
        elif case in PENDING_CASES:
            assert report.regions[-1].limitations == ("assessment_incomplete",)
        else:
            action = "remove_occlusion" if case == "occluded" else "increase_detail"
            assert any(i.basis.region_code == REGION and i.basis.action_code == action
                       for i in session.project_guidance(result).items)
    finally:
        session.close()


@pytest.mark.parametrize("count", [40, 41])
def test_e04_observation_limit(pictures, monkeypatch, count):
    draft = d01.candidate_with_observation_count(count - 18)
    draft = d01.eye_shape_candidate(d01.brow_tail_candidate(d01.under_eye_candidate(draft)))
    draft = d01.corner_candidate(d01.mentolabial_candidate(d01.tear_trough_candidate(draft)))
    draft = temple_candidate(d01.marionette_candidate(d01.lines_candidate(draft, include_c07=True)))
    assert len(draft["observations"]) == count
    session, calls, _ = prepare(pictures, monkeypatch, temple_contour=True, handler=lambda _: envelope(draft))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if count == 40:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == 40
        else:
            assert result.failure_phase == "candidate_contract"
            assert result.contract_diagnostic.location == "TempleContourPairedCandidate.observations"
            assert "观察条数超限，实际 41 条，上限 40 条。" in report.full_text
    finally:
        session.close()


def test_e04_old_confirmation_cannot_send(pictures, monkeypatch):
    earlier, earlier_calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True)
    try:
        current, calls, _ = prepare(pictures, monkeypatch, temple_contour=True)
        try:
            assert current.execute_once(earlier.challenge).error_code == "REMOTE_NOT_AUTHORIZED"
            assert not calls and not earlier_calls
        finally:
            current.close()
    finally:
        earlier.close()


@pytest.mark.parametrize("elapsed", [45, 61])
def test_e04_binds_sixty_second_budget_before_confirmation(pictures, monkeypatch, elapsed):
    now = [0.0]

    def wire(request):
        assert request.extensions["timeout"]["read"] == 60
        now[0] += elapsed
        return envelope(temple_candidate())

    session, calls, _ = prepare(pictures, monkeypatch, temple_contour=True, clock=lambda: now[0], handler=wire)
    try:
        assert session.timeout_seconds == 60
        assert session._adapter.config.version == session.confirmation.config_version
        result = session.execute_once(session.challenge)
        assert len(calls) == 1
        if elapsed < 60:
            assert result.error_code is None
        else:
            assert (result.error_code, result.failure_phase) == ("PROVIDER_TIMEOUT", "timeout_headers_deadline")
    finally:
        session.close()


def test_e04_read_timeout_remains_single_attempt(pictures, monkeypatch):
    def wire(request):
        assert request.extensions["timeout"]["read"] == 60
        raise httpx.ReadTimeout("PRIVATE-READ-DETAIL")

    session, calls, _ = prepare(pictures, monkeypatch, temple_contour=True, handler=wire)
    try:
        result = session.execute_once(session.challenge)
        assert (result.error_code, result.failure_phase) == ("PROVIDER_TIMEOUT", "timeout_read")
        assert len(calls) == 1 and result.remote_api_called
        assert "PRIVATE-READ-DETAIL" not in session.project(result).full_text
    finally:
        session.close()


def test_e04_window_keeps_summaries_and_clears_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), temple_contour=True)
    try:
        paths, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(temple_candidate()))
        assert window._session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        assert window.reduce_images is None
        send(window)
        finish(window)
        assert len(calls) == 1
        overview = window.summary.get("1.0", "end")
        assert "局部轮廓分布" in overview and "侧面轮廓概览" in overview
        assert "可辨认出一段太阳穴区域的皮肤轮廓" in window.outputs[REGION].get("1.0", "end")
        window.evidence_buttons[REGION]["P02"].invoke()
        assert window._viewer is not None
        monkeypatch.setattr(filedialog, "askopenfilename", lambda **_: str(paths[0]))
        window.select_photo(1)
        assert window._viewer is None and not window.evidence_buttons[REGION]
        assert window._session is None
    finally:
        window.close()


def test_e04_window_discloses_read_timeout_budget(tk_runtime, monkeypatch, tmp_path):
    def wire(_):
        raise httpx.ReadTimeout("PRIVATE-READ-DETAIL")

    window = PairedReportWindow(tk.Toplevel(tk_runtime), temple_contour=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=wire)
        assert "超时：60秒" in window.disclosure.get("1.0", "end")
        send(window)
        finish(window)
        details = window.details.get("1.0", "end")
        assert "timeout_read" in details
        assert "读取超时预算为 60 秒" in details
        assert "发送后超过 60 秒返回的结果不会发布" in details
        assert "PRIVATE-READ-DETAIL" not in details and len(calls) == 1
    finally:
        window.close()
