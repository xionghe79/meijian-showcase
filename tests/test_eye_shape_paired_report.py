"""Eighteen-region report using synthetic images and MockTransport."""

import json
import tkinter as tk

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2.media import PreprocessConfig
from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_provider import MAX_RESPONSE_BYTES, ProviderError
from test_brow_tail_paired_report import brow_tail_candidate
from test_evidence_viewer import tk_runtime
from test_lateral_canthus_paired_report import candidate_with_observation_count
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_under_eye_paired_report import under_eye_candidate
from test_vision_provider import envelope


UPPER = "EYE_APERTURE"
LOWER = "LOWER_EYELID"
TARGETS = {UPPER: "upper_eye_aperture_rim", LOWER: "lower_lash_adjacent_skin_contour"}


def eye_shape_candidate(data=None):
    data = brow_tail_candidate() if data is None else data
    front, profile = data["photos"]
    for code, sub in TARGETS.items():
        front["region_checks"][code] = dict(visibility="complete", visible_subregions=[sub],
            supported_features=[dict(subregion=sub, features=["contour"])], reason_codes=[])
        profile["region_checks"][code] = dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["missing_view"])
        data["regions"][code] = dict(assessment="assessable", conclusion="candidate_observed",
            evidence_photo_ids=[], observation_ids=[sub])
        data["observations"].append(dict(observation_id=sub, region_code=code, subregion=sub,
            side="unknown", reference=None, feature="contour", appearance="rounded",
            evidence=[dict(photo_id="P01", view="front", subregion=sub)], uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("swapped,mode", [(False, "preserve"), (True, "max_edge_2048")])
def test_eye_shapes_bind_actual_front(pictures, monkeypatch, swapped, mode):
    data = eye_shape_candidate()
    views = ("unknown", "left_profile")
    if swapped:
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for obs in data["observations"]:
            for evidence in obs["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
        views = views[::-1]
    session, calls, _ = prepare(pictures, monkeypatch, eye_shape=True, views=views,
        preprocess_config=PreprocessConfig(mode), handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v12" and len(report.regions) == 18
        photo_id = "P02" if swapped else "P01"
        for region, (code, sub) in zip(report.regions[-2:], TARGETS.items(), strict=True):
            assert region.code == code and region.evidence_photo_ids == (photo_id,)
            assert [(obs.subregion, obs.feature) for obs in region.observations] == [(sub, "contour")]
            session.evidence_image(result, region_code=code, observation_id=sub, photo_id=photo_id).close()
        fold = next(region for region in report.regions if region.code == "UPPER_EYELID")
        assert fold.observations[0].feature == "crease" and fold.evidence_photo_ids == (photo_id,)
        assert session.project_guidance(result).rules_version == "meijian.retake.rules.eye-shape.v1"
        payload = json.loads(calls[0].content)
        prompt = payload["messages"][0]["content"]
        assert payload["max_tokens"] == 8192
        assert "十八部位合计最多 24 条观察" in prompt
        assert "眼裂上缘" in prompt and "下睑邻缘" in prompt and "上睑折线" in prompt
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("code", TARGETS)
@pytest.mark.parametrize("state", ["limited", "empty"])
def test_eye_shapes_keep_independent_states(pictures, monkeypatch, code, state):
    data = eye_shape_candidate()
    other = LOWER if code == UPPER else UPPER
    data["observations"] = [obs for obs in data["observations"] if obs["region_code"] != code]
    region = data["regions"][code]
    if state == "empty":
        region.update(conclusion="no_candidate_returned", observation_ids=[], evidence_photo_ids=["P01"])
    else:
        region.update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
        part = data["photos"][0]["region_checks"][code]
        part.update(visibility="none", visible_subregions=[], supported_features=[], reason_codes=["occluded"])
    session, _, _ = prepare(pictures, monkeypatch, eye_shape=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        regions = {region.code: region for region in report.regions}
        assert regions[other].conclusion == "candidate_observed"
        assert regions[code].conclusion == region["conclusion"] and not regions[code].observations
        items = [item.basis for item in session.project_guidance(result).items
                 if item.basis.region_code in TARGETS]
        if state == "empty":
            assert regions[code].evidence_photo_ids == ("P01",) and not items
        else:
            item, = items
            assert (item.region_code, item.photo_id, item.action_code) == (code, "P01", "remove_occlusion")
    finally:
        session.close()


@pytest.mark.parametrize("code", TARGETS)
@pytest.mark.parametrize("case", ["borrowed", "side", "neighbor", "ability", "enum"])
def test_eye_shape_rejects_wrong_evidence(pictures, monkeypatch, code, case):
    data = eye_shape_candidate()
    front, profile = [photo["region_checks"] for photo in data["photos"]]
    obs = next(obs for obs in data["observations"] if obs["region_code"] == code)
    if case == "borrowed":
        other = LOWER if code == UPPER else UPPER
        front[code]["supported_features"] = front[other]["supported_features"]
    elif case == "side":
        profile[code] = front[code]
        obs["evidence"][0].update(photo_id="P02", view="left_profile")
    elif case == "neighbor":
        obs["evidence"][0]["subregion"] = "upper_eyelid_fold" if code == UPPER else "under_eye_surface"
    elif case == "ability":
        front[code]["supported_features"] = []
        data["regions"][code]["assessment"] = "partial"
    else:
        obs["uncertainty_codes"].append("SYNTHETIC-PRIVATE")
    session, calls, _ = prepare(pictures, monkeypatch, eye_shape=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(report.regions) == 18
        detail = result.contract_diagnostic
        if case == "ability":
            assert result.failure_phase == "candidate_graph" and detail.location == "evidence_support"
            assert detail.support_context.region_code == code
        else:
            assert result.failure_phase == "candidate_contract"
        if case == "enum":
            assert (detail.category, detail.location) == ("invalid_enum", "EyeShapeObservation.uncertainty_codes")
            assert "SYNTHETIC-PRIVATE" not in report.full_text
        assert len(calls) == 1 and not session.project_guidance(result).items
    finally:
        session.close()


@pytest.mark.parametrize("code", TARGETS)
def test_eye_shape_conflict_is_region_specific(pictures, monkeypatch, code):
    data = eye_shape_candidate()
    other = LOWER if code == UPPER else UPPER
    first, second = data["photos"]
    second["observed_view"] = "front"
    for region, result in data["regions"].items():
        if region in TARGETS:
            continue
        for photo in data["photos"]:
            photo["region_checks"][region] = dict(visibility="none", visible_subregions=[],
                supported_features=[], reason_codes=["low_detail"])
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    second["region_checks"][code] = dict(first["region_checks"][code], reason_codes=["conflicting_views"])
    data["regions"][code].update(assessment="partial", conclusion="undetermined", observation_ids=[])
    data["observations"] = [obs for obs in data["observations"] if obs["region_code"] == other]
    session, _, _ = prepare(pictures, monkeypatch, eye_shape=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        regions = {region.code: region for region in report.regions}
        assert regions[code].limitations == ("conflicting_views",) and not regions[code].evidence_photo_ids
        assert regions[other].conclusion == "candidate_observed"
    finally:
        session.close()


def test_v11_rejects_new_regions_and_v12_rejects_old_confirmation(pictures, monkeypatch):
    old, calls, _ = prepare(pictures, monkeypatch, brow_tail=True, handler=lambda _: envelope(eye_shape_candidate()))
    try:
        result = old.execute_once(old.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(old.project(result).regions) == 16
        assert len(calls) == 1
        challenge = old.challenge
    finally:
        old.close()
    new, calls, _ = prepare(pictures, monkeypatch, eye_shape=True)
    try:
        assert new.execute_once(challenge).error_code == "REMOTE_NOT_AUTHORIZED" and not calls
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            prepare(pictures, monkeypatch, brow_tail=True, eye_shape=True)
    finally:
        new.close()


@pytest.mark.parametrize("count", [24, 25])
def test_eye_shape_observation_budget(pictures, monkeypatch, count):
    data = eye_shape_candidate(brow_tail_candidate(under_eye_candidate(candidate_with_observation_count(count - 4))))
    session, calls, _ = prepare(pictures, monkeypatch, eye_shape=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert len(calls) == 1
        if count == 24:
            assert result.error_code is None
            assert sum(len(region.observations) for region in session.project(result).regions) == 24
        else:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
            assert result.contract_diagnostic.location == "EyeShapePairedCandidate.observations"
        schema_text = json.loads(calls[0].content)["messages"][0]["content"].split(" Schema: ", 1)[1].split("\n", 1)[0]
        assert json.loads(schema_text)["properties"]["observations"]["maxItems"] == 24
    finally:
        session.close()


@pytest.mark.parametrize("extra", [0, 1, "length"])
def test_eye_shape_response_budget(pictures, monkeypatch, extra):
    content = envelope(eye_shape_candidate()).content
    if extra == "length":
        handler = lambda _: envelope(eye_shape_candidate(), finish="length")
    else:
        handler = lambda _: httpx.Response(200, content=content.ljust(MAX_RESPONSE_BYTES + extra, b" "))
    session, calls, _ = prepare(pictures, monkeypatch, eye_shape=True, handler=handler)
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == {0: None, 1: "RESPONSE_TOO_LARGE", "length": "RESPONSE_TRUNCATED"}[extra]
        assert len(calls) == 1
    finally:
        session.close()


def test_eye_shape_retake_budget_and_report(pictures, monkeypatch):
    from meijian_v2.vision_contract import EyeShapePhotoRetakes, EyeShapeRetakes

    data = eye_shape_candidate()
    front, profile = data["photos"]
    for code, result in data["regions"].items():
        if code == "JAWLINE":
            continue
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
        front["region_checks"][code] = dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["occluded", "low_detail"])
        profile["region_checks"][code] = dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["missing_view"])
    data["observations"] = [obs for obs in data["observations"] if obs["region_code"] == "JAWLINE"]
    session, _, _ = prepare(pictures, monkeypatch, eye_shape=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert len(report.photos[0].retake_requirements) == 34
        assert len([item for item in session.project_guidance(result).items if item.basis.photo_id == "P01"]) == 34
    finally:
        session.close()
    item = dict(region_code=UPPER, subregion=TARGETS[UPPER], required_view="front", action_code="increase_detail")
    for model, limit in [(EyeShapePhotoRetakes, 55), (EyeShapeRetakes, 24)]:
        adapter = TypeAdapter(model)
        assert len(adapter.validate_python([item] * limit)) == limit
        with pytest.raises(ValidationError):
            adapter.validate_python([item] * (limit + 1))


@pytest.mark.parametrize("case", ["missing", "a04", "wrong_appearance", "laterality", "multiple"])
def test_eye_shape_rejects_out_of_scope_candidates(pictures, monkeypatch, case):
    data = eye_shape_candidate()
    obs = data["observations"][-1]
    if case == "missing":
        del data["regions"][LOWER]
    elif case == "a04":
        data["regions"]["UPPER_LID_COVERAGE"] = data["regions"][LOWER]
    elif case == "wrong_appearance":
        obs["appearance"] = "flat"
    elif case == "laterality":
        obs["side"] = "left"
    else:
        data["observations"].append(dict(obs, observation_id="other",
            evidence=[dict(obs["evidence"][0], photo_id="P02")]))
        data["regions"][LOWER]["observation_ids"].append("other")
    session, calls, _ = prepare(pictures, monkeypatch, eye_shape=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(calls) == 1
        assert len(session.project(result).regions) == 18
    finally:
        session.close()


@pytest.mark.parametrize("action,error", [("cancel", "EXECUTION_CANCELLED"),
                                          ("expire", "AUTHORIZATION_EXPIRED")])
def test_eye_shape_stale_confirmation_never_sends(pictures, monkeypatch, action, error):
    now = [0]
    session, calls, _ = prepare(pictures, monkeypatch, eye_shape=True, clock=lambda: now[0])
    try:
        if action == "cancel":
            session.cancel()
        else:
            now[0] = 3600
        assert session.execute_once(session.challenge).error_code == error
        assert not calls
    finally:
        session.close()


def test_eye_shape_window_exposes_new_pages_and_details(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), eye_shape=True)
    try:
        window.root.geometry("1000x740")
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(eye_shape_candidate()))
        assert "十八部位" in window.disclosure.get("1.0", "end") and not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        for title, code, phrase in [("眼裂上缘", UPPER, "眼睛开口的上缘"), ("下睑邻缘", LOWER, "下睫毛缘下方")]:
            window._report_section.set(title)
            window._report_section.event_generate("<<ComboboxSelected>>")
            window.root.update()
            assert window._notebook.tab("current", "text") == title
            assert phrase in window.outputs[code].get("1.0", "end")
            assert set(window.evidence_buttons[code]) == {"P01"}
        window._report_section.set("技术详情")
        window._report_section.event_generate("<<ComboboxSelected>>")
        window.root.update()
        assert window._notebook.tab("current", "text") == "技术详情"
    finally:
        window.close()
