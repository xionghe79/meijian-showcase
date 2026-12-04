"""D04 synthetic paired report contract and projection."""
from copy import deepcopy
import json
import tkinter as tk

import pytest

import test_preauricular_transition_paired_report as d01
from meijian_v2.paired_report_ui import PairedReportWindow
from test_evidence_viewer import tk_runtime
from test_mentolabial_paired_report import MISSING
from test_paired_report_session import pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_temple_contour_paired_report import temple_candidate
from test_vision_provider import envelope

REGION = "SKIN_TEXTURE"
SUBS = ("image_left_cheek_texture", "image_right_cheek_texture")


def texture_candidate(count=1, data=None):
    data = temple_candidate(data)
    front, profile = data["photos"]
    profile["region_checks"][REGION] = deepcopy(MISSING)
    front["region_checks"][REGION] = dict(visibility="complete", visible_subregions=list(SUBS),
        supported_features=[dict(subregion=sub, features=["texture"]) for sub in SUBS[:count]],
        reason_codes=["low_detail"] if count < 2 else [])
    data["regions"][REGION] = dict(assessment=["unassessable", "partial", "assessable"][count],
        conclusion="candidate_observed" if count else "undetermined",
        observation_ids=list(SUBS[:count]), evidence_photo_ids=[])
    data["observations"].extend(dict(observation_id=sub, region_code=REGION, subregion=sub,
        feature="texture", appearance="visible", side="unknown", reference=None,
        evidence=[dict(photo_id="P01", subregion=sub, view="front")], uncertainty_codes=["candidate_only"])
        for sub in SUBS[:count])
    return data


@pytest.mark.parametrize("case", ["partial", "both", "neither", "overclaim", "wrong_photo", "old",
                                  "side_claim", "other_feature", "blocked_both", "blocked_photo"])
def test_d04_verified_texture_only(pictures, monkeypatch, case):
    count = {"both": 2, "blocked_both": 2, "blocked_photo": 2, "neither": 0}.get(case, 1)
    data = texture_candidate(count)
    if case == "overclaim":
        data["regions"][REGION]["assessment"] = "assessable"
    if case == "wrong_photo":
        data["observations"][-1]["evidence"][0]["photo_id"] = "P02"
    if case == "side_claim":
        data["observations"][-1]["side"] = "left"
    if case == "other_feature":
        data["observations"][-1]["feature"] = "contour"
    if case == "blocked_both":
        data["photos"][0]["region_checks"][REGION]["reason_codes"] = ["missing_view"]
    if case == "blocked_photo":
        data["photos"][0]["reason_codes"] = ["low_detail"]
    mode = {"temple_contour": True} if case == "old" else {"skin_texture": True}
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda _: envelope(data), **mode)
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case not in {"partial", "both", "neither"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        assert result.error_code is None, report.full_text
        assert len(report.regions) == 33 and result._response.schema_version == "meijian.vision.v27"
        assert report.fullness_summary and report.contour_overview
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        schema, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 40
        assert "三十三部位合计最多 40 条观察" in rules
        assert "supported_features 也只填 image_left_cheek_texture" in rules
        assert result.provenance.prompt_version == "meijian.report.paired.skin-texture.prompt.v2"
        assert result.provenance.validator_version == "meijian.vision.validator.skin-texture.v4"
        region = report.regions[-1]
        assert region.code == REGION and len(region.observations) == count
        if count == 1:
            assert "画面右侧面颊：本次无法评估粗略纹理" in region.text
            assert region.assessment == "partial"
            detail, = [item.basis for item in session.project_guidance(result).items
                       if item.basis.region_code == REGION and item.basis.action_code == "increase_detail"]
            assert detail.subregion == SUBS[1] and detail.obligations == ((SUBS[1], "texture"),)
            session.evidence_image(result, region_code=REGION, observation_id=SUBS[0], photo_id="P01").close()
    finally:
        session.close()


def test_d04_window_partial_with_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), skin_texture=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(texture_candidate()))
        assert window._session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        send(window)
        finish(window)
        text = window.outputs[REGION].get("1.0", "end")
        assert "可辨认局部点状表面纹理" in text
        assert "画面右侧面颊：本次无法评估粗略纹理" in text
        window.evidence_buttons[REGION]["P01"].invoke()
        assert window._viewer is not None and len(calls) == 1
        window.clear()
        assert window._viewer is None and not window.evidence_buttons[REGION]
    finally:
        window.close()


@pytest.mark.parametrize(("case", "rule"), [
    ("non_front", "photo_skin_texture_view"),
    ("wrong_feature", "photo_skin_texture_feature"),
    ("photo_limit", "photo_skin_texture_photo_limit"),
    ("region_limit", "photo_skin_texture_both_sides_limited"),
    ("region_limit_code", "photo_skin_texture_unsupported_local_limit"),
])
def test_d04_disambiguates_photo_capability_failures(pictures, monkeypatch, case, rule):
    data = texture_candidate(1 if case == "region_limit_code" else 2)
    photo = data["photos"][0]
    region = photo["region_checks"][REGION]
    if case == "non_front":
        photo["observed_view"] = "left_oblique"
        photo["region_checks"] = {code: deepcopy(MISSING) for code in data["regions"]}
        photo["region_checks"][REGION] = region
    elif case == "wrong_feature":
        region["supported_features"][0]["features"] = ["texture", "contour"]
    elif case == "photo_limit":
        photo["reason_codes"] = ["low_detail"]
    elif case == "region_limit":
        region["reason_codes"] = ["missing_view"]
    else:
        region["reason_codes"] = ["quality_limited"]
    session, calls, _ = prepare(pictures, monkeypatch, skin_texture=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
        assert rule in report.full_text
        assert "照片：P01" in report.full_text and "部位：SKIN_TEXTURE" in report.full_text
        assert len(calls) == 1
    finally:
        session.close()


def test_d04_needs_input_cannot_claim_partial_without_texture_support(pictures, monkeypatch):
    data = texture_candidate(0)
    data["observations"] = []
    for result in data["regions"].values():
        result.update(assessment="partial", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    session, calls, _ = prepare(pictures, monkeypatch, skin_texture=True, handler=lambda _: envelope(data))
    try:
        assert session.execute_once(session.challenge).error_code == "MODEL_OUTPUT_INVALID"
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("reason", ["low_detail", "occluded", "quality_limited"])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_d04_ambiguous_bilateral_limit_drops_only_texture(pictures, monkeypatch, reason, count):
    data = texture_candidate(2)
    data["photos"][0]["region_checks"][REGION]["reason_codes"] = [reason]
    if count < 2:
        del data["observations"][-(2 - count):]
        data["regions"][REGION].update(assessment="partial", observation_ids=list(SUBS[:count]),
                                      conclusion="candidate_observed" if count else "undetermined")
    session, calls, _ = prepare(pictures, monkeypatch, skin_texture=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert report.status == "partial" and len(report.regions) == 33
        region = report.regions[-1]
        assert (region.assessment, region.conclusion) == ("unassessable", "undetermined")
        assert not region.observations and not region.evidence_photo_ids
        assert reason in region.limitations
        assert report.fullness_summary and report.contour_overview
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("invalid", ["photo", "ownership", "other_region"])
def test_d04_local_withdrawal_preserves_strict_rejection(pictures, monkeypatch, invalid):
    data = texture_candidate(2)
    data["photos"][0]["region_checks"][REGION]["reason_codes"] = ["low_detail"]
    if invalid == "photo":
        data["observations"][-1]["evidence"][0]["photo_id"] = "P99"
    elif invalid == "ownership":
        data["regions"]["CHEEK"]["observation_ids"].append(SUBS[0])
    else:
        data["observations"][0]["evidence"][0]["photo_id"] = "P99"
    session, calls, _ = prepare(pictures, monkeypatch, skin_texture=True, handler=lambda _: envelope(data))
    try:
        assert session.execute_once(session.challenge).error_code == "MODEL_OUTPUT_INVALID"
        assert len(calls) == 1
    finally:
        session.close()


def test_d04_local_withdrawal_composes_with_vermilion_recovery(pictures, monkeypatch):
    data = texture_candidate(2)
    checks = data["photos"][0]["region_checks"]
    checks[REGION]["reason_codes"] = ["low_detail"]
    for capability in checks["VERMILION"]["supported_features"]:
        capability["features"] = ["contour", "shadow"]
    session, calls, _ = prepare(pictures, monkeypatch, skin_texture=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert not report.regions[-1].observations
        assert not next(r for r in report.regions if r.code == "VERMILION").observations
        assert next(r for r in report.regions if r.code == "CHEEK").observations
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("count", [40, 41])
def test_d04_observation_budget(pictures, monkeypatch, count):
    draft = d01.candidate_with_observation_count(count - 19)
    draft = d01.eye_shape_candidate(d01.brow_tail_candidate(d01.under_eye_candidate(draft)))
    draft = d01.corner_candidate(d01.mentolabial_candidate(d01.tear_trough_candidate(draft)))
    data = texture_candidate(data=d01.marionette_candidate(d01.lines_candidate(draft, include_c07=True)))
    assert len(data["observations"]) == count
    session, calls, _ = prepare(pictures, monkeypatch, skin_texture=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if count == 40:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == 40
        else:
            assert result.failure_phase == "candidate_contract"
            assert "观察条数超限，实际 41 条，上限 40 条" in report.full_text
    finally:
        session.close()
