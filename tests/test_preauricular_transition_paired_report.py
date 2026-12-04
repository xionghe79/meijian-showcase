"""D01 paired report regression tests with mock provider and synthetic images."""

from copy import deepcopy
import json
import tkinter as tk

import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_contract import PreauricularTransitionCandidatePhoto, PreauricularTransitionPhotoRetakes, PreauricularTransitionRetakes
from test_evidence_viewer import tk_runtime
from test_paired_report_ui import finish, prepare as prepare_window, send

from test_mentolabial_paired_report import MISSING
from test_paired_report_session import pictures, prepare
from test_brow_tail_paired_report import brow_tail_candidate
from test_eye_shape_paired_report import eye_shape_candidate
from test_lateral_canthus_paired_report import candidate_with_observation_count
from test_marionette_lines_paired_report import marionette_candidate
from test_mandibular_angle_paired_report import mandibular_angle_candidate
from test_mentolabial_paired_report import mentolabial_candidate
from test_mouth_corner_paired_report import corner_candidate
from test_perioral_lines_paired_report import lines_candidate
from test_tear_trough_paired_report import tear_trough_candidate
from test_under_eye_paired_report import under_eye_candidate
from test_vision_provider import envelope

REGION = "PREAURICULAR_TRANSITION"
TARGET = "preauricular_cheek_transition"


def preauricular_candidate(data=None):
    data = mandibular_angle_candidate() if data is None else mandibular_angle_candidate(data)
    front, profile = data["photos"]
    profile["region_checks"][REGION] = dict(
        visibility="complete", visible_subregions=[TARGET],
        supported_features=[dict(subregion=TARGET, features=["transition"])], reason_codes=[])
    front["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(
        assessment="assessable", conclusion="candidate_observed",
        observation_ids=[TARGET], evidence_photo_ids=[])
    data["observations"].append(dict(
        observation_id=TARGET, region_code=REGION, subregion=TARGET,
        side="unknown", reference=None, feature="transition", appearance="continuous",
        evidence=[dict(photo_id="P02", view="left_profile", subregion=TARGET)],
        uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("case", ["observed", "swapped", "right", "pending", "limited", "blocked",
                                  "front", "oblique", "conflict", "split_evidence", "wrong_attribute", "old_inward", "c09", "c10", "b06", "multiface", "side_label", "duplicate", "empty", "v24"])
def test_d01_paired_report(pictures, monkeypatch, case):
    data = preauricular_candidate()
    photo_check = data["photos"][1]["region_checks"][REGION]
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
            region.update(conclusion="no_candidate_returned", evidence_photo_ids=["P02"])
    elif case == "blocked":
        photo_check["reason_codes"] = ["occluded"]
    elif case == "right":
        views = ("front", "right_profile")
        data["photos"][1]["observed_view"] = "right_profile"
        for finding in data["observations"]:
            for evidence in finding["evidence"]:
                if evidence["photo_id"] == "P02":
                    evidence["view"] = "right_profile"
    elif case == "conflict":
        views = ("front", "right_profile")
    elif case in {"front", "oblique"}:
        observation["evidence"][0].update(
            photo_id="P01" if case == "front" else "P02", view="front" if case == "front" else "left_oblique")
    elif case == "split_evidence":
        observation["evidence"].append(dict(photo_id="P01", view="front", subregion=TARGET))
    elif case == "wrong_attribute":
        observation["appearance"] = "interrupted"
    elif case == "old_inward":
        next(o for o in data["observations"] if o["region_code"] == "CHEEK")["appearance"] = "inward"
    elif case in {"c09", "c10", "b06"}:
        observation["evidence"][0]["subregion"] = {
            "c09": "jawline_segment", "c10": "posterior_jaw_turn",
            "b06": "lateral_malar_contour",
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

    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=case != "v24",
        mandibular_angle=case == "v24", views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case in {"front", "oblique", "conflict", "split_evidence", "wrong_attribute", "old_inward", "c09", "c10", "b06", "multiface", "side_label", "duplicate", "empty", "v24"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID", report.full_text
            assert "观察条数超限" not in report.full_text
            return
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v25"
        assert len(report.regions) == 31
        request = json.loads(calls[0].content)
        prompt = request["messages"][0]["content"]
        schema, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 40
        assert "三十一部位合计最多 40 条观察" in rules
        assert "总条数不得超过 40" in rules
        assert "总条数不得超过 32" not in rules
        assert "先为每个有合规候选的部位保留一条主要观察" in rules
        assert "只用剩余额度补充" in rules
        assert "先核对全组总条数，再核对每个部位的 observation_ids" in rules
        assert request["max_tokens"] == 8192
        assert result.provenance.prompt_version == "meijian.report.paired.preauricular-transition.prompt.v2"
        assert "逐部位核对完整覆盖" in rules
        assert "只核对该部位保留观察实际引用的照片" in rules
        assert "覆盖不齐且有合规局部观察时使用 partial/candidate_observed" in rules
        assert "不能跨图拼接" in rules
        assert "外耳前缘" in rules
        item = report.regions[-1]
        assert item.code == REGION
        if case in {"observed", "swapped", "right"}:
            assert next(r for r in report.regions if r.code == "MANDIBULAR_ANGLE").observations
            photo_id = "P01" if case == "swapped" else "P02"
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


def test_d01_window_uses_fixed_size_and_displays_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), preauricular_transition=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(preauricular_candidate()))
        assert window._session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        assert window.reduce_images is None
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "耳前至相邻侧颊的一段可见轮廓衔接连续" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P02"}
    finally:
        window.close()


def test_d01_rejects_v24_confirmation_without_sending(pictures, monkeypatch):
    earlier, earlier_calls, _ = prepare(pictures, monkeypatch, mandibular_angle=True)
    try:
        session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True)
        try:
            assert session.execute_once(earlier.challenge).error_code == "REMOTE_NOT_AUTHORIZED"
            assert not earlier_calls and not calls
        finally:
            session.close()
    finally:
        earlier.close()


def test_d01_retake_limits():
    item = dict(region_code=REGION, subregion=TARGET, required_view="left_profile", action_code="add_view")
    for annotation, cap in ((PreauricularTransitionPhotoRetakes, 94), (PreauricularTransitionRetakes, 24)):
        adapter = TypeAdapter(annotation)
        assert len(adapter.validate_python([item] * cap)) == cap
        with pytest.raises(ValidationError):
            adapter.validate_python([item] * (cap + 1))


def test_d01_preserves_photo_scoped_retake_plan(pictures, monkeypatch):
    data = preauricular_candidate()
    front, profile = data["photos"]
    for code, result in data["regions"].items():
        if code == "JAWLINE":
            continue
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
        front["region_checks"][code] = dict(MISSING, reason_codes=["occluded", "low_detail"])
        profile["region_checks"][code] = deepcopy(MISSING)
    front["region_checks"][REGION] = deepcopy(MISSING)
    profile["region_checks"][REGION] = dict(MISSING, reason_codes=["occluded", "low_detail"])
    data["observations"] = [o for o in data["observations"] if o["region_code"] == "JAWLINE"]
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        front, profile = report.photos
        assert 0 < len(front.retake_requirements) <= 94
        assert {item.action_code for item in profile.retake_requirements if item.region_code == REGION} == {
            "remove_occlusion", "increase_detail"}
        assert not any(item.region_code == REGION for item in front.retake_requirements)
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("count, wrong_photo", [(37, False), (40, False), (41, False), (37, True)])
def test_d01_observation_budget_diagnostic(pictures, monkeypatch, count, wrong_photo):
    draft = candidate_with_observation_count(count - 17)
    draft = eye_shape_candidate(brow_tail_candidate(under_eye_candidate(draft)))
    draft = corner_candidate(mentolabial_candidate(tear_trough_candidate(draft)))
    draft = preauricular_candidate(marionette_candidate(lines_candidate(draft, include_c07=True)))
    assert len(draft["observations"]) == count
    if wrong_photo:
        draft["observations"][-1]["evidence"][0]["photo_id"] = "P99"
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
        handler=lambda _: envelope(draft))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if wrong_photo:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_graph")
            assert result.contract_diagnostic.location == "evidence_photo"
        elif count <= 40:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == count
            assert "观察条数超限" not in report.full_text
        else:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
            assert result.contract_diagnostic.category == "collection_constraint"
            assert result.contract_diagnostic.location == "PreauricularTransitionPairedCandidate.observations"
            assert f"观察条数超限，实际 {count} 条，上限 40 条。" in report.full_text
            assert not any(region.observations for region in report.regions)
    finally:
        session.close()


def test_d01_complete_coverage_diagnostic(pictures, monkeypatch):
    draft = preauricular_candidate()
    draft["photos"][1]["region_checks"][REGION]["supported_features"] = []
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
        handler=lambda _: envelope(draft))
    try:
        result = session.execute_once(session.challenge)
        view = session.project(result)
        assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_graph")
        assert result.contract_diagnostic.location == "complete_coverage"
        assert "完整覆盖检查：PREAURICULAR_TRANSITION" in view.full_text
        assert "引用照片：P02" in view.full_text
        assert "preauricular_cheek_transition / transition" in view.full_text
        assert "缺少目标子区或属性支持" in view.full_text
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("view", ["front", "left_oblique", "right_oblique", "unknown"])
def test_d01_rejects_per_photo_capability_outside_profile(view):
    profile = preauricular_candidate()["photos"][1]
    capability = profile["region_checks"][REGION]
    profile["region_checks"] = {code: deepcopy(MISSING) for code in profile["region_checks"]}
    profile["region_checks"][REGION] = capability
    canonical = dict(profile, retake_requirements=[])
    PreauricularTransitionCandidatePhoto.model_validate(canonical)
    with pytest.raises(ValidationError):
        PreauricularTransitionCandidatePhoto.model_validate(dict(canonical, observed_view=view))


def test_d01_guidance_requires_profile_when_capability_missing(pictures, monkeypatch):
    draft = preauricular_candidate()
    draft["photos"][1]["region_checks"][REGION] = deepcopy(MISSING)
    draft["regions"][REGION].update(
        assessment="unassessable", conclusion="undetermined", observation_ids=[])
    draft["observations"].pop()
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
        handler=lambda _: envelope(draft))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None, session.project(result).full_text
        item, = [item for item in session.project_guidance(result).items
                 if item.basis.region_code == REGION]
        assert item.basis.action_code == "add_view"
        assert set(item.basis.allowed_views) == {"left_profile", "right_profile"}
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["front_overview", "missing_overview", "wrong_view", "v24"])
def test_b07_profile_only_assessment_correction(pictures, monkeypatch, case):
    front_overview = case != "missing_overview"
    draft = mandibular_angle_candidate() if case == "v24" else preauricular_candidate()
    if not front_overview:
        draft["photos"][0]["region_checks"]["B07"] = deepcopy(MISSING)
    draft["observations"] = [o for o in draft["observations"]
                             if o["region_code"] != "B07" or o["observation_id"] == "SIDE_B07"]
    draft["regions"]["B07"].update(
        assessment="assessable", observation_ids=["SIDE_B07"], evidence_photo_ids=["P02"])
    if case == "wrong_view":
        side_observation = next(o for o in draft["observations"] if o["observation_id"] == "SIDE_B07")
        side_observation["evidence"][0]["view"] = "right_profile"
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=case != "v24",
        mandibular_angle=case == "v24",
        handler=lambda _: envelope(draft))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case in {"wrong_view", "v24"}:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_graph")
            assert result.contract_diagnostic.location == "complete_coverage"
            return
        assert result.error_code is None, report.full_text
        b07 = next(region for region in report.regions if region.code == "B07")
        assert (b07.assessment, b07.conclusion) == ("partial", "candidate_observed")
        assert b07.evidence_photo_ids == ("P02",)
        assert len(b07.observations) == 1
        if front_overview:
            assert b07.limitations == ("assessment_incomplete",)
            assert not b07.retake_requirements
        else:
            assert any(item.required_view in {"front", "unknown"} and item.action_code == "add_view"
                       for item in b07.retake_requirements)
        assert report.regions[-1].code == REGION and report.regions[-1].observations
    finally:
        session.close()
