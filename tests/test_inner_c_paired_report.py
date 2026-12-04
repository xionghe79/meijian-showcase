"""A03 inner C paired report against synthetic photos and MockTransport."""

from copy import deepcopy
import json
import tkinter as tk

import pytest

import test_preauricular_transition_paired_report as d01
from meijian_v2 import inner_c_region
from meijian_v2.paired_report_ui import PairedReportWindow
from test_evidence_viewer import tk_runtime
from test_mentolabial_paired_report import MISSING
from test_paired_report_session import cartoon, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_skin_texture_paired_report import REGION as SKIN_TEXTURE, texture_candidate
from test_temple_contour_paired_report import REGION as TEMPLE, TARGET as TEMPLE_TARGET
from test_vision_provider import envelope

REGION = "INNER_C"
TARGET = "inner_brow_to_nasal_root"


def inner_c_candidate():
    data = texture_candidate(0)
    data["regions"][REGION] = dict(assessment="assessable", conclusion="candidate_observed",
                                  observation_ids=[TARGET], evidence_photo_ids=[])
    for code, region in data["regions"].items():
        if code != REGION:
            region.update(assessment="unassessable", conclusion="undetermined",
                          observation_ids=[], evidence_photo_ids=[])
    oblique, profile = data["photos"]
    oblique["observed_view"] = "left_oblique"
    for photo in (oblique, profile):
        photo["region_checks"] = {code: deepcopy(MISSING) for code in data["regions"]}
    oblique["region_checks"][REGION] = dict(
        visibility="complete", visible_subregions=[TARGET],
        supported_features=[dict(subregion=TARGET, features=["transition"])], reason_codes=[])
    data["observations"] = [dict(observation_id=TARGET, region_code=REGION, subregion=TARGET,
        side="unknown", reference=None, feature="transition", appearance="continuous",
        evidence=[dict(photo_id="P01", view="left_oblique", subregion=TARGET)],
        uncertainty_codes=["candidate_only"])]
    return data


@pytest.mark.parametrize("case", ["partial", "none", "unknown", "legacy", "hidden_support"])
def test_a03_missing_local_reason_keeps_only_genuine_evidence(pictures, monkeypatch, case):
    data = texture_candidate()
    if case != "legacy":
        for photo in data["photos"]:
            photo["region_checks"][REGION] = deepcopy(MISSING)
        data["regions"][REGION] = dict(assessment="unassessable", conclusion="undetermined",
                                      observation_ids=[], evidence_photo_ids=[])
    index = 0 if case in {"partial", "hidden_support"} else 1
    check = data["photos"][index]["region_checks"]["B04"]
    check["reason_codes"] = []
    if case == "unknown":
        check["visibility"] = "unknown"
    elif case == "hidden_support":
        check["visibility"] = "none"
    mode = {"skin_texture": True} if case == "legacy" else {"inner_c": True}
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda _: envelope(data), **mode)
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case in {"legacy", "hidden_support"}:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
            diagnostic = result.contract_diagnostic.region_check_context
            assert diagnostic.rule == ("limited_region_reason" if case == "legacy" else "hidden_region_empty")
            return
        assert result.error_code is None, report.full_text
        photo = next(p for p in report.photos if p.photo_id == f"P0{index + 1}")
        b04 = next(p for p in photo.region_checks if p.code == "B04")
        assert b04.visibility == case and not b04.reason_codes
        assert "模型未提供受限原因" in report.full_text
        assert [o.model_dump() for o in result._response.observations] == data["observations"]
        assert report.fullness_summary is not None and report.contour_overview is not None
    finally:
        session.close()


@pytest.mark.parametrize("visibility", ["none", "unknown"])
def test_a03_accepts_empty_reason_across_all_regions(pictures, monkeypatch, visibility):
    data = inner_c_candidate()
    for check in data["photos"][1]["region_checks"].values():
        check.update(visibility=visibility, reason_codes=[])
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, views=("left_oblique", "left_profile"),
                                handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert len(report.regions) == 34 and len(calls) == 1
        assert report.regions[-1].evidence_photo_ids == ("P01",)
        assert len(report.photos[1].region_checks) == 34
        assert all(not check.reason_codes for check in report.photos[1].region_checks)
    finally:
        session.close()


def test_a03_missing_reason_composes_with_vermilion_withdrawal(pictures, monkeypatch):
    data = texture_candidate()
    for photo in data["photos"]:
        photo["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(assessment="unassessable", conclusion="undetermined",
                                  observation_ids=[], evidence_photo_ids=[])
    part = data["photos"][0]["region_checks"]["VERMILION"]
    part.update(visibility="partial", reason_codes=[])
    for capability in part["supported_features"]:
        capability["features"] = ["contour", "shadow"]
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        vermilion = next(r for r in report.regions if r.code == "VERMILION")
        assert not vermilion.observations
        assert next(r for r in report.regions if r.code == "CHEEK").observations
        assert len(calls) == 1
    finally:
        session.close()


def test_a03_publishes_with_known_recoverable_candidate_conflicts_combined(pictures, monkeypatch):
    data = texture_candidate(2)
    front, profile = data["photos"]
    for photo in (front, profile):
        photo["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(assessment="unassessable", conclusion="undetermined",
                                  observation_ids=[], evidence_photo_ids=[])
    profile["region_checks"]["B04"]["reason_codes"] = []
    profile["region_checks"][TEMPLE]["reason_codes"] = ["occluded"]
    front["region_checks"][SKIN_TEXTURE]["reason_codes"] = ["low_detail"]
    for code in ("B07", "C08"):
        profile["region_checks"][code]["reason_codes"] = ["orientation_unknown"]
        data["regions"][code]["assessment"] = "partial"
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert report.status == "partial" and len(report.regions) == 34
        regions = {region.code: region for region in report.regions}
        for code in ("B07", "C08"):
            assert regions[code].observations and regions[code].limitations == ("assessment_incomplete",)
        for code in (TEMPLE, SKIN_TEXTURE):
            assert regions[code].assessment == "unassessable" and not regions[code].observations
        assert regions["B04"].observations and len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize(("conclusion", "expected_reasons"), [
    ("candidate_observed", ("conflicting_views", "orientation_unknown")),
    ("no_candidate_returned", ()),
])
def test_a03_b07_retake_failure_discloses_only_fixed_candidate_codes(
        pictures, monkeypatch, conclusion, expected_reasons):
    data = texture_candidate()
    for photo in data["photos"]:
        photo["region_checks"][REGION] = deepcopy(MISSING)
        photo["reason_codes"] = []
        photo["region_checks"]["B07"]["reason_codes"] = []
    data["regions"][REGION] = dict(assessment="unassessable", conclusion="undetermined",
                                  observation_ids=[], evidence_photo_ids=[])
    b07 = data["regions"]["B07"]
    b07.update(assessment="partial", conclusion=conclusion)
    if expected_reasons:
        data["photos"][0]["reason_codes"] = ["orientation_unknown"]
        data["photos"][1]["region_checks"]["B07"]["reason_codes"] = list(expected_reasons)
    else:
        b07.update(observation_ids=[], evidence_photo_ids=[])
        data["observations"] = [o for o in data["observations"] if o["region_code"] != "B07"]
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_graph")
        detail = result.contract_diagnostic.backend_plan_context
        assert (detail.rule, detail.region_code, detail.assessment) == ("limited_state_without_basis", "B07", "partial")
        assert (detail.conclusion, detail.reason_codes) == (conclusion, expected_reasons)
        text = session.project(result).full_text
        assert f"候选结论码：{conclusion}" in text
        assert f"候选限制码（照片级与该部位合并）：{', '.join(expected_reasons) or '无'}" in text
        assert "PRIVATE" not in text and len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("region", ["B07", "C08"])
@pytest.mark.parametrize("source", ["photo", "region"])
def test_a03_keeps_supported_partial_observation_with_unknown_orientation(pictures, monkeypatch, region, source):
    data = texture_candidate()
    front, profile = data["photos"]
    data["regions"][REGION] = {}
    for code, state in data["regions"].items():
        if code != region:
            state.update(assessment="unassessable", conclusion="undetermined",
                         observation_ids=[], evidence_photo_ids=[])
    for photo in (front, profile):
        photo["region_checks"] = {code: photo["region_checks"][region] if code == region else deepcopy(MISSING)
                                  for code in data["regions"]}
    original = [o for o in data["observations"] if o["region_code"] == region]
    data["observations"] = original
    front["region_checks"][region]["reason_codes"] = ["missing_view"]
    if source == "photo":
        profile["reason_codes"] = ["orientation_unknown"]
    else:
        profile["region_checks"][region]["reason_codes"] = ["orientation_unknown"]
    data["regions"][region]["assessment"] = "partial"
    assert original
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        item = next(r for r in report.regions if r.code == region)
        assert (item.assessment, item.conclusion) == ("partial", "candidate_observed")
        assert item.limitations == ("assessment_incomplete",) and not item.retake_requirements
        assert [o.model_dump() for o in result._response.observations if o.region_code == region] == original
        assert not any(i.basis.region_code == region for i in session.project_guidance(result).items)
        assert len(calls) == 1
    finally:
        session.close()


def test_a03_c08_unknown_orientation_keeps_real_projection_gap(pictures, monkeypatch):
    data = texture_candidate()
    for photo in data["photos"]:
        photo["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(assessment="unassessable", conclusion="undetermined",
                                  observation_ids=[], evidence_photo_ids=[])
    profile = data["photos"][1]["region_checks"]["C08"]
    profile["supported_features"][0]["features"].remove("relative_projection")
    profile["reason_codes"] = ["orientation_unknown"]
    data["regions"]["C08"].update(assessment="partial", observation_ids=["O_C08"], evidence_photo_ids=["P01"])
    data["observations"] = [o for o in data["observations"] if o["observation_id"] != "SIDE_C08"]
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        c08 = next(r for r in report.regions if r.code == "C08")
        assert c08.assessment == "partial" and c08.limitations == ("missing_view",)
        assert [obs.observation_id for obs in c08.observations] == ["O_C08"]
        assert any(i.basis.region_code == "C08" and i.basis.action_code == "add_view"
                   and ("chin", "relative_projection") in i.basis.obligations
                   for i in session.project_guidance(result).items)
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["visible", "right", "front", "profile", "split", "neighbor", "old",
                                  "limited", "pending", "spare_limited", "blocked", "photo_blocked", "conflict"])
def test_a03_inner_c_bound_view(pictures, monkeypatch, case):
    data = inner_c_candidate()
    views = ("left_oblique", "left_profile")
    observation = data["observations"][0]
    if case in {"front", "profile"}:
        view = "front" if case == "front" else "left_profile"
        data["photos"][0]["observed_view"] = observation["evidence"][0]["view"] = view
        views = (view, views[1])
    elif case == "split":
        observation["evidence"].append(dict(photo_id="P02", view="right_oblique", subregion=TARGET))
    elif case == "neighbor":
        observation["subregion"] = observation["evidence"][0]["subregion"] = "supraorbital_surface_contour"
    elif case == "right":
        data["photos"][0]["observed_view"] = observation["evidence"][0]["view"] = "right_oblique"
        views = ("right_oblique", views[1])
    elif case == "blocked":
        data["photos"][0]["region_checks"][REGION]["reason_codes"] = ["occluded"]
    elif case == "photo_blocked":
        data["photos"][0]["reason_codes"] = ["occluded"]
    elif case == "conflict":
        views = ("right_oblique", views[1])
    elif case in {"pending", "spare_limited"}:
        data["observations"].clear()
        data["regions"][REGION].update(assessment="partial", conclusion="undetermined", observation_ids=[])
        if case == "spare_limited":
            data["photos"][1]["observed_view"] = "right_oblique"
            data["photos"][1]["region_checks"][REGION]["reason_codes"] = ["low_detail"]
            views = (views[0], "right_oblique")
    elif case == "limited":
        data["observations"].clear()
        data["regions"][REGION].update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
        data["photos"][0]["region_checks"][REGION].update(
            visibility="partial", supported_features=[], reason_codes=["occluded"])
    mode = {"skin_texture": True} if case == "old" else {"inner_c": True}
    session, calls, _ = prepare(pictures, monkeypatch, views=views, handler=lambda _: envelope(data), **mode)
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case not in {"visible", "right", "limited", "pending", "spare_limited"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID", report.full_text
            return
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v28"
        assert len(report.regions) == 34 and report.regions[-1].code == REGION
        assert report.fullness_summary is not None and report.contour_overview is not None
        request = json.loads(calls[0].content)
        assert request["max_tokens"] == 12288
        assert result.provenance.prompt_version == "meijian.report.paired.inner-c.prompt.v4"
        assert result.provenance.validator_version == "meijian.vision.validator.inner-c.v6"
        prompt = request["messages"][0]["content"]
        schema, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        assert "原因不明时必须保留字段并填空数组[]" in rules
        assert "reason_codes必须非空" not in rules
        assert rules.count("reason_codes 按上述规则填写") == 2
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 40
        assert "三十四部位合计最多 40 条观察" in rules
        if case in {"visible", "right"}:
            session.evidence_image(result, region_code=REGION, observation_id=TARGET, photo_id="P01").close()
        elif case in {"pending", "spare_limited"}:
            assert report.regions[-1].limitations == ("assessment_incomplete",)
            assert not report.regions[-1].retake_requirements
        else:
            assert any(i.basis.region_code == REGION and i.basis.action_code == "remove_occlusion"
                       for i in session.project_guidance(result).items)
    finally:
        session.close()


def test_a03_oblique_window_keeps_d04_local_recovery(tk_runtime, monkeypatch, tmp_path):
    data = inner_c_candidate()
    texture = texture_candidate(2)
    front = data["photos"][1]
    front["observed_view"] = "front"
    front["region_checks"]["B04"]["reason_codes"] = []
    front["region_checks"][SKIN_TEXTURE] = texture["photos"][0]["region_checks"][SKIN_TEXTURE]
    front["region_checks"][SKIN_TEXTURE]["reason_codes"] = ["low_detail"]
    data["regions"][SKIN_TEXTURE] = texture["regions"][SKIN_TEXTURE]
    for observation in texture["observations"]:
        if observation["region_code"] == SKIN_TEXTURE:
            observation["evidence"][0]["photo_id"] = "P02"
            data["observations"].append(observation)
    window = PairedReportWindow(tk.Toplevel(tk_runtime), inner_c=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(data))
        window.views[0].set("left_oblique")
        window.views[1].set("front")
        window.prepare()
        assert window._session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        assert "本次请求输出上限：12288 token" in window.disclosure.get("1.0", "end")
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "可连续追踪" in window.outputs[REGION].get("1.0", "end")
        assert "模型未提供受限原因" in window.outputs["B04"].get("1.0", "end")
        assert "本次无法评估粗略纹理" in window.outputs[SKIN_TEXTURE].get("1.0", "end")
        window.evidence_buttons[REGION]["P01"].invoke()
        assert window._viewer is not None
        window.clear()
        assert window._viewer is None and not window.evidence_buttons[REGION]
    finally:
        window.close()


@pytest.mark.parametrize("limited_index", [0, 1])
def test_a03_clean_covering_photo_prevents_spurious_retake(pictures, monkeypatch, limited_index):
    data = inner_c_candidate()
    data["photos"][1]["observed_view"] = "right_oblique"
    data["photos"][1]["region_checks"][REGION] = deepcopy(data["photos"][0]["region_checks"][REGION])
    data["observations"].clear()
    data["regions"][REGION].update(assessment="partial", conclusion="undetermined", observation_ids=[])
    pictures[limited_index].write_bytes(cartoon(size=(240, 240)))
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, views=("left_oblique", "right_oblique"),
                                handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert report.regions[-1].limitations == ("assessment_incomplete",)
        assert not report.regions[-1].retake_requirements and len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("count", [40, 41, 42])
def test_a03_observation_limit(pictures, monkeypatch, count):
    draft = d01.candidate_with_observation_count(count - 19)
    draft = d01.eye_shape_candidate(d01.brow_tail_candidate(d01.under_eye_candidate(draft)))
    draft = d01.corner_candidate(d01.mentolabial_candidate(d01.tear_trough_candidate(draft)))
    data = texture_candidate(data=d01.marionette_candidate(d01.lines_candidate(draft, include_c07=True)))
    for photo in data["photos"]:
        photo["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(assessment="unassessable", conclusion="undetermined",
                                  observation_ids=[], evidence_photo_ids=[])
    assert len(data["observations"]) == count
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        request = json.loads(calls[0].content)
        schema, rules = request["messages"][0]["content"].split(" Schema: ", 1)[1].split("\n", 1)
        assert "以全组合计最多 36 条为生成预算" in rules
        assert "生成达到 36 条即停止添加" in rules
        assert "40 条观察，这是契约硬上限" in rules
        assert "若 34 个部位各有一条主要观察，最多再补 2 条" in rules
        assert "总条数不得超过 40" in rules
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 40
        assert request["max_tokens"] == 12288
        if count == 40:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == 40
        else:
            assert result.failure_phase == "candidate_contract"
            assert f"观察条数超限，实际 {count} 条，上限 40 条" in report.full_text
    finally:
        session.close()


def test_a03_truncated_response_stays_failed_without_retry(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, views=("left_oblique", "left_profile"),
        handler=lambda _: envelope(inner_c_candidate(), finish="length"))
    try:
        assert "max_tokens=12288" in session.confirmation.transfer_content
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert (result.error_code, result.failure_phase) == ("RESPONSE_TRUNCATED", "finish_reason")
        assert not any(region.observations for region in report.regions)
        assert json.loads(calls[0].content)["max_tokens"] == 12288 and len(calls) == 1
    finally:
        session.close()


def test_a03_changed_output_budget_invalidates_confirmation(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True)
    try:
        monkeypatch.setattr(inner_c_region, "MAX_OUTPUT_TOKENS", 8192)
        result = session.execute_once(session.challenge)
        assert result.error_code == "REMOTE_NOT_AUTHORIZED"
        assert not calls
    finally:
        session.close()


@pytest.mark.parametrize("case", ["occluded", "low_detail", "oblique_capability", "wrong_evidence",
                                  "unblocked_oblique", "oblique_observation"])
def test_a03_scoped_recovery_of_blocked_e04(pictures, monkeypatch, case):
    data = inner_c_candidate()
    views = ("left_oblique", "left_profile")
    oblique = case in {"oblique_capability", "unblocked_oblique", "oblique_observation"}
    if oblique:
        views = ("left_oblique", "right_oblique")
        data["photos"][1]["observed_view"] = views[1]
    reason = "missing_view" if oblique else ("low_detail" if case == "low_detail" else "occluded")
    data["photos"][1]["region_checks"][TEMPLE] = dict(
        visibility="complete", visible_subregions=[TEMPLE_TARGET],
        supported_features=[dict(subregion=TEMPLE_TARGET, features=["contour"])],
        reason_codes=[] if case == "unblocked_oblique" else [reason])
    if not oblique or case == "oblique_observation":
        data["regions"][TEMPLE].update(assessment="assessable", conclusion="candidate_observed",
                                      observation_ids=[TEMPLE_TARGET])
        data["observations"].append(dict(observation_id=TEMPLE_TARGET, region_code=TEMPLE,
            subregion=TEMPLE_TARGET, side="unknown", reference=None, feature="contour", appearance="visible",
            evidence=[dict(photo_id="P99" if case == "wrong_evidence" else "P02",
                           view="left_profile", subregion=TEMPLE_TARGET)],
            uncertainty_codes=["candidate_only"]))
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case in {"wrong_evidence", "unblocked_oblique", "oblique_observation"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        assert result.error_code is None, report.full_text
        assert result.provenance.validator_version == "meijian.vision.validator.inner-c.v6"
        inner = report.regions[-1]
        temple = next(region for region in report.regions if region.code == TEMPLE)
        assert inner.observations and inner.evidence_photo_ids == ("P01",)
        assert (temple.assessment, temple.conclusion) == ("unassessable", "undetermined")
        assert not temple.observations and not temple.evidence_photo_ids
        assert reason in temple.limitations
        session.evidence_image(result, region_code=REGION, observation_id=TARGET, photo_id="P01").close()
        action = {"occluded": "remove_occlusion", "low_detail": "increase_detail",
                  "missing_view": "add_view"}[reason]
        assert any(item.basis.region_code == TEMPLE and item.basis.action_code == action
                   for item in session.project_guidance(result).items)
    finally:
        session.close()


@pytest.mark.parametrize("reason", ["low_detail", "conflicting_views"])
def test_a03_e04_alternate_profile_preserves_valid_evidence(pictures, monkeypatch, reason):
    data = inner_c_candidate()
    first, second = data["photos"]
    first["observed_view"] = "right_profile"
    first["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION].update(assessment="unassessable", conclusion="undetermined",
                                   observation_ids=[])
    check = dict(visibility="complete", visible_subregions=[TEMPLE_TARGET],
                 supported_features=[dict(subregion=TEMPLE_TARGET, features=["contour"])])
    first["region_checks"][TEMPLE] = dict(check, reason_codes=[])
    second["region_checks"][TEMPLE] = dict(check, reason_codes=[reason])
    data["regions"][TEMPLE].update(assessment="assessable", conclusion="candidate_observed",
                                    observation_ids=[TEMPLE_TARGET], evidence_photo_ids=["P01"])
    data["observations"] = [dict(observation_id=TEMPLE_TARGET, region_code=TEMPLE, subregion=TEMPLE_TARGET,
        side="unknown", reference=None, feature="contour", appearance="visible",
        evidence=[dict(photo_id="P01", view="right_profile", subregion=TEMPLE_TARGET)],
        uncertainty_codes=["candidate_only"])]
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, views=("right_profile", "left_profile"),
                                handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if reason == "conflicting_views":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
        else:
            assert result.error_code is None, report.full_text
            session.evidence_image(result, region_code=TEMPLE, observation_id=TEMPLE_TARGET, photo_id="P01").close()
    finally:
        session.close()
