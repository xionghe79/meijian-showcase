"""C07 side-profile evidence through the paired report's normal entry points."""

from copy import deepcopy
import json
import tkinter as tk

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2 import mentolabial_region, vision_provider
from meijian_v2.vision_contract import MENTOLABIAL_SUBREGIONS
from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.structured_report import StructuredReportError
from meijian_v2.vision_provider import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ProviderError
from test_brow_tail_paired_report import brow_tail_candidate
from test_evidence_viewer import tk_runtime
from test_eye_shape_paired_report import eye_shape_candidate
from test_lateral_canthus_paired_report import candidate_with_observation_count
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_tear_trough_paired_report import tear_trough_candidate
from test_under_eye_paired_report import under_eye_candidate
from test_vision_provider import envelope


REGION = "MENTOLABIAL_TRANSITION"
FOLD = "central_mentolabial_fold"
MISSING = dict(visibility="none", visible_subregions=[], supported_features=[], reason_codes=["missing_view"])


def mentolabial_candidate(data=None):
    data = tear_trough_candidate() if data is None else data
    front, profile = data["photos"]
    front["region_checks"][REGION] = deepcopy(MISSING)
    profile["region_checks"][REGION] = dict(visibility="complete", visible_subregions=[FOLD],
        supported_features=[dict(subregion=FOLD, features=["crease"])], reason_codes=[])
    data["regions"][REGION] = dict(assessment="assessable", conclusion="candidate_observed",
        evidence_photo_ids=[], observation_ids=[FOLD])
    data["observations"].append(dict(observation_id=FOLD, region_code=REGION, subregion=FOLD,
        side="midline", reference=None, feature="crease", appearance="visible",
        evidence=[dict(photo_id="P02", view="left_profile", subregion=FOLD)], uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("swapped,view", [(False, "left_profile"), (True, "right_profile")])
def test_c07_report_uses_actual_profile(pictures, monkeypatch, swapped, view):
    data = mentolabial_candidate()
    data["photos"][1]["observed_view"] = view
    for observation in data["observations"]:
        for item in observation["evidence"]:
            if item["photo_id"] == "P02":
                item["view"] = view
    views = ("front", view)
    photo_id = "P02"
    if swapped:
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for observation in data["observations"]:
            for item in observation["evidence"]:
                item["photo_id"] = ids[item["photo_id"]]
        views = views[::-1]
        photo_id = "P01"
    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v14"
        assert len(report.regions) == 20
        region = report.regions[-1]
        assert (region.code, region.evidence_photo_ids) == (REGION, (photo_id,))
        assert "下唇与颏部之间可辨认出一段皮肤折线" in region.observations[0].text
        session.evidence_image(result, region_code=REGION, observation_id=FOLD, photo_id=photo_id).close()
        body = json.loads(calls[0].content)
        prompt = body["messages"][0]["content"]
        assert body["max_tokens"] == 8192
        assert "二十部位合计最多 24 条观察" in prompt
        assert "visibility=complete 时必须列齐该部位的全部规定子区" in prompt
        assert "仅单人图可把部位标为 complete 或 partial" in prompt
        subregions, _ = json.JSONDecoder().raw_decode(prompt.split("部位与子区表：", 1)[1])
        assert {region: set(subs) for region, subs in subregions.items()} == MENTOLABIAL_SUBREGIONS
        assert 'features 必须恰为 ["contour"]' in prompt
        assert result.provenance.prompt_version == "meijian.report.paired.mentolabial.prompt.v3"
        assert result.provenance.validator_version == "meijian.vision.validator.mentolabial.v5"
        assert "uncertainty_codes 仅可取" in prompt and "reason_codes 仅可取" in prompt
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case,rule,part", [
    ("incomplete_b07", "photo_complete_subregions", "B07"),
    ("c07_feature", "photo_capability_view_or_feature", REGION),
    ("missing_c07", "photo_region_keys", None),
    ("face_fields", "photo_face_assessability", None),
    ("no_face", "photo_single_face_visibility", "B07"),
    ("unknown_photo", "photo_capability_blocked", REGION),
])
def test_v14_diagnoses_photo_relations(pictures, monkeypatch, case, rule, part):
    data = mentolabial_candidate()
    profile = data["photos"][1]
    checks = profile["region_checks"]
    if case == "incomplete_b07":
        checks["B07"]["visible_subregions"].pop()
        checks["B07"]["supported_features"].pop()
    elif case == "unknown_photo":
        checks[REGION].update(visibility="partial", reason_codes=["low_detail"])
        profile["photo_id"] = "SENTINEL-UNBOUND"
    elif case == "c07_feature":
        checks[REGION]["supported_features"][0]["features"] = ["contour"]
    elif case == "missing_c07":
        del checks[REGION]
    elif case == "face_fields":
        profile["face_assessability"] = "unknown"
    else:
        profile.update(face_count=0, face_assessability="no_face")
    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
        detail = result.contract_diagnostic
        assert (detail.category, detail.location) == ("internal_relation", "MentolabialCandidatePhoto")
        context = detail.region_check_context
        photo_id = None if case == "unknown_photo" else "P02"
        assert (context.rule, context.photo_id, context.region_code) == (rule, photo_id, part)
        report = session.project(result).full_text
        assert rule in report and f"照片：{photo_id or '未知'}" in report
        assert "SENTINEL-UNBOUND" not in report and "PRIVATE-PROFILE.png" not in report
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["front", "oblique", "declared_conflict", "C02", "C08", "wrong_subregion",
                                  "shadow", "side", "reference", "duplicate", "two_photos", "C05", "old_v13"])
def test_c07_rejects_invalid_candidates(pictures, monkeypatch, case):
    data = mentolabial_candidate()
    front, profile = data["photos"]
    observation = data["observations"][-1]
    views = ("front", "left_profile")
    if case == "front":
        front["region_checks"][REGION] = profile["region_checks"][REGION]
        observation["evidence"][0].update(photo_id="P01", view="front")
    elif case == "oblique":
        profile["observed_view"] = "left_oblique"
        views = ("front", "left_oblique")
        observation["evidence"][0]["view"] = "left_oblique"
    elif case == "declared_conflict":
        views = ("front", "right_profile")
    elif case in {"C02", "C08"}:
        profile["region_checks"][REGION]["supported_features"] = []
        if case == "C02":
            assert front["region_checks"]["VERMILION"]["supported_features"]
            observation["evidence"][0].update(photo_id="P01", view="front")
        else:
            assert profile["region_checks"]["C08"]["supported_features"]
    elif case == "wrong_subregion":
        observation["evidence"][0]["subregion"] = "chin"
    elif case == "shadow":
        observation.update(feature="shadow", appearance="darker")
    elif case == "side":
        observation["side"] = "left"
    elif case == "reference":
        observation["reference"] = "lower_lip"
    elif case == "duplicate":
        data["observations"].append(dict(observation, observation_id="duplicate"))
        data["regions"][REGION]["observation_ids"].append("duplicate")
    elif case == "two_photos":
        observation["evidence"].append(dict(observation["evidence"][0], photo_id="P01"))
    elif case == "C05":
        data["regions"]["C05"] = data["regions"][REGION]
    else:
        data = tear_trough_candidate()
    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID"
        assert len(session.project(result).regions) == 20
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["empty", "occluded", "insufficient", "incomplete"])
def test_c07_distinguishes_empty_candidate_from_limits(pictures, monkeypatch, case):
    data = mentolabial_candidate()
    data["observations"].pop()
    region = data["regions"][REGION]
    region.update(observation_ids=[])
    part = data["photos"][1]["region_checks"][REGION]
    if case == "empty":
        region.update(conclusion="no_candidate_returned", evidence_photo_ids=["P02"])
    elif case == "incomplete":
        region.update(assessment="partial", conclusion="undetermined")
    else:
        region.update(assessment="unassessable", conclusion="undetermined")
        part.update(supported_features=[],
            reason_codes=["occluded"] if case == "occluded" else [])
    session, _, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        projected = report.regions[-1]
        assert (projected.assessment, projected.conclusion) == (region["assessment"], region["conclusion"])
        if case == "occluded":
            assert "occluded" in projected.limitations
            assert any(item.basis.action_code == "remove_occlusion" for item in session.project_guidance(result).items
                       if item.basis.region_code == REGION)
        elif case == "insufficient":
            assert "missing_view" in projected.limitations
            assert "核对" in projected.text
        elif case == "incomplete":
            assert projected.limitations == ("assessment_incomplete",)
            assert not projected.retake_requirements
    finally:
        session.close()


@pytest.mark.parametrize("reason", sorted(mentolabial_region.CAPABILITY_BLOCKERS))
@pytest.mark.parametrize("conclusion", ["candidate_observed", "no_candidate_returned", "undetermined"])
def test_c07_withdraws_blocked_support(pictures, monkeypatch, conclusion, reason):
    data = mentolabial_candidate()
    data["photos"][1]["region_checks"][REGION].update(
        visibility="complete" if conclusion == "candidate_observed" else "partial", reason_codes=[reason])
    if conclusion != "candidate_observed":
        data["observations"].pop()
        data["regions"][REGION].update(conclusion=conclusion, observation_ids=[],
            assessment="assessable" if conclusion == "no_candidate_returned" else "partial",
            evidence_photo_ids=["P02"] if conclusion == "no_candidate_returned" else [])
    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert len(report.regions) == 20
        assert any(region.observations for region in report.regions[:-1])
        projected = report.regions[-1]
        assert (projected.assessment, projected.conclusion) == ("unassessable", "undetermined")
        assert not projected.observations and not projected.evidence_photo_ids
        check = result._response.photos[1].region_checks[REGION]
        assert check.reason_codes == [reason] and not check.supported_features
        if reason in {"occluded", "low_detail", "quality_limited"}:
            assert any(item.basis.photo_id == "P02" and item.basis.region_code == REGION
                       for item in session.project_guidance(result).items)
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["wrong_feature", "wrong_evidence_view", "cross_region_reference",
                                  "other_photo_contract", "declared_view_conflict"])
def test_c07_withdrawal_does_not_mask_other_errors(pictures, monkeypatch, case):
    data = mentolabial_candidate()
    part = data["photos"][1]["region_checks"][REGION]
    part["reason_codes"] = ["low_detail"]
    if case == "wrong_feature":
        part["supported_features"][0]["features"] = ["contour"]
    elif case == "wrong_evidence_view":
        data["observations"][-1]["evidence"][0]["view"] = "right_profile"
    elif case == "cross_region_reference":
        data["regions"]["B07"]["observation_ids"].append(FOLD)
    elif case == "other_photo_contract":
        data["photos"][0]["face_assessability"] = "unknown"
    views = ("front", "right_profile" if case == "declared_view_conflict" else "left_profile")
    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID"
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["unused_profile", "claimed_from_profile", "front_multiple_features",
                                  "mixed_evidence", "empty_from_profile", "with_c07", "wrong_view_reference",
                                  "unclaimed_feature", "unrelated_empty_source", "conflicting_candidates"])
def test_v14_withdraws_invalid_vermilion_support(pictures, monkeypatch, case):
    data = mentolabial_candidate()
    front, profile = data["photos"]
    region = "VERMILION"
    findings = [o for o in data["observations"] if o["region_code"] == region]
    if case == "front_multiple_features":
        checks = front["region_checks"][region]
        for capability in checks["supported_features"]:
            capability["features"] = ["contour", "shadow"]
    else:
        checks = profile["region_checks"][region] = deepcopy(front["region_checks"][region])
    if case in {"claimed_from_profile", "wrong_view_reference", "unclaimed_feature", "conflicting_candidates"}:
        for observation in findings:
            observation["evidence"][0].update(
                photo_id="P02", view="right_profile" if case == "wrong_view_reference" else "left_profile")
        data["regions"][region]["evidence_photo_ids"] = ["P02"]
        if case == "unclaimed_feature":
            checks["supported_features"][0]["features"] = ["shadow"]
        if case == "conflicting_candidates":
            data["observations"].append(dict(findings[0], observation_id="opposed_lip",
                appearance="angular" if findings[0]["appearance"] == "rounded" else "rounded"))
            data["regions"][region]["observation_ids"].append("opposed_lip")
    elif case == "mixed_evidence":
        findings[0]["evidence"].append(dict(findings[0]["evidence"][0], photo_id="P02", view="left_profile"))
    elif case in {"empty_from_profile", "unrelated_empty_source"}:
        data["observations"] = [o for o in data["observations"] if o["region_code"] != region]
        data["regions"][region].update(assessment="assessable", conclusion="no_candidate_returned",
                                      observation_ids=[], evidence_photo_ids=["P02"])
        if case == "unrelated_empty_source":
            front["region_checks"][region]["supported_features"] = []
            data["regions"][region]["evidence_photo_ids"].append("P01")
    if case == "with_c07":
        profile["region_checks"][REGION]["reason_codes"] = ["low_detail"]

    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert len(calls) == 1
        if case in {"wrong_view_reference", "unclaimed_feature", "unrelated_empty_source", "conflicting_candidates"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert len(report.regions) == 20
        oral = next(r for r in report.regions if r.code == region)
        photo = result._response.photos[0 if case == "front_multiple_features" else 1]
        assert not photo.region_checks[region].supported_features
        if case in {"claimed_from_profile", "front_multiple_features", "empty_from_profile"}:
            assert oral.conclusion == "undetermined" and not oral.observations and not oral.evidence_photo_ids
        else:
            assert oral.observations and oral.evidence_photo_ids == ("P01",)
        assert report.regions[-1].conclusion == ("undetermined" if case == "with_c07" else "candidate_observed")
    finally:
        session.close()


@pytest.mark.parametrize("region,conclusion", [
    (None, "undetermined"),
    ("VERMILION", "candidate_observed"),
    ("VERMILION", "no_candidate_returned"),
    (REGION, "candidate_observed"),
    (REGION, "no_candidate_returned"),
])
def test_v14_does_not_withdraw_candidates_to_accept_multiface_input(pictures, monkeypatch, region, conclusion):
    data = mentolabial_candidate()
    front, profile = data["photos"]
    if region is not None:
        capability = deepcopy((front if region == "VERMILION" else profile)["region_checks"][region])
        if region == REGION:
            capability["reason_codes"] = ["low_detail"]
        observation = next(o for o in data["observations"] if o["region_code"] == region)
        observation["evidence"][0].update(photo_id="P02", view="left_profile")

    front.update(face_count=2, face_assessability="multiple_faces")
    for photo in data["photos"]:
        photo["region_checks"] = {code: deepcopy(MISSING) for code in data["regions"]}
    for result in data["regions"].values():
        result.update(assessment="unassessable", conclusion="undetermined",
                      observation_ids=[], evidence_photo_ids=[])
    data["observations"] = []
    if region is not None:
        profile["region_checks"][region] = capability
        data["regions"][region].update(assessment="assessable", conclusion=conclusion, evidence_photo_ids=["P02"])
        if conclusion == "candidate_observed":
            data["observations"].append(observation)
            data["regions"][region]["observation_ids"] = [observation["observation_id"]]

    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if region is None:
            assert result.error_code is None and result.status == "out_of_scope"
            assert not result._response.observations
        else:
            assert (result.error_code, result.failure_phase, result.status) == (
                "MODEL_OUTPUT_INVALID", "candidate_contract", "failed")
        assert len(calls) == 1
    finally:
        session.close()


def test_v13_rejects_c07_and_v14_cannot_use_old_confirmation(pictures, monkeypatch):
    v13, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, handler=lambda _: envelope(mentolabial_candidate()))
    try:
        assert v13.execute_once(v13.challenge).error_code == "MODEL_OUTPUT_INVALID"
        assert len(calls) == 1
        old_challenge = v13.challenge
    finally:
        v13.close()
    v14, v14_calls, _ = prepare(pictures, monkeypatch, mentolabial=True)
    try:
        assert v14.execute_once(old_challenge).error_code == "REMOTE_NOT_AUTHORIZED"
        assert not v14_calls
    finally:
        v14.close()


def test_c07_retake_schema_limits():
    from meijian_v2.vision_contract import MentolabialPhotoRetakes, MentolabialRetakes

    item = dict(region_code=REGION, subregion=FOLD, required_view="left_profile", action_code="add_view")
    for annotation, cap in ((MentolabialPhotoRetakes, 61), (MentolabialRetakes, 24)):
        adapter = TypeAdapter(annotation)
        assert len(adapter.validate_python([item] * cap)) == cap
        with pytest.raises(ValidationError):
            adapter.validate_python([item] * (cap + 1))


def test_c07_preserves_generated_photo_retakes(pictures, monkeypatch):
    data = mentolabial_candidate()
    front, profile = data["photos"]
    for code, result in data["regions"].items():
        if code == "JAWLINE":
            continue
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
        front["region_checks"][code] = dict(MISSING, reason_codes=["occluded", "low_detail"])
        profile["region_checks"][code] = deepcopy(MISSING)
    profile["region_checks"][REGION]["reason_codes"] = ["occluded", "low_detail"]
    data["observations"] = [obs for obs in data["observations"] if obs["region_code"] == "JAWLINE"]
    session, _, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        front, profile = report.photos
        assert len(front.retake_requirements) == 36
        assert {(item.region_code, item.action_code) for item in profile.retake_requirements} == {
            (REGION, "increase_detail"), (REGION, "remove_occlusion")}
        guidance = {item.basis.action_code for item in session.project_guidance(result).items
                    if item.basis.photo_id == "P02" and item.basis.region_code == REGION}
        assert guidance == {"increase_detail", "remove_occlusion"}
    finally:
        session.close()


@pytest.mark.parametrize("count", [24, 25])
def test_c07_total_observation_budget(pictures, monkeypatch, count):
    data = mentolabial_candidate(tear_trough_candidate(eye_shape_candidate(brow_tail_candidate(under_eye_candidate(
        candidate_with_observation_count(count - 6))))))
    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        schema, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 24
        assert "二十部位合计最多 24 条观察" in rules and "十九部位" not in rules
        assert len(calls) == 1 and len(calls[0].content) < MAX_REQUEST_BYTES
        if count == 24:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == count
        else:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
            assert result.contract_diagnostic.location == "MentolabialPairedCandidate.observations"
    finally:
        session.close()


@pytest.mark.parametrize("case,expected", [("limit", None), ("over", "RESPONSE_TOO_LARGE"),
                                         ("truncated", "RESPONSE_TRUNCATED")])
def test_c07_response_budget_and_truncation(pictures, monkeypatch, case, expected):
    response = envelope(mentolabial_candidate(), finish="length" if case == "truncated" else "stop")
    content = response.content.ljust(MAX_RESPONSE_BYTES + (case == "over"), b" ")
    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True,
        handler=lambda _: httpx.Response(200, content=content))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == expected, session.project(result).full_text
        assert len(calls) == 1
    finally:
        session.close()


def test_c07_request_budget_counts_the_complete_wire_body(pictures, monkeypatch):
    def body_size():
        session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True,
            handler=lambda _: envelope(mentolabial_candidate()))
        try:
            result = session.execute_once(session.challenge)
            return result.error_code, len(calls[0].content) if calls else 0
        finally:
            session.close()

    error, size = body_size()
    assert error is None and 0 < size < MAX_REQUEST_BYTES
    monkeypatch.setattr(vision_provider, "MAX_REQUEST_BYTES", size)
    assert body_size() == (None, size)
    monkeypatch.setattr(vision_provider, "MAX_REQUEST_BYTES", size - 1)
    with pytest.raises(ProviderError, match="REQUEST_TOO_LARGE"):
        prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: pytest.fail("oversize request sent"))


@pytest.mark.parametrize("late", [False, True])
def test_c07_cancel_cannot_publish(pictures, monkeypatch, late):
    def handler(_):
        session.cancel()
        return envelope(mentolabial_candidate())

    session, calls, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=handler)
    try:
        if not late:
            session.cancel()
        result = session.execute_once(session.challenge)
        assert result.error_code == "EXECUTION_CANCELLED"
        with pytest.raises(StructuredReportError):
            session.project(result)
        assert len(calls) == int(late)
    finally:
        session.close()


def test_c07_diagnostic_excludes_invalid_subregion_value(pictures, monkeypatch):
    data = mentolabial_candidate()
    marker = "PRIVATE-RAW-C07-VALUE"
    data["observations"][-1]["evidence"][0]["subregion"] = marker
    session, _, _ = prepare(pictures, monkeypatch, mentolabial=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID"
        assert result.contract_diagnostic is not None
        assert "subregion" in result.contract_diagnostic.location
        assert marker not in repr(result.contract_diagnostic) and marker not in session.project(result).full_text
    finally:
        session.close()


def test_c07_window_shows_profile_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), mentolabial=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(mentolabial_candidate()))
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "下唇与颏部之间" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P02"}
        window._report_section.set("下唇至颏部过渡")
        window._report_section.event_generate("<<ComboboxSelected>>")
        window.root.update()
        assert window._notebook.tab("current", "text") == "下唇至颏部过渡"
    finally:
        window.close()
