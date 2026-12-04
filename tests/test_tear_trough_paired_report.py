"""Nineteen-region inner under-eye fold evidence tests with synthetic images and MockTransport."""

from dataclasses import replace
import json
import tkinter as tk

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2 import media
from meijian_v2.media import PreprocessConfig
from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_provider import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ProviderError
from test_evidence_viewer import tk_runtime
from test_lateral_canthus_paired_report import candidate_with_observation_count
from test_under_eye_paired_report import under_eye_candidate
from test_brow_tail_paired_report import brow_tail_candidate
from test_eye_shape_paired_report import eye_shape_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


REGION = "TEAR_TROUGH"
LINE = "inner_under_eye_fold"


def tear_trough_candidate(data=None):
    data = eye_shape_candidate() if data is None else data
    front, profile = data["photos"]
    front["region_checks"][REGION] = dict(visibility="complete", visible_subregions=[LINE],
        supported_features=[dict(subregion=LINE, features=["crease"])], reason_codes=[])
    profile["region_checks"][REGION] = dict(visibility="none", visible_subregions=[],
        supported_features=[], reason_codes=["missing_view"])
    data["regions"][REGION] = dict(assessment="assessable", conclusion="candidate_observed",
        evidence_photo_ids=[], observation_ids=[LINE])
    data["observations"].append(dict(observation_id=LINE, region_code=REGION, subregion=LINE,
        side="unknown", reference=None, feature="crease", appearance="visible",
        evidence=[dict(photo_id="P01", view="front", subregion=LINE)], uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("swapped,mode", [(False, "preserve"), (True, "max_edge_2048")])
def test_tear_trough_binds_actual_front(pictures, monkeypatch, swapped, mode):
    data = tear_trough_candidate()
    views = ("unknown", "left_profile")
    photo_id = "P02" if swapped else "P01"
    if swapped:
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for observation in data["observations"]:
            for evidence in observation["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
        views = views[::-1]
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, views=views,
        preprocess_config=PreprocessConfig(mode), handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v13" and len(report.regions) == 19
        region = report.regions[-1]
        assert region.code == REGION and region.evidence_photo_ids == (photo_id,)
        assert "一处眼下内侧向上颊过渡处可辨认出一段皮肤折线" in region.observations[0].text
        by_code = {region.code: region for region in report.regions}
        assert by_code["PERIORBITAL"].observations[0].feature == "shadow"
        assert by_code["LOWER_EYELID"].observations[0].feature == "contour"
        session.evidence_image(result, region_code=REGION, observation_id=LINE, photo_id=photo_id).close()
        assert session.project_guidance(result).rules_version == "meijian.retake.rules.tear-trough.v1"
        body = json.loads(calls[0].content)
        prompt = body["messages"][0]["content"]
        assert body["max_tokens"] == 8192
        assert "十九部位合计最多 24 条观察" in prompt and "内眼角" in prompt
        assert "同一线段只归一个部位" in prompt
        assert "uncertainty_codes 仅可取" in prompt and "reason_codes 仅可取" in prompt
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["missing_key", "extra_key", "subregion", "feature", "wrong_appearance", "side", "reference",
                                 "two_evidence", "two_observations", "complete_coverage", "evidence_support",
                                 "wrong_photo", "side_capability", "PERIORBITAL", "LOWER_EYELID", "B07", "CHEEK",
                                 "wrong_view", "unknown_view", "declared_conflict"])
def test_tear_trough_rejects_invalid_evidence(pictures, monkeypatch, case):
    data = tear_trough_candidate()
    obs = data["observations"][-1]
    views = ("front", "left_profile")
    if case == "missing_key":
        del data["photos"][1]["region_checks"][REGION]
    elif case == "extra_key":
        data["regions"]["EYE_BAG"] = data["regions"][REGION]
    elif case == "subregion":
        obs["evidence"][0]["subregion"] = "lower_lash_adjacent_skin_contour"
    elif case == "feature":
        obs.update(feature="shadow", appearance="darker")
    elif case == "wrong_appearance":
        obs["appearance"] = "rounded"
    elif case == "side":
        obs["side"] = "left"
    elif case == "reference":
        obs["reference"] = "lower_lip"
    elif case == "two_evidence":
        obs["evidence"].append(dict(obs["evidence"][0], photo_id="P02"))
    elif case == "two_observations":
        data["observations"].append(dict(obs, observation_id="other"))
        data["regions"][REGION]["observation_ids"].append("other")
    elif case == "wrong_photo":
        obs["evidence"][0]["photo_id"] = "P02"
    elif case == "side_capability":
        data["photos"][1]["region_checks"][REGION] = data["photos"][0]["region_checks"][REGION]
    elif case in {"PERIORBITAL", "LOWER_EYELID", "B07", "CHEEK"}:
        front = data["photos"][0]["region_checks"]
        if case == "B07":
            assert data["photos"][1]["region_checks"][case]["supported_features"]
            front[REGION]["supported_features"] = data["photos"][1]["region_checks"][case]["supported_features"]
        else:
            assert front[case]["supported_features"]
            front[REGION]["supported_features"] = front[case]["supported_features"]
    elif case == "wrong_view":
        obs["evidence"][0]["view"] = "left_profile"
    elif case == "unknown_view":
        data["photos"][0]["observed_view"] = "unknown"
    elif case == "declared_conflict":
        views = ("right_oblique", "left_profile")
    else:
        data["photos"][0]["region_checks"][REGION]["supported_features"] = []
        if case == "evidence_support":
            data["regions"][REGION]["assessment"] = "partial"
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(report.regions) == 19
        assert not session.project_guidance(result).items and len(calls) == 1
        if case in {"evidence_support", "complete_coverage"}:
            assert result.failure_phase == "candidate_graph"
            assert result.contract_diagnostic.location == case
        if case == "evidence_support":
            context = result.contract_diagnostic.support_context
            assert (context.photo_id, context.region_code, context.reason) == (
                "P01", REGION, "feature_not_supported")
    finally:
        session.close()


@pytest.mark.parametrize("case,category,location", [
    ("missing_region", "internal_relation", "TearTroughPairedCandidate"),
    ("missing_check", "internal_relation", "TearTroughCandidatePhoto"),
    ("side_capability", "internal_relation", "TearTroughCandidatePhoto"),
    ("bad_photo_count", "type_error", "TearTroughPairedPhotoCandidate.face_count"),
    ("a07_side", "internal_relation", "TearTroughObservation"),
    ("b04_type", "invalid_enum", "TearTroughObservation.side"),
    ("bad_evidence_view", "invalid_enum", "TearTroughEvidence.view"),
    ("bad_visibility", "invalid_enum", "TearTroughRegionCheck.visibility"),
    ("bad_feature", "invalid_enum", "TearTroughSupportedFeatures.features"),
    ("nested_relation", "internal_relation", "RegionCheck"),
])
def test_tear_trough_contract_diagnostics_are_redacted(
        pictures, monkeypatch, caplog, capsys, case, category, location):
    data = tear_trough_candidate()
    marker = "SYNTHETIC-PRIVATE"
    front, profile = data["photos"]
    check = front["region_checks"][REGION]
    if case == "missing_region":
        del data["regions"][REGION]
    elif case == "missing_check":
        del profile["region_checks"][REGION]
    elif case == "side_capability":
        profile["region_checks"][REGION] = check
    elif case == "bad_photo_count":
        front["face_count"] = marker
    elif case == "a07_side":
        data["observations"][-1]["side"] = "left"
    elif case == "b04_type":
        next(o for o in data["observations"] if o["region_code"] == "B04")["side"] = marker
    elif case == "bad_evidence_view":
        data["observations"][-1]["evidence"][0]["view"] = marker
    elif case == "bad_visibility":
        check["visibility"] = marker
    elif case == "bad_feature":
        check["supported_features"][0]["features"] = [marker]
    else:
        check["visible_subregions"] = []
        data["photos"].reverse()  # Diagnostic photo labels follow input order, not candidate order.
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        detail = result.contract_diagnostic
        assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
        assert (detail.category, detail.location) == (category, location)
        assert f"位置：{location}" in report.full_text
        assert report.status == "failed" and not session.project_guidance(result).items
        if case == "nested_relation":
            context = detail.region_check_context
            assert (context.rule, context.photo_id, context.region_code) == (
                "supported_subregion_visible", "P01", REGION)
        captured = capsys.readouterr()
        assert marker not in repr(detail) + report.full_text + caplog.text + captured.out + captured.err
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["empty", "wrong_empty_photo", "occluded", "lighting", "local_exposure", "gap",
                                 "side_quality", "front_quality"])
def test_tear_trough_limits_follow_the_actual_evidence(pictures, monkeypatch, case):
    data = tear_trough_candidate()
    region = data["regions"][REGION]
    front, profile = [p["region_checks"][REGION] for p in data["photos"]]
    if case in {"empty", "wrong_empty_photo"}:
        data["observations"].pop()
        region.update(conclusion="no_candidate_returned", observation_ids=[],
                      evidence_photo_ids=["P01" if case == "empty" else "P02"])
    elif case in {"occluded", "lighting", "local_exposure", "gap"}:
        data["observations"].pop()
        front["supported_features"] = []
        region.update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
        if case == "occluded":
            front.update(visibility="none", visible_subregions=[], reason_codes=["occluded"])
        elif case == "lighting":
            # The mock marks the tear-trough comparison as limited by lighting.
            front["reason_codes"] = ["quality_limited"]
        elif case == "local_exposure":
            prepare_photo = media._prepare

            def with_exposure(raw, config, photo_id, output_limit):
                metadata, png = prepare_photo(raw, config, photo_id, output_limit)
                if photo_id == "P01":
                    metadata = replace(metadata, technical_quality="limited", quality_reasons=("exposure",))
                return metadata, png

            monkeypatch.setattr(media, "_prepare", with_exposure)
    else:
        region["assessment"] = "partial"
        (profile if case == "side_quality" else front)["reason_codes"] = ["low_detail"]
    session, _, _ = prepare(pictures, monkeypatch, tear_trough=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case == "wrong_empty_photo":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        tear_trough = report.regions[-1]
        items = [i for i in session.project_guidance(result).items if i.basis.region_code == REGION]
        if case == "empty":
            assert tear_trough.conclusion == "no_candidate_returned" and not tear_trough.observations and not items
        elif case == "side_quality":
            assert tear_trough.limitations == ("assessment_incomplete",) and not items
        else:
            item, = items
            expected = {"occluded": ("front", "remove_occlusion", "P01"),
                        "lighting": ("front", "increase_detail", "P01"),
                        "local_exposure": ("front", "even_lighting", "P01"),
                        "gap": ("unknown", "add_view", None),
                        "front_quality": ("front", "increase_detail", "P01")}
            assert (item.basis.required_view, item.basis.action_code, item.basis.photo_id) == expected[case]
            if case == "local_exposure":
                assert item.basis.source == "local_quality"
            if case == "gap":
                assert "缺少可用的正面眼下内侧折线支持记录" in tear_trough.text
                assert "请核对现有正面照片" in tear_trough.text
                assert "缺少所需视角" not in tear_trough.text
                assert "先核对现有正面照片" in item.action_text
    finally:
        session.close()


@pytest.mark.parametrize(("region", "case"), [
    (REGION, "valid"), (REGION, "observed"), (REGION, "empty"), ("BROW", "valid"),
    (REGION, "incomparable_light"),
])
def test_v13_conflict_preserves_other_observations(pictures, monkeypatch, region, case):
    data = tear_trough_candidate()
    first, second = data["photos"]
    second["observed_view"] = "front"
    for code, result in data["regions"].items():
        if code in {"CHEEK", region}:
            continue
        for photo in data["photos"]:
            photo["region_checks"][code] = dict(visibility="none", visible_subregions=[],
                supported_features=[], reason_codes=["low_detail"])
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    second["region_checks"][region] = dict(first["region_checks"][region], reason_codes=["conflicting_views"])
    if case == "incomparable_light":
        second["region_checks"][region].update(supported_features=[], reason_codes=["quality_limited"])
    data["observations"] = [o for o in data["observations"]
        if o["region_code"] == "CHEEK" or (case in {"observed", "incomparable_light"} and o["region_code"] == region)]
    if case == "valid":
        data["regions"][region].update(assessment="partial", conclusion="undetermined", observation_ids=[])
    elif case == "empty":
        data["regions"][region].update(conclusion="no_candidate_returned", observation_ids=[], evidence_photo_ids=["P01"])
    session, _, _ = prepare(pictures, monkeypatch, tear_trough=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case in {"observed", "empty"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            assert result.contract_diagnostic.location == "tear_trough_conflict"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        by_code = {r.code: r for r in report.regions}
        limited = by_code[region]
        if case == "incomparable_light":
            assert limited.conclusion == "candidate_observed" and limited.evidence_photo_ids == ("P01",)
            assert not limited.limitations
            return
        assert limited.limitations == ("conflicting_views",) and limited.conclusion == "undetermined"
        assert not limited.evidence_photo_ids and not limited.retake_requirements
        assert by_code["CHEEK"].conclusion == "candidate_observed"
        assert all(i.basis.region_code != region for i in session.project_guidance(result).items)
    finally:
        session.close()


def test_v12_rejects_tear_trough_and_v13_rejects_v12_confirmation(pictures, monkeypatch):
    old, old_calls, _ = prepare(pictures, monkeypatch, eye_shape=True, handler=lambda _: envelope(tear_trough_candidate()))
    try:
        result = old.execute_once(old.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(old_calls) == 1
        assert len(old.project(result).regions) == 18
        old_challenge = old.challenge
    finally:
        old.close()
    new, new_calls, _ = prepare(pictures, monkeypatch, tear_trough=True)
    try:
        assert new.execute_once(old_challenge).error_code == "REMOTE_NOT_AUTHORIZED"
        assert not new_calls
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            prepare(pictures, monkeypatch, eye_shape=True, tear_trough=True)
    finally:
        new.close()


def test_tear_trough_truncated_response_is_not_retried(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True,
        handler=lambda _: envelope(tear_trough_candidate(), finish="length"))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "RESPONSE_TRUNCATED" and len(calls) == 1
        assert not session.project_guidance(result).items
    finally:
        session.close()


@pytest.mark.parametrize("extra", [0, 1])
def test_tear_trough_response_budget(pictures, monkeypatch, extra):
    content = envelope(tear_trough_candidate()).content.ljust(MAX_RESPONSE_BYTES + extra, b" ")
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True,
        handler=lambda _: httpx.Response(200, content=content))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == ("RESPONSE_TOO_LARGE" if extra else None)
        assert len(calls) == 1 and len(calls[0].content) < MAX_REQUEST_BYTES
    finally:
        session.close()


@pytest.mark.parametrize("count", [31, 34, 36])
def test_tear_trough_keeps_all_photo_retakes(pictures, monkeypatch, count):
    data = tear_trough_candidate()
    front, profile = data["photos"]
    one_action = set(("BROW", "GLABELLA", "LATERAL_CANTHUS", "FOREHEAD", "PERIORBITAL")[:36 - count])
    for code, result in data["regions"].items():
        if code == "JAWLINE":
            continue
        result.update(assessment="unassessable", conclusion="undetermined",
                      observation_ids=[], evidence_photo_ids=[])
        front["region_checks"][code] = dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["low_detail"] if code in one_action else ["occluded", "low_detail"])
        profile["region_checks"][code] = dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["missing_view"])
    data["observations"] = [obs for obs in data["observations"] if obs["region_code"] == "JAWLINE"]
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert report.status == "partial" and len(report.regions) == 19
        assert result.provenance.validator_version == "meijian.vision.validator.tear-trough.v1"
        expected = {(code, "increase_detail") for code in data["regions"] if code != "JAWLINE"}
        expected |= {(code, "remove_occlusion") for code in data["regions"] if code not in one_action | {"JAWLINE"}}
        front, profile = report.photos
        assert len(front.retake_requirements) == count and not profile.retake_requirements
        assert {(item.region_code, item.action_code) for item in front.retake_requirements} == expected
        guidance = [item.basis for item in session.project_guidance(result).items if item.basis.photo_id == front.photo_id]
        assert {(item.region_code, item.action_code) for item in guidance} == expected
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("count", [24, 25])
def test_tear_trough_total_observation_budget(pictures, monkeypatch, count):
    data = tear_trough_candidate(eye_shape_candidate(brow_tail_candidate(under_eye_candidate(
        candidate_with_observation_count(count - 5)))))
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if count == 24:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == count
        else:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
            assert (result.contract_diagnostic.category, result.contract_diagnostic.location) == (
                "collection_constraint", "TearTroughPairedCandidate.observations")
            assert not session.project_guidance(result).items
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        schema_text, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        limit = json.loads(schema_text)["properties"]["observations"]["maxItems"]
        assert limit == 24 and f"十九部位合计最多 {limit} 条观察" in rules
        assert "同步核对各部位的 observation_ids" in rules
        assert "隐瞒证据冲突" in rules and "编造、隐藏或改写观察" not in rules
        assert result.provenance.prompt_version == "meijian.report.paired.tear-trough.prompt.v2"
    finally:
        session.close()


def four_region_limits_candidate():
    data = tear_trough_candidate()
    affected = {"B04", "B07", "B08", "C08"}
    data["observations"] = [obs for obs in data["observations"] if obs["region_code"] not in affected]
    for code in affected:
        data["regions"][code].update(assessment="partial", conclusion="undetermined",
                                     observation_ids=[], evidence_photo_ids=[])
    return data


def test_v13_explains_four_region_limits_without_changing_evidence(pictures, monkeypatch):
    data = four_region_limits_candidate()
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert report.status == "partial" and len(calls) == 1
        regions = {region.code: region for region in report.regions}
        assert all(regions[code].conclusion == "undetermined" and not regions[code].observations
                   for code in ("B04", "B07", "B08", "C08"))
        for code in ("B04", "B08"):
            assert "缺少目标部位或属性的可用支持记录" in regions[code].text
            assert "方向尚未确认" in regions[code].text
        for code in ("B07", "C08"):
            assert regions[code].limitations == ("assessment_incomplete",)
            assert not regions[code].retake_requirements
            assert "照片能力记录已覆盖要求，但本次候选评估未完成" in regions[code].text
        assert "缺少目标部位或属性的可用支持记录" in report.overview
        assert "照片能力记录已覆盖要求，但本次候选评估未完成" in report.full_text
        guidance = session.project_guidance(result)
        assert {"B07", "C08"} <= set(guidance.incomplete_regions)
        for item in guidance.items:
            if item.basis.region_code in {"B04", "B08"} and item.basis.required_view == "unknown":
                assert "先核对现有照片" in item.action_text
        assert regions[REGION].conclusion == "candidate_observed"
    finally:
        session.close()


def test_v13_prompt_keeps_supported_local_observations_in_the_four_regions(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True,
        handler=lambda _: envelope(tear_trough_candidate()))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None and report.status == "partial" and len(calls) == 1
        assert all(region.conclusion == "candidate_observed" for region in report.regions)
        by_code = {region.code: region for region in report.regions}
        assert by_code["B04"].assessment == by_code["B08"].assessment == "partial"
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        assert "B04 和 B08 的局部证据成立时，使用 partial/candidate_observed" in prompt
        assert "局部可判读但无合规候选时，仍可保留 partial/undetermined" in prompt
        assert "B07 和 C08 需分别核对覆盖记录和本次候选判断" in prompt
        assert "完成评估并明确无适用候选" in prompt
        assert result.provenance.prompt_version == "meijian.report.paired.tear-trough.prompt.v2"
    finally:
        session.close()


def test_v13_window_shows_the_distinction_in_the_region_tabs(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), tear_trough=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path,
            handler=lambda _: envelope(four_region_limits_candidate()))
        send(window)
        finish(window)
        assert len(calls) == 1
        for code in ("B04", "B08"):
            text = window.outputs[code].get("1.0", "end")
            assert "缺少目标部位或属性的可用支持记录" in text and "方向尚未确认" in text
        for code in ("B07", "C08"):
            text = window.outputs[code].get("1.0", "end")
            assert "照片能力记录已覆盖要求，但本次候选评估未完成" in text
    finally:
        window.close()


def test_tear_trough_retake_list_budgets():
    from meijian_v2.vision_contract import TearTroughPhotoRetakes, TearTroughRetakes

    retake = dict(region_code=REGION, subregion=LINE, required_view="front", action_code="increase_detail")
    for retake_type, limit in [(TearTroughRetakes, 24), (TearTroughPhotoRetakes, 58)]:
        adapter = TypeAdapter(retake_type)
        assert len(adapter.validate_python([retake] * limit)) == limit
        with pytest.raises(ValidationError):
            adapter.validate_python([retake] * (limit + 1))


@pytest.mark.parametrize("action,error", [("cancel", "EXECUTION_CANCELLED"),
                                          ("expire", "AUTHORIZATION_EXPIRED")])
def test_tear_trough_stale_confirmation_never_sends(pictures, monkeypatch, action, error):
    now = [0]
    session, calls, _ = prepare(pictures, monkeypatch, tear_trough=True, clock=lambda: now[0])
    try:
        if action == "cancel":
            session.cancel()
        else:
            now[0] = 3600
        assert session.execute_once(session.challenge).error_code == error
        assert not calls
    finally:
        session.close()


def test_tear_trough_window_displays_bound_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), tear_trough=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path,
            handler=lambda _: envelope(tear_trough_candidate()))
        assert "十九部位" in window.disclosure.get("1.0", "end") and not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "一处眼下内侧" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P01"}
        window._report_section.set("眼下内侧折线")
        window._report_section.event_generate("<<ComboboxSelected>>")
        window.root.update()
        assert window._notebook.tab("current", "text") == "眼下内侧折线"
    finally:
        window.close()
