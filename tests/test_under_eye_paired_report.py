"""Fifteen-region shadow evidence tests with synthetic images and MockTransport."""

from dataclasses import replace
import json
import tkinter as tk

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2 import media
from meijian_v2.media import PreprocessConfig
from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_contract import UnderEyePhotoRetakes, UnderEyeRetakes
from meijian_v2.vision_provider import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ProviderError
from test_evidence_viewer import tk_runtime
from test_lateral_canthus_paired_report import candidate_with_observation_count, lateral_canthus_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


REGION = "PERIORBITAL"
SURFACE = "under_eye_surface"


def under_eye_candidate(data=None):
    data = lateral_canthus_candidate() if data is None else data
    front, profile = data["photos"]
    front["region_checks"][REGION] = dict(visibility="complete", visible_subregions=[SURFACE],
        supported_features=[dict(subregion=SURFACE, features=["shadow"])], reason_codes=[])
    profile["region_checks"][REGION] = dict(visibility="none", visible_subregions=[],
        supported_features=[], reason_codes=["missing_view"])
    data["regions"][REGION] = dict(assessment="assessable", conclusion="candidate_observed",
        evidence_photo_ids=[], observation_ids=[SURFACE])
    data["observations"].append(dict(observation_id=SURFACE, region_code=REGION, subregion=SURFACE,
        side="unknown", reference=None, feature="shadow", appearance="darker",
        evidence=[dict(photo_id="P01", view="front", subregion=SURFACE)], uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("swapped,mode", [(False, "preserve"), (True, "max_edge_2048")])
def test_under_eye_binds_actual_front(pictures, monkeypatch, swapped, mode):
    data = under_eye_candidate()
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
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True, views=views,
        preprocess_config=PreprocessConfig(mode), handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v10" and len(report.regions) == 15
        region = report.regions[-1]
        assert region.code == REGION and region.evidence_photo_ids == (photo_id,)
        assert "一处眼下皮肤较同图邻近皮肤暗" in region.observations[0].text
        session.evidence_image(result, region_code=REGION, observation_id=SURFACE, photo_id=photo_id).close()
        assert session.project_guidance(result).rules_version == "meijian.retake.rules.under-eye.v1"
        body = json.loads(calls[0].content)
        prompt = body["messages"][0]["content"]
        assert body["max_tokens"] == 8192
        assert "十五部位合计最多 24 条观察" in prompt and "镜片色偏" in prompt
        assert "uncertainty_codes 仅可取" in prompt and "reason_codes 仅可取" in prompt
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


def test_v10_preserves_side_shadow_for_existing_regions(pictures, monkeypatch):
    data = under_eye_candidate()
    supports = data["photos"][1]["region_checks"]["B07"]["supported_features"]
    next(item for item in supports if item["subregion"] == "nasal_root")["features"].append("shadow")
    data["observations"].append(dict(observation_id="old-side-shadow", region_code="B07",
        subregion="nasal_root", side="unknown", reference=None, feature="shadow", appearance="darker",
        evidence=[dict(photo_id="P02", view="left_profile", subregion="nasal_root")],
        uncertainty_codes=["candidate_only"]))
    data["regions"]["B07"]["observation_ids"].append("old-side-shadow")
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        region = next(region for region in report.regions if region.code == "B07")
        observation = next(obs for obs in region.observations if obs.observation_id == "old-side-shadow")
        assert observation.evidence[0].photo_id == "P02" and len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["missing_key", "extra_key", "subregion", "feature", "side", "reference",
                                 "two_evidence", "two_observations", "complete_coverage", "evidence_support",
                                 "wrong_photo", "side_capability", "wrong_view", "unknown_view", "declared_conflict"])
def test_under_eye_rejects_invalid_evidence(pictures, monkeypatch, case):
    data = under_eye_candidate()
    obs = data["observations"][-1]
    views = ("front", "left_profile")
    if case == "missing_key":
        del data["photos"][1]["region_checks"][REGION]
    elif case == "extra_key":
        data["regions"]["TEAR_TROUGH"] = data["regions"][REGION]
    elif case == "subregion":
        obs["evidence"][0]["subregion"] = "upper_eyelid_fold"
    elif case == "feature":
        obs.update(feature="crease", appearance="visible")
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
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(report.regions) == 15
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
    ("missing_region", "internal_relation", "UnderEyePairedCandidate"),
    ("missing_check", "internal_relation", "UnderEyeCandidatePhoto"),
    ("side_capability", "internal_relation", "UnderEyeCandidatePhoto"),
    ("bad_photo_count", "type_error", "UnderEyePairedPhotoCandidate.face_count"),
    ("a09_side", "internal_relation", "UnderEyeObservation"),
    ("b04_type", "invalid_enum", "UnderEyeObservation.side"),
    ("bad_evidence_view", "invalid_enum", "UnderEyeEvidence.view"),
    ("bad_visibility", "invalid_enum", "UnderEyeRegionCheck.visibility"),
    ("bad_feature", "invalid_enum", "UnderEyeSupportedFeatures.features"),
    ("nested_relation", "internal_relation", "RegionCheck"),
])
def test_under_eye_contract_diagnostics_are_redacted(
        pictures, monkeypatch, caplog, capsys, case, category, location):
    data = under_eye_candidate()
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
    elif case == "a09_side":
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
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True, handler=lambda _: envelope(data))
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
def test_under_eye_limits_follow_the_actual_evidence(pictures, monkeypatch, case):
    data = under_eye_candidate()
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
            # The mock marks the under-eye comparison as limited by lighting.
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
    session, _, _ = prepare(pictures, monkeypatch, under_eye=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case == "wrong_empty_photo":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        under_eye = report.regions[-1]
        items = [i for i in session.project_guidance(result).items if i.basis.region_code == REGION]
        if case == "empty":
            assert under_eye.conclusion == "no_candidate_returned" and not under_eye.observations and not items
        elif case == "side_quality":
            assert under_eye.limitations == ("assessment_incomplete",) and not items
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
                assert "缺少可用的正面眼下明暗支持记录" in under_eye.text
                assert "请核对现有正面照片" in under_eye.text
                assert "缺少所需视角" not in under_eye.text
                assert "先核对现有正面照片" in item.action_text
    finally:
        session.close()


@pytest.mark.parametrize(("region", "case"), [
    (REGION, "valid"), (REGION, "observed"), (REGION, "empty"), ("LATERAL_CANTHUS", "valid"),
    (REGION, "incomparable_light"),
])
def test_v10_conflict_preserves_other_observations(pictures, monkeypatch, region, case):
    data = under_eye_candidate()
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
    session, _, _ = prepare(pictures, monkeypatch, under_eye=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case in {"observed", "empty"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            assert result.contract_diagnostic.location == "under_eye_conflict"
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


def test_v9_rejects_under_eye_and_v10_rejects_v9_confirmation(pictures, monkeypatch):
    old, old_calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, handler=lambda _: envelope(under_eye_candidate()))
    try:
        result = old.execute_once(old.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(old_calls) == 1
        assert len(old.project(result).regions) == 14
        old_challenge = old.challenge
    finally:
        old.close()
    new, new_calls, _ = prepare(pictures, monkeypatch, under_eye=True)
    try:
        assert new.execute_once(old_challenge).error_code == "REMOTE_NOT_AUTHORIZED"
        assert not new_calls
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            prepare(pictures, monkeypatch, lateral_canthus=True, under_eye=True)
    finally:
        new.close()


def test_under_eye_truncated_response_is_not_retried(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True,
        handler=lambda _: envelope(under_eye_candidate(), finish="length"))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "RESPONSE_TRUNCATED" and len(calls) == 1
        assert not session.project_guidance(result).items
    finally:
        session.close()


@pytest.mark.parametrize("extra", [0, 1])
def test_under_eye_response_budget(pictures, monkeypatch, extra):
    content = envelope(under_eye_candidate()).content.ljust(MAX_RESPONSE_BYTES + extra, b" ")
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True,
        handler=lambda _: httpx.Response(200, content=content))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == ("RESPONSE_TOO_LARGE" if extra else None)
        assert len(calls) == 1 and len(calls[0].content) < MAX_REQUEST_BYTES
    finally:
        session.close()


@pytest.mark.parametrize("count", [25, 26, 28])
def test_under_eye_keeps_all_photo_retakes(pictures, monkeypatch, count):
    data = under_eye_candidate()
    front, profile = data["photos"]
    one_action = set(("BROW", "GLABELLA", "LATERAL_CANTHUS")[:28 - count])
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
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert report.status == "partial" and len(report.regions) == 15
        assert result.provenance.validator_version == "meijian.vision.validator.under-eye.v1"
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
def test_under_eye_total_observation_budget(pictures, monkeypatch, count):
    data = under_eye_candidate(candidate_with_observation_count(count - 1))
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True, handler=lambda _: envelope(data))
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
                "collection_constraint", "UnderEyePairedCandidate.observations")
            assert not session.project_guidance(result).items
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        schema_text, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        limit = json.loads(schema_text)["properties"]["observations"]["maxItems"]
        assert limit == 24 and f"十五部位合计最多 {limit} 条观察" in rules
        assert "同步核对各部位的 observation_ids" in rules
        assert "隐瞒证据冲突" in rules and "编造、隐藏或改写观察" not in rules
        assert result.provenance.prompt_version == "meijian.report.paired.under-eye.prompt.v1"
    finally:
        session.close()


def test_under_eye_retake_list_budgets():
    retake = dict(region_code=REGION, subregion=SURFACE, required_view="front", action_code="increase_detail")
    for retake_type, limit in [(UnderEyeRetakes, 24), (UnderEyePhotoRetakes, 46)]:
        adapter = TypeAdapter(retake_type)
        assert len(adapter.validate_python([retake] * limit)) == limit
        with pytest.raises(ValidationError):
            adapter.validate_python([retake] * (limit + 1))


@pytest.mark.parametrize("action,error", [("cancel", "EXECUTION_CANCELLED"),
                                          ("expire", "AUTHORIZATION_EXPIRED")])
def test_under_eye_stale_confirmation_never_sends(pictures, monkeypatch, action, error):
    now = [0]
    session, calls, _ = prepare(pictures, monkeypatch, under_eye=True, clock=lambda: now[0])
    try:
        if action == "cancel":
            session.cancel()
        else:
            now[0] = 3600
        assert session.execute_once(session.challenge).error_code == error
        assert not calls
    finally:
        session.close()


def test_under_eye_window_displays_bound_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), under_eye=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path,
            handler=lambda _: envelope(under_eye_candidate()))
        assert "十五部位" in window.disclosure.get("1.0", "end") and not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "一处眼下皮肤" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P01"}
    finally:
        window.close()
