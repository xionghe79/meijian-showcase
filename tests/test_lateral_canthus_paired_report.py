"""Fourteen-region contract and projection using synthetic files and MockTransport."""

import json
import tkinter as tk

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2.media import PreprocessConfig
from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_contract import LateralCanthusPhotoRetakes, LateralCanthusRetakes
from meijian_v2.vision_provider import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ProviderError
from meijian_v2.vision_validation import permitted_view
from test_evidence_viewer import tk_runtime
from test_glabella_paired_report import glabella_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


REGION = "LATERAL_CANTHUS"
LINE = "lateral_canthus_skin_line"


def lateral_canthus_candidate():
    data = glabella_candidate()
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
def test_lateral_canthus_binds_actual_front(pictures, monkeypatch, swapped, mode):
    data = lateral_canthus_candidate()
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
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, views=views,
        preprocess_config=PreprocessConfig(mode), handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v9" and len(report.regions) == 14
        region = report.regions[-1]
        assert region.code == REGION and region.evidence_photo_ids == (photo_id,)
        assert "一处外眼角外侧皮肤可辨认出一段细线" in region.observations[0].text
        session.evidence_image(result, region_code=REGION, observation_id=LINE, photo_id=photo_id).close()
        assert session.project_guidance(result).rules_version == "meijian.retake.rules.lateral-canthus.v1"
        body = json.loads(calls[0].content)
        assert body["max_tokens"] == 8192
        prompt = body["messages"][0]["content"]
        assert "输出前逐条核对十四部位的每条观察" in prompt and "上挑眼线" in prompt
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("case", ["missing_key", "extra_key", "subregion", "feature", "side", "reference",
                                 "two_evidence", "two_observations", "complete_coverage", "evidence_support",
                                 "wrong_photo", "wrong_view", "unknown_view", "declared_conflict"])
def test_lateral_canthus_rejects_invalid_evidence(pictures, monkeypatch, case):
    data = lateral_canthus_candidate()
    obs = data["observations"][-1]
    views = ("front", "left_profile")
    if case == "missing_key":
        del data["photos"][1]["region_checks"][REGION]
    elif case == "extra_key":
        data["regions"]["PERIORBITAL"] = data["regions"][REGION]
    elif case == "subregion":
        obs["evidence"][0]["subregion"] = "upper_eyelid_fold"
    elif case == "feature":
        obs.update(feature="contour", appearance="rounded")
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
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, views=views,
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(report.regions) == 14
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
    ("missing_region", "internal_relation", "LateralCanthusPairedCandidate"),
    ("missing_check", "internal_relation", "LateralCanthusCandidatePhoto"),
    ("side_capability", "internal_relation", "LateralCanthusCandidatePhoto"),
    ("bad_photo_count", "type_error", "LateralCanthusPairedPhotoCandidate.face_count"),
    ("e03_side", "internal_relation", "LateralCanthusObservation"),
    ("b04_type", "invalid_enum", "LateralCanthusObservation.side"),
    ("bad_evidence_view", "invalid_enum", "LateralCanthusEvidence.view"),
    ("bad_visibility", "invalid_enum", "LateralCanthusRegionCheck.visibility"),
    ("bad_feature", "invalid_enum", "LateralCanthusSupportedFeatures.features"),
    ("nested_relation", "internal_relation", "RegionCheck"),
])
def test_lateral_canthus_contract_diagnostics_are_redacted(
        pictures, monkeypatch, caplog, capsys, case, category, location):
    data = lateral_canthus_candidate()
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
    elif case == "e03_side":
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
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, handler=lambda _: envelope(data))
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


@pytest.mark.parametrize("code,error", [
    ("low_detail", None), ("quality_limited", "MODEL_OUTPUT_INVALID"),
    ("missing_view", "MODEL_OUTPUT_INVALID"),
])
def test_lateral_canthus_prompt_distinguishes_reason_and_uncertainty(pictures, monkeypatch, code, error):
    data = lateral_canthus_candidate()
    data["observations"][-1]["uncertainty_codes"] = ["candidate_only", code]
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == error and len(calls) == 1
        if error:
            assert result.failure_phase == "candidate_contract"
            detail = result.contract_diagnostic
            assert (detail.category, detail.location) == (
                "invalid_enum", "LateralCanthusObservation.uncertainty_codes")
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        schema_text, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        definitions = json.loads(schema_text)["$defs"]
        uncertainty = definitions["LateralCanthusObservation"]["properties"]["uncertainty_codes"]["items"]["enum"]
        reasons = definitions["LateralCanthusRegionCheck"]["properties"]["reason_codes"]["items"]["enum"]
        reasons = [reason for reason in reasons if reason not in {"provider_failure", "assessment_incomplete"}]
        assert f"uncertainty_codes 仅可取 {'、'.join(uncertainty)}。" in rules
        assert f"reason_codes 仅可取 {'、'.join(reasons)}。" in rules
        assert '["candidate_only"]' in rules
        assert result.provenance.prompt_version == "meijian.report.paired.lateral-canthus.prompt.v3"
    finally:
        session.close()


@pytest.mark.parametrize("case", ["empty", "wrong_empty_photo", "occluded", "expression", "gap",
                                 "side_quality", "front_quality"])
def test_lateral_canthus_limits_follow_the_actual_evidence(pictures, monkeypatch, case):
    data = lateral_canthus_candidate()
    region = data["regions"][REGION]
    front, profile = [p["region_checks"][REGION] for p in data["photos"]]
    if case in {"empty", "wrong_empty_photo"}:
        data["observations"].pop()
        region.update(conclusion="no_candidate_returned", observation_ids=[],
                      evidence_photo_ids=["P01" if case == "empty" else "P02"])
    elif case in {"occluded", "expression", "gap"}:
        data["observations"].pop()
        front["supported_features"] = []
        region.update(assessment="unassessable", conclusion="undetermined", observation_ids=[])
        if case == "occluded":
            front.update(visibility="none", visible_subregions=[], reason_codes=["occluded"])
        elif case == "expression":
            # The mock marks the outer-eye detail as limited by expression.
            front["reason_codes"] = ["quality_limited"]
    else:
        region["assessment"] = "partial"
        (profile if case == "side_quality" else front)["reason_codes"] = ["low_detail"]
    session, _, _ = prepare(pictures, monkeypatch, lateral_canthus=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case == "wrong_empty_photo":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        lateral_canthus = report.regions[-1]
        items = [i for i in session.project_guidance(result).items if i.basis.region_code == REGION]
        if case == "empty":
            assert lateral_canthus.conclusion == "no_candidate_returned" and not lateral_canthus.observations and not items
        elif case == "side_quality":
            assert lateral_canthus.limitations == ("assessment_incomplete",) and not items
        else:
            item, = items
            expected = {"occluded": ("front", "remove_occlusion", "P01"),
                        "expression": ("front", "increase_detail", "P01"),
                        "gap": ("unknown", "add_view", None),
                        "front_quality": ("front", "increase_detail", "P01")}
            assert (item.basis.required_view, item.basis.action_code, item.basis.photo_id) == expected[case]
            if case == "gap":
                assert "缺少可用的正面外眼角细线支持记录" in lateral_canthus.text
                assert "请核对现有正面照片" in lateral_canthus.text
                assert "缺少所需视角" not in lateral_canthus.text
                assert "先核对现有正面照片" in item.action_text
    finally:
        session.close()


@pytest.mark.parametrize(("region", "case"), [
    (REGION, "valid"), (REGION, "observed"), (REGION, "empty"), ("GLABELLA", "valid"),
])
def test_v9_conflict_preserves_other_observations(pictures, monkeypatch, region, case):
    data = lateral_canthus_candidate()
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
    data["observations"] = [o for o in data["observations"]
        if o["region_code"] == "CHEEK" or (case == "observed" and o["region_code"] == region)]
    if case == "valid":
        data["regions"][region].update(assessment="partial", conclusion="undetermined", observation_ids=[])
    elif case == "empty":
        data["regions"][region].update(conclusion="no_candidate_returned", observation_ids=[], evidence_photo_ids=["P01"])
    session, _, _ = prepare(pictures, monkeypatch, lateral_canthus=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        if case != "valid":
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            assert result.contract_diagnostic.location == "lateral_canthus_conflict"
            return
        report = session.project(result)
        assert result.error_code is None, report.full_text
        by_code = {r.code: r for r in report.regions}
        limited = by_code[region]
        assert limited.limitations == ("conflicting_views",) and limited.conclusion == "undetermined"
        assert not limited.evidence_photo_ids and not limited.retake_requirements
        assert by_code["CHEEK"].conclusion == "candidate_observed"
        assert all(i.basis.region_code != region for i in session.project_guidance(result).items)
    finally:
        session.close()


def test_v8_rejects_lateral_canthus_and_v9_rejects_v8_confirmation(pictures, monkeypatch):
    old, old_calls, _ = prepare(pictures, monkeypatch, glabella=True, handler=lambda _: envelope(lateral_canthus_candidate()))
    try:
        result = old.execute_once(old.challenge)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and len(old_calls) == 1
        assert len(old.project(result).regions) == 13
        old_challenge = old.challenge
    finally:
        old.close()
    new, new_calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True)
    try:
        assert new.execute_once(old_challenge).error_code == "REMOTE_NOT_AUTHORIZED"
        assert not new_calls
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            prepare(pictures, monkeypatch, glabella=True, lateral_canthus=True)
    finally:
        new.close()


def test_lateral_canthus_truncated_response_is_not_retried(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True,
        handler=lambda _: envelope(lateral_canthus_candidate(), finish="length"))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == "RESPONSE_TRUNCATED" and len(calls) == 1
        assert not session.project_guidance(result).items
    finally:
        session.close()


@pytest.mark.parametrize("extra", [0, 1])
def test_lateral_canthus_response_budget(pictures, monkeypatch, extra):
    content = envelope(lateral_canthus_candidate()).content.ljust(MAX_RESPONSE_BYTES + extra, b" ")
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True,
        handler=lambda _: httpx.Response(200, content=content))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == ("RESPONSE_TOO_LARGE" if extra else None)
        assert len(calls) == 1 and len(calls[0].content) < MAX_REQUEST_BYTES
    finally:
        session.close()


@pytest.mark.parametrize("count", [24, 25, 26])
def test_lateral_canthus_keeps_all_photo_retakes(pictures, monkeypatch, count):
    data = lateral_canthus_candidate()
    front, profile = data["photos"]
    one_action = {"BROW", "GLABELLA"} if count == 24 else {"BROW"} if count == 25 else set()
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
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert report.status == "partial" and len(report.regions) == 14
        assert result.provenance.validator_version == "meijian.vision.validator.lateral-canthus.v2"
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


def candidate_with_observation_count(count):
    data = lateral_canthus_candidate()
    findings = data["observations"]
    used = {(obs["region_code"], obs["subregion"], obs["feature"]) for obs in findings}
    for photo in data["photos"]:
        view = photo["observed_view"]
        for code in ("B07", "B08", "C08"):
            part = photo["region_checks"][code]
            for subregion in part["visible_subregions"]:
                for feature, appearance in (("contour", "flat"), ("transition", "continuous"), ("shadow", "darker")):
                    key = (code, subregion, feature)
                    if key in used or not permitted_view(code, subregion, feature, view):
                        continue
                    rows = part["supported_features"]
                    support = next((row for row in rows if row["subregion"] == subregion), None)
                    if support is None:
                        support = dict(subregion=subregion, features=[])
                        rows.append(support)
                    if feature not in support["features"]:
                        support["features"].append(feature)
                    oid = f"cap-{len(findings)}"
                    findings.append(dict(observation_id=oid, region_code=code, subregion=subregion,
                        side="unknown", feature=feature, appearance=appearance, reference=None,
                        evidence=[dict(photo_id=photo["photo_id"], view=view, subregion=subregion)],
                        uncertainty_codes=["candidate_only"]))
                    data["regions"][code]["observation_ids"].append(oid)
                    used.add(key)
                    if len(findings) == count:
                        return data
    raise AssertionError("Insufficient distinct observations for the test")


@pytest.mark.parametrize("count", [24, 25])
def test_lateral_canthus_total_observation_budget(pictures, monkeypatch, count):
    data = candidate_with_observation_count(count)
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, handler=lambda _: envelope(data))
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
                "collection_constraint", "LateralCanthusPairedCandidate.observations")
            assert not session.project_guidance(result).items
        prompt = json.loads(calls[0].content)["messages"][0]["content"]
        schema_text, rules = prompt.split(" Schema: ", 1)[1].split("\n", 1)
        limit = json.loads(schema_text)["properties"]["observations"]["maxItems"]
        assert limit == 24 and f"十四部位合计最多 {limit} 条观察" in rules
        assert "同步核对各部位的 observation_ids" in rules
        assert "隐瞒证据冲突" in rules and "编造、隐藏或改写观察" not in rules
        assert result.provenance.prompt_version == "meijian.report.paired.lateral-canthus.prompt.v3"
    finally:
        session.close()


def test_lateral_canthus_retake_list_budgets():
    retake = dict(region_code=REGION, subregion=LINE, required_view="front", action_code="increase_detail")
    for retake_type, limit in [(LateralCanthusRetakes, 24), (LateralCanthusPhotoRetakes, 43)]:
        adapter = TypeAdapter(retake_type)
        assert len(adapter.validate_python([retake] * limit)) == limit
        with pytest.raises(ValidationError):
            adapter.validate_python([retake] * (limit + 1))


@pytest.mark.parametrize("action,error", [("cancel", "EXECUTION_CANCELLED"),
                                          ("expire", "AUTHORIZATION_EXPIRED")])
def test_lateral_canthus_stale_confirmation_never_sends(pictures, monkeypatch, action, error):
    now = [0]
    session, calls, _ = prepare(pictures, monkeypatch, lateral_canthus=True, clock=lambda: now[0])
    try:
        if action == "cancel":
            session.cancel()
        else:
            now[0] = 3600
        assert session.execute_once(session.challenge).error_code == error
        assert not calls
    finally:
        session.close()


def test_lateral_canthus_window_displays_bound_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), lateral_canthus=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path,
            handler=lambda _: envelope(lateral_canthus_candidate()))
        assert "十四部位" in window.disclosure.get("1.0", "end") and not calls
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "一处外眼角" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P01"}
    finally:
        window.close()
