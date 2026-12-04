"""C05 from the paired session using generated photos and one Mock response."""

from copy import deepcopy
import json
import tkinter as tk

import httpx
from PIL import Image
import pytest

from meijian_v2 import mentolabial_region
from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_provider import MAX_REQUEST_BYTES
from test_brow_tail_paired_report import brow_tail_candidate
from test_evidence_viewer import tk_runtime
from test_eye_shape_paired_report import eye_shape_candidate
from test_lateral_canthus_paired_report import candidate_with_observation_count
from test_mentolabial_paired_report import MISSING, mentolabial_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_tear_trough_paired_report import tear_trough_candidate
from test_under_eye_paired_report import under_eye_candidate
from test_vision_provider import envelope


REGION = "MOUTH_CORNER"
TARGET = "oral_commissure"


def corner_candidate(data=None):
    data = mentolabial_candidate() if data is None else data
    front, profile = data["photos"]
    front["region_checks"][REGION] = dict(visibility="complete", visible_subregions=[TARGET],
        supported_features=[dict(subregion=TARGET, features=["contour"])], reason_codes=[])
    profile["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(assessment="assessable", conclusion="candidate_observed",
        observation_ids=[TARGET], evidence_photo_ids=[])
    data["observations"].append(dict(observation_id=TARGET, region_code=REGION, subregion=TARGET,
        side="unknown", reference=None, feature="contour", appearance="visible",
        evidence=[dict(photo_id="P01", view="front", subregion=TARGET)], uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("case", ["observed", "swapped", "limited", "incomplete", "side_capability",
                                  "foreign_evidence", "side_label", "shape", "blocked", "empty", "v14"])
def test_c05_paired_session(pictures, monkeypatch, case):
    data = corner_candidate()
    front, profile = data["photos"]
    observation = data["observations"][-1]
    views = ("front", "left_profile")
    if case == "swapped":
        ids = {"P01": "P02", "P02": "P01"}
        for photo in data["photos"]:
            photo["photo_id"] = ids[photo["photo_id"]]
        data["photos"].reverse()
        for result in data["regions"].values():
            result["evidence_photo_ids"] = [ids[pid] for pid in result["evidence_photo_ids"]]
        for finding in data["observations"]:
            for evidence in finding["evidence"]:
                evidence["photo_id"] = ids[evidence["photo_id"]]
        views = views[::-1]
    elif case in {"limited", "incomplete", "empty"}:
        data["observations"].pop()
        data["regions"][REGION].update(observation_ids=[])
        if case == "limited":
            front["region_checks"][REGION].update(visibility="partial", supported_features=[], reason_codes=["occluded"])
            data["regions"][REGION].update(assessment="unassessable", conclusion="undetermined")
        elif case == "incomplete":
            data["regions"][REGION].update(assessment="partial", conclusion="undetermined")
        else:
            data["regions"][REGION].update(conclusion="no_candidate_returned", evidence_photo_ids=["P01"])
    elif case == "side_capability":
        profile["region_checks"][REGION] = deepcopy(front["region_checks"][REGION])
    elif case == "foreign_evidence":
        observation["evidence"][0]["subregion"] = "upper_vermilion"
    elif case == "side_label":
        observation["side"] = "left"
    elif case == "shape":
        observation["appearance"] = "rounded"
    elif case == "blocked":
        front["region_checks"][REGION]["reason_codes"] = ["occluded"]
        front["region_checks"][REGION]["supported_features"][0]["features"] = ["shadow"]

    session, calls, _ = prepare(pictures, monkeypatch, mouth_corner=case != "v14", mentolabial=case == "v14",
        views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1 and len(report.regions) == (20 if case == "v14" else 21)
        if case in {"observed", "swapped", "limited", "incomplete"}:
            assert result.error_code is None, report.full_text
            assert result._response.schema_version == "meijian.vision.v15"
            assert result.provenance.validator_version == "meijian.vision.validator.mouth-corner.v3"
            corner = report.regions[-1]
            assert corner.code == REGION
            assert "二十一部位" in json.loads(calls[0].content)["messages"][0]["content"]
            if case in {"observed", "swapped"}:
                photo_id = "P02" if case == "swapped" else "P01"
                assert corner.evidence_photo_ids == (photo_id,)
                assert "口角" in corner.observations[0].text
                session.evidence_image(result, region_code=REGION, observation_id=TARGET, photo_id=photo_id).close()
            elif case == "limited":
                assert (corner.assessment, corner.conclusion) == ("unassessable", "undetermined")
                assert "occluded" in corner.limitations
                assert any(i.basis.region_code == REGION and i.basis.action_code == "remove_occlusion"
                           for i in session.project_guidance(result).items)
            else:
                assert corner.limitations == ("assessment_incomplete",)
        else:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            if case == "blocked":
                assert "photo_mouth_corner_capability_blocked" in report.full_text
            if case == "empty":
                assert "mouth_corner_explicit_empty" in report.full_text
    finally:
        session.close()


@pytest.mark.parametrize("reason", sorted(mentolabial_region.CAPABILITY_BLOCKERS))
@pytest.mark.parametrize("claim", ["observation", "pending", "empty", "wrong_view", "cross_owner", "joint"])
def test_c05_withdrawal_preserves_other_results_and_rejects_unrelated_errors(pictures, monkeypatch, reason, claim):
    data = corner_candidate()
    front, profile = data["photos"]
    part = front["region_checks"][REGION]
    part.update(visibility="partial", reason_codes=[reason])
    result = data["regions"][REGION]
    if claim in {"pending", "empty"}:
        data["observations"].pop()
        result.update(observation_ids=[])
        if claim == "pending":
            result.update(assessment="partial", conclusion="undetermined")
        else:
            result.update(conclusion="no_candidate_returned", evidence_photo_ids=["P01"])
    elif claim == "wrong_view":
        data["observations"][-1]["evidence"][0]["view"] = "left_profile"
    elif claim == "cross_owner":
        data["regions"]["B07"]["observation_ids"].append(TARGET)
    elif claim == "joint":
        profile["region_checks"][mentolabial_region.REGION]["reason_codes"] = ["low_detail"]
        profile["region_checks"]["VERMILION"] = deepcopy(front["region_checks"]["VERMILION"])

    session, calls, _ = prepare(pictures, monkeypatch, mouth_corner=True, handler=lambda _: envelope(data))
    try:
        execution = session.execute_once(session.challenge)
        assert len(calls) == 1
        if claim in {"empty", "wrong_view", "cross_owner"}:
            assert execution.error_code == "MODEL_OUTPUT_INVALID"
            return
        report = session.project(execution)
        assert execution.error_code is None, report.full_text
        assert len(report.regions) == 21 and any(r.observations for r in report.regions[:-2])
        corner = report.regions[-1]
        assert (corner.assessment, corner.conclusion) == ("unassessable", "undetermined")
        assert not corner.observations and not corner.evidence_photo_ids
        check = execution._response.photos[0].region_checks[REGION]
        assert check.reason_codes == [reason] and not check.supported_features
        if claim == "joint":
            assert report.regions[-2].conclusion == "undetermined"
            assert next(r for r in report.regions if r.code == "VERMILION").evidence_photo_ids == ("P01",)
    finally:
        session.close()


@pytest.mark.parametrize("case", ["multiface", "independent", "conflicting_views", "conflict_with_occlusion"])
def test_c05_withdrawal_checks_pair_scope_and_keeps_independent_evidence(pictures, monkeypatch, case):
    data = corner_candidate()
    front, other = data["photos"]
    capability = front["region_checks"][REGION]
    observation = data["observations"][-1]
    result = data["regions"][REGION].copy()
    for photo in data["photos"]:
        photo["region_checks"] = {code: deepcopy(MISSING) for code in data["regions"]}
    for part in data["regions"].values():
        part.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    data["observations"] = [observation]
    data["regions"][REGION] = result
    reasons = {
        "conflicting_views": ["conflicting_views"],
        "conflict_with_occlusion": ["conflicting_views", "occluded"],
    }.get(case, ["occluded"])
    front["region_checks"][REGION] = dict(capability, reason_codes=reasons)
    other["observed_view"] = "front"
    if case == "multiface":
        other.update(face_count=2, face_assessability="multiple_faces")
    else:
        other["region_checks"][REGION] = capability
        observation["evidence"][0]["photo_id"] = "P02"
    session, calls, _ = prepare(pictures, monkeypatch, mouth_corner=True, views=("front", "front"),
        handler=lambda _: envelope(data))
    try:
        execution = session.execute_once(session.challenge)
        assert len(calls) == 1
        if case != "independent":
            assert execution.error_code == "MODEL_OUTPUT_INVALID"
        else:
            report = session.project(execution)
            assert execution.error_code is None, report.full_text
            assert report.regions[-1].evidence_photo_ids == ("P02",)
            assert not execution._response.photos[0].region_checks[REGION].supported_features
    finally:
        session.close()


def test_c05_rejects_v14_confirmation_without_sending(pictures, monkeypatch):
    older, older_calls, _ = prepare(pictures, monkeypatch, mentolabial=True)
    try:
        later, later_calls, _ = prepare(pictures, monkeypatch, mouth_corner=True)
        try:
            assert later.execute_once(older.challenge).error_code == "REMOTE_NOT_AUTHORIZED"
            assert not older_calls and not later_calls
        finally:
            later.close()
    finally:
        older.close()


@pytest.mark.parametrize("case", ["front_unknown", "side_unknown", "side_conflict", "front_conflict", "invalid_pair"])
def test_v15_philtrum_pending_uses_only_applicable_direction_restrictions(pictures, monkeypatch, case):
    data = corner_candidate()
    front, side = data["photos"]
    region = "PHILTRUM"
    data["regions"][region]["assessment"] = "partial"
    if case == "invalid_pair":
        data["regions"][region]["conclusion"] = "no_candidate_returned"
    else:
        photo = front if case.startswith("front") else side
        photo["reason_codes"] = ["orientation_unknown" if case.endswith("unknown") else "view_conflict"]
    session, calls, _ = prepare(pictures, monkeypatch, mouth_corner=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert len(calls) == 1
        if case in {"front_conflict", "invalid_pair"}:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
        else:
            report = session.project(result)
            assert result.error_code is None, report.full_text
            nose = next(r for r in report.regions if r.code == region)
            assert nose.assessment == "partial" and nose.limitations == ("assessment_incomplete",)
            assert nose.evidence_photo_ids == ("P01",) and not nose.retake_requirements
    finally:
        session.close()


def test_c05_fixed_1280_and_413_requires_fresh_confirmation(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), mouth_corner=True)
    try:
        paths, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: (
            httpx.Response(413, text="PRIVATE-GATEWAY-DETAIL") if len(calls) == 1
            else envelope(corner_candidate())))
        with Image.effect_noise((1800, 1500), 80) as sample:
            sample.save(paths[0], format="PNG")
        window.prepare()
        old = window._session
        assert not hasattr(window, "pair_image_size")
        assert max(old.metadata[0].output_size) == 1280
        assert old.metadata[1].output_size == (400, 300)
        assert old.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        original_bytes, original_challenge = old.request_bytes, old.challenge
        send(window)
        finish(window)
        detail = window.details.get("1.0", "end")
        assert "HTTP 状态：413" in detail and f"{original_bytes:,} 字节" in detail
        assert "1280" in detail and "PRIVATE-GATEWAY-DETAIL" not in detail
        assert len(calls) == 1
        assert len(calls[0].content) == original_bytes

        window.prepare()
        current = window._session
        assert current.challenge != original_challenge and len(calls) == 1
        assert current.request_bytes == original_bytes and max(current.metadata[0].output_size) == 1280
        assert current.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        window.challenge_entry.insert(0, original_challenge)
        window.send()
        finish(window)
        assert len(calls) == 1 and window._result.error_code == "REMOTE_NOT_AUTHORIZED"
        window.prepare()
        send(window)
        finish(window)
        assert len(calls) == 2 and window._report_view.status == "partial"
    finally:
        window.close()


@pytest.mark.parametrize("count", [24, 25])
def test_c05_total_observation_budget(pictures, monkeypatch, count):
    draft = candidate_with_observation_count(18)
    draft = eye_shape_candidate(brow_tail_candidate(under_eye_candidate(draft)))
    data = corner_candidate(mentolabial_candidate(tear_trough_candidate(draft)))
    if count == 24:
        data["observations"] = [o for o in data["observations"] if o["region_code"] != "MENTOLABIAL_TRANSITION"]
        data["regions"]["MENTOLABIAL_TRANSITION"].update(
            assessment="partial", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    session, calls, _ = prepare(pictures, monkeypatch, mouth_corner=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1 and len(calls[0].content) < MAX_REQUEST_BYTES
        request = json.loads(calls[0].content)
        schema, rules = request["messages"][0]["content"].split(" Schema: ", 1)[1].split("\n", 1)
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == 24
        assert "二十一部位合计最多 24 条观察" in rules
        if count == 24:
            assert result.error_code is None, report.full_text
            assert sum(len(region.observations) for region in report.regions) == count
        else:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
    finally:
        session.close()


def test_c05_window_shows_front_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), mouth_corner=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(corner_candidate()))
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "交会轮廓可辨" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P01"}
        window._report_section.set("口角形态")
        window._report_section.event_generate("<<ComboboxSelected>>")
        window.root.update()
        assert window._notebook.tab("current", "text") == "口角形态"
    finally:
        window.close()
