"""C03 paired-report contract smoke cases using synthetic evidence."""

from copy import deepcopy
import json
import tkinter as tk

import pytest
from pydantic import TypeAdapter, ValidationError

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.vision_contract import PerioralLinesPhotoRetakes, PerioralLinesRetakes
from meijian_v2.vision_provider import MAX_RESPONSE_BYTES
from test_brow_tail_paired_report import brow_tail_candidate
from test_evidence_viewer import tk_runtime
from test_eye_shape_paired_report import eye_shape_candidate
from test_lateral_canthus_paired_report import candidate_with_observation_count
from test_mentolabial_paired_report import MISSING, mentolabial_candidate
from test_mouth_corner_paired_report import corner_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_tear_trough_paired_report import tear_trough_candidate
from test_under_eye_paired_report import under_eye_candidate
from test_vision_provider import envelope


REGION = "PERIORAL_LINES"
TARGET = "upper_perioral_skin"


def lines_candidate(data=None, *, include_c07=False):
    data = corner_candidate() if data is None else data
    if not include_c07:
        fold = "MENTOLABIAL_TRANSITION"
        data["observations"] = [finding for finding in data["observations"] if finding["region_code"] != fold]
        data["regions"][fold].update(
            assessment="partial", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
    front, profile = data["photos"]
    front["region_checks"][REGION] = dict(visibility="complete", visible_subregions=[TARGET],
        supported_features=[dict(subregion=TARGET, features=["crease"])], reason_codes=[])
    profile["region_checks"][REGION] = deepcopy(MISSING)
    data["regions"][REGION] = dict(assessment="assessable", conclusion="candidate_observed",
        observation_ids=[TARGET], evidence_photo_ids=[])
    data["observations"].append(dict(observation_id=TARGET, region_code=REGION, subregion=TARGET,
        side="unknown", reference=None, feature="crease", appearance="visible",
        evidence=[dict(photo_id="P01", view="front", subregion=TARGET)], uncertainty_codes=["candidate_only"]))
    return data


@pytest.mark.parametrize("case", ["observed", "swapped", "limited", "incomplete", "side_capability",
                                  "foreign_evidence", "side_label", "shape", "blocked", "withdrawn", "empty",
                                  "cross_owner", "multiface", "v15"])
def test_c03_paired_session(pictures, monkeypatch, case):
    data = lines_candidate()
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
        observation["evidence"][0]["subregion"] = "nasolabial_fold_segment"
    elif case == "side_label":
        observation["side"] = "left"
    elif case == "shape":
        observation["appearance"] = "rounded"
    elif case == "blocked":
        front["region_checks"][REGION]["reason_codes"] = ["occluded"]
        front["region_checks"][REGION]["supported_features"][0]["features"] = ["shadow"]
    elif case in {"withdrawn", "cross_owner", "multiface"}:
        front["region_checks"][REGION]["reason_codes"] = ["occluded"]
        if case == "cross_owner":
            data["regions"]["MOUTH_CORNER"]["observation_ids"].append(TARGET)
        elif case == "multiface":
            profile.update(face_count=2, face_assessability="multiple_faces")
            profile["region_checks"] = {code: deepcopy(MISSING) for code in data["regions"]}

    session, calls, _ = prepare(pictures, monkeypatch, perioral_lines=case != "v15", mouth_corner=case == "v15",
        views=views, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1 and len(report.regions) == (21 if case == "v15" else 22)
        if case in {"observed", "swapped", "limited", "incomplete", "withdrawn"}:
            assert result.error_code is None, report.full_text
            assert result._response.schema_version == "meijian.vision.v16"
            assert result.provenance.validator_version == "meijian.vision.validator.perioral-lines.v2"
            corner = report.regions[-1]
            assert corner.code == REGION
            assert "二十二部位" in json.loads(calls[0].content)["messages"][0]["content"]
            if case in {"observed", "swapped"}:
                photo_id = "P02" if case == "swapped" else "P01"
                assert corner.evidence_photo_ids == (photo_id,)
                assert corner.observations[0].subregion == TARGET
                assert sum(len(r.observations) for r in report.regions) == 24
                session.evidence_image(result, region_code=REGION, observation_id=TARGET, photo_id=photo_id).close()
            elif case in {"limited", "withdrawn"}:
                assert (corner.assessment, corner.conclusion) == ("unassessable", "undetermined")
                assert "occluded" in corner.limitations
                assert not corner.observations and not corner.evidence_photo_ids
                assert any(i.basis.region_code == REGION and i.basis.action_code == "remove_occlusion"
                           for i in session.project_guidance(result).items)
            else:
                assert corner.limitations == ("assessment_incomplete",)
        else:
            assert result.error_code == "MODEL_OUTPUT_INVALID"
            if case == "blocked":
                assert "photo_perioral_lines_capability_blocked" in report.full_text
            if case == "empty":
                assert "perioral_lines_explicit_empty" in report.full_text
    finally:
        session.close()


@pytest.mark.parametrize("count,case", [(25, "valid"), (26, "valid"), (32, "valid"), (33, "overflow"),
                                       (26, "unknown_photo"), (25, "v15")])
def test_c03_budget_accepts_complete_candidates_up_to_32(pictures, monkeypatch, count, case):
    draft = candidate_with_observation_count(max(18, count - 8))
    draft = eye_shape_candidate(brow_tail_candidate(under_eye_candidate(draft)))
    draft = corner_candidate(mentolabial_candidate(tear_trough_candidate(draft)))
    if case != "v15":
        draft = lines_candidate(draft, include_c07=count != 25)
    assert len(draft["observations"]) == count
    if case == "unknown_photo":
        draft["observations"][-1]["evidence"][0]["photo_id"] = "P99"
    mock_response = envelope(draft)
    assert len(mock_response.content) < MAX_RESPONSE_BYTES
    session, calls, _ = prepare(pictures, monkeypatch, perioral_lines=case != "v15", mouth_corner=case == "v15",
        handler=lambda _: mock_response)
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        if case == "valid":
            assert result.error_code is None, report.full_text
            assert sum(len(r.observations) for r in report.regions) == count
            assert result.provenance.prompt_version == "meijian.report.paired.perioral-lines.prompt.v2"
        elif case in {"overflow", "v15"}:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
            candidate = "MouthCorner" if case == "v15" else "PerioralLines"
            assert result.contract_diagnostic.location == candidate + "PairedCandidate.observations"
        else:
            assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_graph")
            assert result.contract_diagnostic.location == "evidence_photo"
        request = json.loads(calls[0].content)
        schema, rules = request["messages"][0]["content"].split(" Schema: ", 1)[1].split("\n", 1)
        assert json.loads(schema)["properties"]["observations"]["maxItems"] == (24 if case == "v15" else 32)
        if case != "v15":
            assert "二十二部位合计最多 32 条观察" in rules and "合计最多 24 条观察" not in rules
        assert request["max_tokens"] == 8192
    finally:
        session.close()


def test_c03_window_uses_fixed_size_and_displays_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), perioral_lines=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(lines_candidate()))
        assert window._session.metadata[0].preprocess_version == "meijian.media.v1.max_edge_1280"
        assert window.reduce_images is None
        send(window)
        finish(window)
        assert len(calls) == 1
        assert "一段短折线" in window.outputs[REGION].get("1.0", "end")
        assert set(window.evidence_buttons[REGION]) == {"P01"}
    finally:
        window.close()


def test_c03_rejects_v15_confirmation_without_sending(pictures, monkeypatch):
    earlier, earlier_calls, _ = prepare(pictures, monkeypatch, mouth_corner=True)
    try:
        session, calls, _ = prepare(pictures, monkeypatch, perioral_lines=True)
        try:
            assert session.execute_once(earlier.challenge).error_code == "REMOTE_NOT_AUTHORIZED"
            assert not earlier_calls and not calls
        finally:
            session.close()
    finally:
        earlier.close()


def test_c03_retake_limits():
    item = dict(region_code=REGION, subregion=TARGET, required_view="front", action_code="add_view")
    for annotation, cap in ((PerioralLinesPhotoRetakes, 67), (PerioralLinesRetakes, 24)):
        adapter = TypeAdapter(annotation)
        assert len(adapter.validate_python([item] * cap)) == cap
        with pytest.raises(ValidationError):
            adapter.validate_python([item] * (cap + 1))


def test_c03_preserves_photo_scoped_retake_plan(pictures, monkeypatch):
    data = lines_candidate()
    front, profile = data["photos"]
    for code, result in data["regions"].items():
        if code == "JAWLINE":
            continue
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[], evidence_photo_ids=[])
        front["region_checks"][code] = dict(MISSING, reason_codes=["occluded", "low_detail"])
        profile["region_checks"][code] = deepcopy(MISSING)
    data["observations"] = [o for o in data["observations"] if o["region_code"] == "JAWLINE"]
    session, calls, _ = prepare(pictures, monkeypatch, perioral_lines=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        front, profile = report.photos
        assert 0 < len(front.retake_requirements) <= 67
        assert {item.action_code for item in front.retake_requirements if item.region_code == REGION} == {
            "remove_occlusion", "increase_detail"}
        assert not any(item.region_code == REGION for item in profile.retake_requirements)
        assert len(calls) == 1
    finally:
        session.close()
