"""Geometry acceptance is separate from valid HTTP, JSON and face candidates."""

from copy import deepcopy
from importlib import import_module
import io
import json

import httpx
from PIL import Image
import pytest

from test_probe_remote import config, fake_wire


ANSWER = {"schema_version": "meijian.probe.geometry.v1", "objects": [
    {"color": "red", "shape": "rectangle", "count": 1},
    {"color": "blue", "shape": "circle", "count": 1},
]}


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("geometry tests must not connect")
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)


def envelope(answer):
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": json.dumps(answer)}}]})


def no_face_candidate():
    from meijian_v2.vision_contract import CandidateData, SUBREGIONS
    retake = [dict(region_code="B08", subregion=None, required_view=None, action_code="single_person")]
    payload = dict(photos=[dict(photo_id="P01", face_count=0, face_assessability="no_face",
        observed_view="unknown", region_checks={r: dict(visibility="none", visible_subregions=[],
            supported_features=[], reason_codes=["no_face"]) for r in SUBREGIONS},
        reason_codes=["no_face"], retake_requirements=retake)], regions={r: dict(
            assessment="unassessable" if r == "B08" else "not_requested",
            conclusion="undetermined" if r == "B08" else "not_requested",
            observation_ids=[], evidence_photo_ids=[], limitations=["no_face"] if r == "B08" else [],
            retake_requirements=retake if r == "B08" else []) for r in SUBREGIONS}, observations=[])
    CandidateData.model_validate(payload)  # Prove this remains a valid facial contract.
    return payload


def run(monkeypatch, handler):
    remote, calls, options, closed = fake_wire(monkeypatch, handler)
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        result = session.execute()
        with pytest.raises(remote.ProviderError, match="^EXECUTION_USED$"):
            session.execute()
    assert len(calls) == len(closed) == 1
    return result, calls[0]


def test_blind_service_returning_valid_no_face_json_cannot_pass_geometry(monkeypatch):
    # The handler never reads the request or image, reproducing independent Review.
    result, request = run(monkeypatch, lambda ignored_request: envelope(no_face_candidate()))
    assert result.error_code == "MODEL_OUTPUT_INVALID"
    assert result.probe_status == "request_failed"
    assert result.compatibility == "unverified"


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_geometry_answer_passes_independent_of_row_order(monkeypatch, reverse):
    answer = deepcopy(ANSWER)
    if reverse:
        answer["objects"].reverse()
    result, request = run(monkeypatch, lambda ignored_request: envelope(answer))
    assert result.error_code is None
    assert result.probe_status == "visual_passed"


@pytest.mark.parametrize("mistake", ["color", "shape", "count", "missing", "extra", "empty", "swapped"])
def test_legal_json_with_incorrect_visual_answer_is_not_request_success(monkeypatch, mistake):
    answer = deepcopy(ANSWER)
    if mistake in {"color", "shape", "count"}:
        answer["objects"][0][mistake] = {"color": "green", "shape": "triangle", "count": 2}[mistake]
    elif mistake == "missing":
        answer["objects"].pop()
    elif mistake == "extra":
        answer["objects"].append({"color": "green", "shape": "triangle", "count": 1})
    elif mistake == "empty":
        answer["objects"] = []
    else:
        answer["objects"][0]["color"], answer["objects"][1]["color"] = "blue", "red"
    result, request = run(monkeypatch, lambda ignored_request: envelope(answer))
    assert result.error_code is None  # Legal protocol is distinct from recognition.
    assert result.probe_status == "visual_mismatch"


@pytest.mark.parametrize("invalid", ["bool", "float", "string", "zero", "negative", "missing",
                                    "extra", "duplicate_pair", "unknown_shape", "backend_status"])
def test_geometry_schema_is_strict_and_rejects_untrusted_backend_fields(monkeypatch, invalid):
    answer = deepcopy(ANSWER)
    if invalid in {"bool", "float", "string", "zero", "negative"}:
        answer["objects"][0]["count"] = {"bool": True, "float": 1.0, "string": "1",
                                           "zero": 0, "negative": -1}[invalid]
    elif invalid == "missing":
        del answer["objects"][0]["color"]
    elif invalid == "extra":
        answer["objects"][0]["description"] = "UNTRUSTED-MODEL-RAW"
    elif invalid == "duplicate_pair":
        answer["objects"].append({"color": "red", "shape": "rectangle", "count": 2})
    elif invalid == "unknown_shape":
        answer["objects"][0]["shape"] = "face"
    else:
        answer["status"] = "visual_passed"
    result, request = run(monkeypatch, lambda ignored_request: envelope(answer))
    assert result.error_code == "MODEL_OUTPUT_INVALID"
    assert result.probe_status == "request_failed"
    assert "UNTRUSTED-MODEL-RAW" not in repr(result)


@pytest.mark.parametrize("raw", ['{"objects":[],"objects":[]}', '```json\n{}\n```', '{"objects":NaN}'])
def test_probe_json_parser_does_not_accept_duplicates_wrappers_or_nonfinite_values(monkeypatch, raw):
    response = httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": raw}}]})
    result, request = run(monkeypatch, lambda ignored_request: response)
    assert result.probe_status == "request_failed" and result.error_code == "MODEL_OUTPUT_INVALID"


def test_http_failure_is_distinct_from_legal_wrong_answer(monkeypatch):
    result, request = run(monkeypatch, lambda ignored_request: httpx.Response(503, text="RAW-DO-NOT-RETAIN"))
    assert result.probe_status == "request_failed" and result.error_code == "PROVIDER_ERROR"
    assert "RAW-DO-NOT-RETAIN" not in repr(result)


def test_request_asks_for_geometry_without_revealing_ground_truth(monkeypatch):
    result, request = run(monkeypatch, lambda ignored_request: envelope(ANSWER))
    body = json.loads(request.content)
    system = body["messages"][0]["content"]
    text = body["messages"][1]["content"][0]["text"]
    assert "CandidateData" not in system and "nasal" not in system
    assert all(word in system.lower() for word in ("shape", "color", "count"))
    assert json.loads(text) == {"image_id": "P01"}
    assert "red rectangle" not in system.lower() and "blue circle" not in system.lower()
    assert "expected" not in text and "objects" not in text
    schema = import_module("meijian_v2.probe_geometry").GeometryResponse.model_json_schema()
    colors = schema["$defs"]["GeometryObject"]["properties"]["color"]["enum"]
    shapes = schema["$defs"]["GeometryObject"]["properties"]["shape"]["enum"]
    assert {"red", "blue", "green", "yellow"} <= set(colors)
    assert {"rectangle", "circle", "triangle", "square"} <= set(shapes)
    assert result.prompt_version == "meijian.geometry.prompt.v1"
    assert result.validator_version == "meijian.geometry.validator.v1"


def test_expected_counts_come_from_the_same_definition_as_rendering(monkeypatch):
    geometry = import_module("meijian_v2.probe_geometry")
    monkeypatch.setattr(geometry, "SCENE", geometry.SCENE + (
        geometry.Primitive("rectangle", "red", (32, 160, 136, 224)),))
    answer = deepcopy(ANSWER)
    answer["objects"][0]["count"] = 2
    result, request = run(monkeypatch, lambda ignored_request: envelope(answer))
    assert result.probe_status == "visual_passed"
    from meijian_v2.probe import synthetic_image
    with Image.open(io.BytesIO(synthetic_image())) as image:
        assert image.getpixel((64, 192)) == (255, 0, 0)


@pytest.mark.parametrize("correct", [False, True])
def test_cli_reports_visual_failure_separately_and_never_exits_success_on_mismatch(monkeypatch, capsys, correct):
    from meijian_v2 import probe
    answer = deepcopy(ANSWER)
    if not correct:
        answer["objects"][0]["count"] = 2
    monkeypatch.setattr(probe, "_mock_geometry_response", lambda: answer, raising=False)
    assert probe.main(["--mock"]) == (0 if correct else 1)
    output = capsys.readouterr().out
    assert ("Mock答案比对自检通过" if correct else "模型响应合法，但视觉识别错误") in output
    assert "实际模型未验证" in output
