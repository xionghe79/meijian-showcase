"""Bounded, whitelist-only diagnostics; synthetic candidates and fake wire only."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import socket

import httpx
from pydantic import ValidationError
import pytest

from meijian_v2 import face_remote as remote, vision_contract as contract
from test_face_pilot import cartoon, candidate
from test_face_remote_security import signed_fake
from test_vision_provider import envelope


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("diagnostic tests cannot use network or real config")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(remote, "load_local_config", forbidden)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "synthetic-diagnostic.png"
    path.write_bytes(cartoon())
    return path


def corrupt(draft, kind):
    value = deepcopy(candidate(draft))
    p, obs = value["photos"][0], value["observations"][0]
    if kind == "missing":
        del p["face_count"]
    elif kind == "missing_root":
        del value["observations"]
    elif kind == "extra":
        obs[r"D:\SYNTHETIC-SECRET\private.jpg"] = "data:image/png;base64,SYNTHETIC-SECRET"
    elif kind == "extra_root":
        value["SYNTHETIC-SECRET"] = "SYNTHETIC-SECRET"
    elif kind == "bool_int":
        p["face_count"] = True
    elif kind == "string_int":
        p["face_count"] = "SYNTHETIC-SECRET"
    elif kind == "list_type":
        obs["evidence"] = {}
    elif kind == "enum":
        obs["appearance"] = "SYNTHETIC-SECRET"
    elif kind == "dict_enum":
        p["region_checks"]["SYNTHETIC-SECRET"] = p["region_checks"]["B08"]
    elif kind == "range":
        p["face_count"] = 21
    elif kind == "pattern":
        obs["observation_id"] = r"D:\SYNTHETIC-SECRET\private.jpg"
    elif kind == "list_min":
        value["photos"] = []
    elif kind == "list_max":
        value["observations"] *= 25
    elif kind == "evidence_min":
        obs["evidence"] = []
    elif kind == "duplicate_list":
        obs["uncertainty_codes"] *= 2
    elif kind == "duplicate_id":
        other = deepcopy(obs)
        other["appearance"] = "angular"
        value["observations"].append(other)
    elif kind == "duplicate_semantic":
        other = deepcopy(obs)
        other["observation_id"] = "O2"
        value["observations"].append(other)
    elif kind == "face_relation":
        p["face_assessability"] = "no_face"
    elif kind == "region_relation":
        value["regions"]["B08"]["conclusion"] = "undetermined"
    elif kind == "attribute_relation":
        obs["appearance"] = "darker"
    elif kind == "evidence_relation":
        obs["evidence"][0]["subregion"] = "chin"
    elif kind == "missing_region":
        del value["regions"]["C08"]
    elif kind == "capability_enum":
        p["region_checks"]["B08"]["supported_features"][0]["features"] = ["SYNTHETIC-SECRET"]
    elif kind == "visibility_enum":
        p["region_checks"]["B08"]["visibility"] = "SYNTHETIC-SECRET"
    elif kind == "retake_relation":
        value["regions"]["C08"]["retake_requirements"][0]["subregion"] = "nasal_tip"
    elif kind == "evidence_enum":
        obs["evidence"][0]["view"] = "SYNTHETIC-SECRET"
    else:
        raise AssertionError("unknown synthetic case")
    return value


CASES = [
    ("missing", "missing_field", "CandidatePhoto.face_count"),
    ("missing_root", "missing_field", "CandidateData.observations"),
    ("extra", "extra_field", "Observation"),
    ("extra_root", "extra_field", "CandidateData"),
    ("bool_int", "type_error", "CandidatePhoto.face_count"),
    ("string_int", "type_error", "CandidatePhoto.face_count"),
    ("list_type", "type_error", "Observation.evidence"),
    ("enum", "invalid_enum", "Observation.appearance"),
    ("dict_enum", "invalid_enum", "CandidatePhoto.region_checks"),
    ("range", "value_constraint", "CandidatePhoto.face_count"),
    ("pattern", "value_constraint", "Observation.observation_id"),
    ("list_min", "collection_constraint", "CandidateData.photos"),
    ("list_max", "collection_constraint", "CandidateData.observations"),
    ("evidence_min", "collection_constraint", "Observation.evidence"),
    ("duplicate_list", "collection_constraint", "Observation"),
    ("duplicate_id", "collection_constraint", "CandidateData"),
    ("duplicate_semantic", "collection_constraint", "CandidateData"),
    ("face_relation", "internal_relation", "CandidatePhoto"),
    ("region_relation", "internal_relation", "RegionResult"),
    ("attribute_relation", "internal_relation", "Observation"),
    ("evidence_relation", "internal_relation", "Observation"),
    ("missing_region", "internal_relation", "CandidateData"),
    ("capability_enum", "invalid_enum", "SupportedFeatures.features"),
    ("visibility_enum", "invalid_enum", "RegionCheck.visibility"),
    ("retake_relation", "internal_relation", "RetakeRequirement"),
    ("evidence_enum", "invalid_enum", "Evidence.view"),
]


@pytest.mark.parametrize("kind,category,location", CASES)
def test_fixed_diagnostic_preserves_rejection_and_redaction(
        photo, monkeypatch, draft, caplog, capsys, kind, category, location):
    value = corrupt(draft, kind)
    # Independently assert the canonical contract still refuses the same data.
    with pytest.raises(ValidationError) as caught:
        contract.CandidateData.model_validate(value)
    old_error = str(caught.value) + caught.value.json() + repr(caught.value.errors())
    assert "SYNTHETIC-SECRET" not in old_error
    session, calls = signed_fake(photo, monkeypatch, lambda req: envelope(value))
    with session:
        report = session.execute()
    assert report.error_code == "MODEL_OUTPUT_INVALID" and report.failure_phase == "candidate_contract"
    detail = getattr(report, "contract_diagnostic", None)
    assert detail is not None
    assert (detail.category, detail.location) == (category, location)
    assert len(calls) == 1 and not session._photos.is_open
    assert not report.regions["B08"]["observations"]
    text = remote.format_summary(report)
    assert category in text and location in text
    output = capsys.readouterr()
    exposed = repr(report) + repr(detail) + text + caplog.text + output.out + output.err
    for forbidden in ("SYNTHETIC-SECRET", "data:image", "input_value", str(photo),
                      session._adapter.config.api_key.get_secret_value()):
        assert forbidden not in exposed


@pytest.mark.parametrize("kind", ["success", "json", "cancel"])
def test_diagnostic_is_absent_for_success_non_candidate_failure_and_cancel(photo, monkeypatch, draft, kind):
    value = candidate(draft)
    def handler(req):
        if kind == "cancel":
            session.cancel()
            return envelope(corrupt(draft, "missing"))
        if kind == "json":
            return httpx.Response(200, content=b"bad-json")
        return envelope(value)
    session, calls = signed_fake(photo, monkeypatch, handler)
    with session:
        report = session.execute()
    assert getattr(report, "contract_diagnostic", None) is None
    assert "候选契约诊断" not in remote.format_summary(report)
    assert report.error_code == {"success": None,
        "json": "MODEL_OUTPUT_INVALID", "cancel": "EXECUTION_CANCELLED"}[kind]
    assert len(calls) == 1


def test_whitelisted_diagnostics_do_not_change_public_pydantic_errors(draft):
    from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic
    for kind in ("extra", "enum", "face_relation", "duplicate_list"):
        value = corrupt(draft, kind)
        with collect_candidate_diagnostic() as state:
            with pytest.raises(ValidationError) as caught:
                contract.CandidateData.model_validate_json(json.dumps(value))
        assert state.detail is not None
        errors = caught.value.errors()
        assert len(errors) == 1 and errors[0]["loc"] == () and errors[0]["input"] is None
        assert "SYNTHETIC-SECRET" not in caught.value.json() + str(caught.value)


def test_collector_is_scoped_thread_local_and_retains_only_fixed_strings(draft):
    from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic
    def run(case):
        with collect_candidate_diagnostic() as state:
            with pytest.raises(ValidationError):
                contract.CandidateData.model_validate(corrupt(draft, case))
        return state.detail
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(run, ["extra", "bool_int"])
    assert (first.category, second.category) == ("extra_field", "type_error")
    with collect_candidate_diagnostic() as state:
        contract.CandidateData.model_validate(candidate(draft))
    assert state.detail is None


def test_candidate_and_response_json_schemas_only_extend_the_approved_reason():
    # Keep the 03209b5 freeze after removing only the explicitly approved enum extension.
    schemas = [contract.CandidateData.model_json_schema(), contract.VisionResponse.model_json_schema()]
    for schema, photo in zip(schemas, ('CandidatePhoto', 'PhotoCheck')):
        for model, field in ((photo, 'reason_codes'), ('RegionCheck', 'reason_codes'), ('RegionResult', 'limitations')):
            reasons = schema['$defs'][model]['properties'][field]['items']['enum']
            assert reasons[-1] == 'assessment_incomplete'
            reasons.pop()
    digest = hashlib.sha256(json.dumps(schemas, sort_keys=True).encode()).hexdigest()
    assert digest == "ca5b6f9087b2a8e29f5c868c57ed26417c1efcfb2316de242ec24dc55776ff11"


def test_unknown_error_metadata_falls_back_without_copying_title_context_or_key():
    from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic, capture_validation_error
    error = ValidationError.from_exception_data("SYNTHETIC-SECRET", [{
        "type": "assertion_error", "loc": ("SYNTHETIC-SECRET",), "input": "SYNTHETIC-SECRET",
        "ctx": {"error": ValueError("SYNTHETIC-SECRET")}}])
    with collect_candidate_diagnostic() as state:
        capture_validation_error(contract.CandidatePhoto, error)
    assert state.detail.category == "contract_invalid"
    assert state.detail.location == "CandidatePhoto"
    assert "SYNTHETIC-SECRET" not in repr(state)


@pytest.mark.parametrize("key", ["contract_diagnostic", "D:\\PRIVATE\\photo.jpg", "\x1b[31mSECRET", "照片路径"])
def test_generated_diagnostic_fields_and_arbitrary_keys_never_echo(photo, monkeypatch, draft, key):
    value = candidate(draft)
    value[key] = {"category": "SYNTHETIC-SECRET", "location": "SYNTHETIC-SECRET"}
    session, calls = signed_fake(photo, monkeypatch, lambda req: envelope(value))
    with session:
        report = session.execute()
    assert report.error_code == "MODEL_OUTPUT_INVALID"
    assert report.contract_diagnostic.category == "extra_field"
    assert report.contract_diagnostic.location == "CandidateData"
    text = remote.format_summary(report) + repr(report.contract_diagnostic)
    assert key not in text and "SYNTHETIC-SECRET" not in text
    assert len(calls) == 1
