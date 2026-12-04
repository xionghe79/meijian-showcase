import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from meijian_v2.vision_contract import AnalysisRequest, CandidateData, BackendContext, VisionResponse
from meijian_v2.vision_validation import ContractValidationError, validate_candidate, validate_response


def test_strict_models_accept_synthetic_positive(request_data, draft):
    assert AnalysisRequest.model_validate(request_data).requested_regions == ["B08"]
    assert CandidateData.model_validate(draft).observations[0].appearance == "rounded"


@pytest.mark.parametrize("value", [True, False, "1", 1.0, -1, 21])
def test_face_count_rejects_wrong_types_and_range(draft, value):
    draft["photos"][0]["face_count"] = value
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)


@pytest.mark.parametrize("field,value", [("processing_consent", 1), ("adult_confirmed", "true"),
                                        ("same_person_same_session", None)])
def test_declarations_are_strict_booleans(request_data, field, value):
    request_data["declarations"][field] = value
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate(request_data)


@pytest.mark.parametrize("field", ["photos", "regions", "observations"])
def test_required_candidate_fields(draft, field):
    del draft[field]
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)


@pytest.mark.parametrize("field", ["status", "authorization", "provenance", "schema_version",
                                   "diagnosis", "treatment", "dose", "bbox", "landmarks"])
def test_model_cannot_supply_backend_or_medical_fields(draft, field):
    draft[field] = "SECRET_PAYLOAD"
    with pytest.raises(ValidationError) as err:
        CandidateData.model_validate(draft)
    assert "SECRET_PAYLOAD" not in str(err.value)
    assert "SECRET_PAYLOAD" not in repr(err.value.errors())


@pytest.mark.parametrize("field", ["bbox", "landmarks", "severity", "diagnosis", "dose", "description"])
def test_observation_extra_fields_rejected(draft, field):
    draft["observations"][0][field] = "SECRET_PAYLOAD"
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)


@pytest.mark.parametrize("patch", [dict(subregion="unknown"), dict(feature="bone_loss"),
                                  dict(appearance="disease"), dict(region_code="A01"),
                                  dict(feature="shadow", appearance="rounded")])
def test_unknown_or_incompatible_vocabulary(draft, patch):
    draft["observations"][0].update(patch)
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)


def test_backend_photo_set_id_cannot_be_client_supplied(context):
    data = context.model_dump()
    data["photo_set_id"] = "reuse-old-set"
    with pytest.raises(ValidationError):
        BackendContext.model_validate(data)
    assert BackendContext.model_validate(context.model_dump()).photo_set_id != context.photo_set_id


def test_request_rejects_photo_set_id(request_data):
    request_data["photo_set_id"] = "reuse-old-set"
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate(request_data)


def test_safe_errors_hide_unknown_field_names_values_and_input(draft, context, caplog, capsys):
    secret = "sk-SYNTHETIC-not-a-real-key"
    draft[secret] = {"image": "data:image/jpeg;base64,SYNTHETIC"}
    with pytest.raises(ContractValidationError) as err:
        validate_candidate(draft, context)
    assert err.value.__context__ is None
    assert secret not in str(err.value) + repr(err.value)
    assert not caplog.text and not capsys.readouterr().out
    with pytest.raises(ValidationError) as direct:
        CandidateData.model_validate_json(json.dumps(draft))
    assert secret not in str(direct.value) + repr(direct.value.errors()) + direct.value.json()


def test_existing_synthetic_response_is_executable_contract():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "contracts/vision-response-v1.example.json").read_text(encoding="utf-8"))
    request = AnalysisRequest.model_validate(dict(schema_version="meijian.vision.v1", requested_regions=["B04", "B07", "B08", "C08"],
        photos=[dict(photo_id="P01", declared_view="unknown", declared_mirror="unknown")],
        declarations={}))
    result = validate_response(data, request)
    assert isinstance(result, VisionResponse)
    assert result.status == "needs_input"
    assert result.model_dump(mode="json") == data

@pytest.mark.parametrize("case", ["malformed_json", "nested_secret", "constructor"])
def test_direct_pydantic_errors_are_redacted(draft, case):
    from meijian_v2.vision_contract import CandidateData
    secret = "SECRET-STRUCTURE-PAYLOAD"
    with pytest.raises(ValidationError) as err:
        if case == "malformed_json":
            CandidateData.model_validate_json('{"secret":"' + secret)
        elif case == "nested_secret":
            draft["observations"][0]["evidence"][0][secret] = secret
            CandidateData.model_validate(draft)
        else:
            CandidateData(**{secret: secret})
    assert secret not in str(err.value) + repr(err.value.errors()) + err.value.json()
    assert err.value.__context__ is None


def test_nested_constructed_instances_do_not_bypass_types(draft):
    from meijian_v2.vision_contract import CandidateData, CandidatePhoto
    p = CandidatePhoto.model_construct(**{**draft["photos"][0], "face_count": True})
    draft["photos"] = [p]
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)


def test_duplicate_retake_requirements_are_rejected(draft):
    draft["regions"]["B08"]["retake_requirements"] *= 2
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)


def test_photo_capabilities_cannot_claim_unknown_subregion_feature_pair(draft):
    draft["photos"][0]["region_checks"]["B08"]["supported_features"][0]["features"] = ["relative_projection"]
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)


@pytest.mark.parametrize("schema", [None, "meijian.vision.v0"])
def test_request_schema_is_required_and_fixed(request_data, schema):
    request_data.pop("schema_version", None)
    if schema is not None:
        request_data["schema_version"] = schema
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate(request_data)


def test_response_boolean_does_not_accept_integer(draft, context):
    data = validate_candidate(draft, context).model_dump(mode="json")
    data["remote_api_called"] = 1
    with pytest.raises(ContractValidationError):
        validate_response(data, context.request)



@pytest.mark.parametrize("invalid", ["missing_time", "naive_time", "wrong_purpose"])
def test_authorization_requires_scope_and_aware_confirmation_time(context, invalid):
    from datetime import datetime, timezone
    from meijian_v2.vision_contract import AuthorizationBinding
    values = dict(request_id=context.request_id, photo_set_id=context.photo_set_id,
        provider_config_id=context.provider_config_id, purpose="local_visual_experiment",
        confirmed_at=datetime(2026, 11, 6, tzinfo=timezone.utc),
        processing_approved=True, transfer_approved=True)
    if invalid == "missing_time":
        del values["confirmed_at"]
    elif invalid == "naive_time":
        values["confirmed_at"] = datetime(2026, 11, 6)
    else:
        values["purpose"] = "advertising"
    with pytest.raises(ValidationError):
        AuthorizationBinding.model_validate(values)
