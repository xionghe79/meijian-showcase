from copy import deepcopy

import pytest

from conftest import add_observation, add_profile, empty_region, make_complete, observation
from meijian_v2.vision_contract import AuthorizationBinding
from meijian_v2.vision_validation import (
    ContractValidationError, validate_authorization, validate_candidate, validate_response,
)


def rejected(draft, context):
    with pytest.raises(ContractValidationError):
        validate_candidate(draft, context)


def test_partial_candidate_and_input_not_mutated(draft, context):
    original = deepcopy(draft)
    result = validate_candidate(draft, context)
    assert result.status == "partial"
    assert result.regions["B08"].conclusion == "candidate_observed"
    assert draft == original
    assert result.request_id == context.request_id


@pytest.mark.parametrize("ingress", ["candidate", "response"])
@pytest.mark.parametrize("actions", [
    ["even_lighting"], ["remove_occlusion"], ["increase_detail"],
    ["confirm_orientation"], ["single_person"],
    ["even_lighting", "remove_occlusion", "confirm_orientation"],
])
def test_missing_view_rejects_retakes_without_add_view(draft, context, ingress, actions):
    payload = validate_candidate(draft, context).model_dump()
    retakes = [dict(region_code="B08", subregion="columella", required_view=None,
                    action_code=action) for action in actions]
    draft["regions"]["B08"]["retake_requirements"] = retakes
    payload["regions"]["B08"]["retake_requirements"] = deepcopy(retakes)
    with pytest.raises(ContractValidationError, match="^VISION_CONTRACT_INVALID$"):
        if ingress == "candidate":
            validate_candidate(draft, context)
        else:
            validate_response(payload, context.request)


@pytest.mark.parametrize("view", ["front", "left_profile", "unknown", None])
def test_missing_view_add_view_preserves_target_without_mutation(draft, context, view):
    draft["regions"]["B08"]["retake_requirements"] = [dict(region_code="B08",
        subregion="columella", required_view=view, action_code="add_view")]
    original = deepcopy(draft)
    result = validate_candidate(draft, context)
    result = validate_response(result, context.request)
    assert result.status == "partial" and result.regions["B08"].conclusion == "candidate_observed"
    assert result.regions["B08"].retake_requirements[0].required_view == view
    assert draft == original


@pytest.mark.parametrize("reasons,actions", [
    (["missing_view", "occluded", "quality_limited"], ["even_lighting", "add_view", "remove_occlusion"]),
    (["missing_view", "orientation_unknown"], ["add_view", "confirm_orientation"]),
    (["missing_view", "occluded"], ["add_view"]),
    (["occluded"], ["add_view"]),
    (["quality_limited", "low_detail"], ["even_lighting", "increase_detail"]),
])
def test_retake_combinations_remain_conservative(draft, context, reasons, actions):
    region = draft["regions"]["B08"]
    region["limitations"] = reasons
    region["retake_requirements"] = [dict(region_code="B08", subregion=None,
        required_view=None, action_code=action) for action in actions]
    result = validate_candidate(draft, context)
    result = validate_response(result, context.request)
    assert result.regions["B08"].limitations == reasons
    assert [t.action_code for t in result.regions["B08"].retake_requirements] == actions


def test_missing_observation_does_not_become_normal(draft, context):
    draft["observations"] = []
    draft["regions"]["B08"] = empty_region(True)
    result = validate_candidate(draft, context)
    assert result.status == "needs_input"
    assert result.regions["B08"].conclusion == "undetermined"
    assert not result.observations


@pytest.mark.parametrize("target", ["request", "local", "candidate"])
def test_duplicate_photo_ids(draft, context, target):
    if target == "request":
        context.request.photos.append(context.request.photos[0])
    elif target == "local":
        context.photo_checks.append(context.photo_checks[0])
    else:
        draft["photos"].append(deepcopy(draft["photos"][0]))
    rejected(draft, context)


def test_duplicate_observation_id(draft, context):
    draft["observations"].append(deepcopy(draft["observations"][0]))
    rejected(draft, context)


def test_unrequested_region(draft, context):
    draft["observations"][0].update(region_code="B07", subregion="nasal_root")
    rejected(draft, context)


@pytest.mark.parametrize("change", ["unknown_photo", "rejected_photo", "no_face", "unknown_face",
                                   "hidden_subregion", "unsupported_feature", "wrong_view",
                                   "wrong_subregion", "view_conflict"])
def test_evidence_must_match_usable_capability(draft, context, change):
    photo, obs = draft["photos"][0], draft["observations"][0]
    if change == "unknown_photo":
        obs["evidence"][0]["photo_id"] = "missing"
    elif change == "rejected_photo":
        context.photo_checks[0].technical_quality = "rejected"
        context.photo_checks[0].quality_reasons = ["decode_failed"]
    elif change == "no_face":
        photo.update(face_count=0, face_assessability="no_face")
    elif change == "unknown_face":
        photo.update(face_count=None, face_assessability="unknown")
    elif change == "hidden_subregion":
        photo["region_checks"]["B08"]["visible_subregions"] = ["nasal_ala"]
    elif change == "unsupported_feature":
        photo["region_checks"]["B08"]["supported_features"][0]["features"] = ["shadow"]
    elif change == "wrong_view":
        obs["evidence"][0]["view"] = "left_profile"
    elif change == "wrong_subregion":
        obs["evidence"][0]["subregion"] = "nasal_ala"
    else:
        photo["observed_view"] = "left_profile"
        obs["evidence"][0]["view"] = "left_profile"
    rejected(draft, context)


def test_unknown_orientation_cannot_assert_left(draft, context):
    obs = draft["observations"][0]
    obs.update(subregion="nasal_ala", side="left")
    obs["evidence"][0]["subregion"] = "nasal_ala"
    context.photo_checks[0].orientation_status = "unknown"
    rejected(draft, context)


def test_unknown_orientation_can_keep_midline_neutral(draft, context):
    context.photo_checks[0].orientation_status = "unknown"
    assert validate_candidate(draft, context).observations[0].side == "midline"


def test_front_cannot_support_chin_projection(draft, context):
    context.request.requested_regions = ["C08"]
    draft["regions"]["B08"] = empty_region()
    r = empty_region(True)
    r["retake_requirements"][0]["region_code"] = "C08"
    r.update(assessment="partial", conclusion="candidate_observed",
             observation_ids=["O1"], evidence_photo_ids=["P1"])
    draft["regions"]["C08"] = r
    draft["photos"][0]["region_checks"]["C08"] = dict(visibility="partial",
        visible_subregions=["chin"], supported_features=[dict(subregion="chin",
        features=["relative_projection"])], reason_codes=["missing_view"])
    obs = draft["observations"][0]
    obs.update(region_code="C08", subregion="chin", feature="relative_projection",
               appearance="posterior", reference="lower_lip")
    obs["evidence"][0]["subregion"] = "chin"
    rejected(draft, context)


def test_partial_coverage_cannot_claim_assessable(draft, context):
    draft["regions"]["B08"].update(assessment="assessable", limitations=[], retake_requirements=[])
    rejected(draft, context)


def test_complete_complementary_views(draft, context):
    make_complete(context, draft)
    result = validate_candidate(draft, context)
    assert result.status == "completed"
    assert len(result.observations) == 2


def test_compatible_shape_and_curvature_not_conflict(draft, context):
    add_observation(draft, observation("O2", appearance="convex"))
    assert len(validate_candidate(draft, context).observations) == 2


def test_different_subregions_not_conflict(draft, context):
    add_observation(draft, observation("O2", "nasal_ala", "angular", side="left"))
    assert len(validate_candidate(draft, context).observations) == 2


def test_left_and_right_not_conflict(draft, context):
    draft["observations"][0] = observation("O1", "nasal_ala", "convex", side="left")
    add_observation(draft, observation("O2", "nasal_ala", "concave", side="right"))
    assert len(validate_candidate(draft, context).observations) == 2


def test_true_multiphoto_conflict_is_rejected(draft, context):
    context.request.photos.append(context.request.photos[0].model_copy(update={"photo_id": "P2"}))
    context.photo_checks.append(context.photo_checks[0].model_copy(update={"photo_id": "P2"}))
    p = deepcopy(draft["photos"][0])
    p["photo_id"] = "P2"
    draft["photos"].append(p)
    draft["observations"][0]["appearance"] = "convex"
    add_observation(draft, observation("O2", appearance="concave", photo_id="P2"))
    rejected(draft, context)


def test_explicit_empty_candidate_not_normal(draft, context):
    make_complete(context, draft)
    draft["observations"] = []
    draft["regions"]["B08"].update(conclusion="no_candidate_returned", observation_ids=[])
    result = validate_candidate(draft, context)
    assert result.status == "completed"
    assert result.regions["B08"].conclusion == "no_candidate_returned"
    assert "normal" not in result.model_dump_json()


def test_empty_candidate_requires_full_coverage(draft, context):
    draft["observations"] = []
    draft["regions"]["B08"].update(assessment="assessable", conclusion="no_candidate_returned",
        observation_ids=[], limitations=[], retake_requirements=[])
    rejected(draft, context)


def test_final_status_cannot_be_forged(draft, context):
    data = validate_candidate(draft, context).model_dump(mode="json")
    data["status"] = "completed"
    with pytest.raises(ContractValidationError):
        validate_response(data, context.request)


def test_unknown_extra_photo_does_not_block_good_evidence(draft, context):
    add_profile(context, draft)
    draft["photos"][1].update(face_count=None, face_assessability="unknown")
    for check in draft["photos"][1]["region_checks"].values():
        check.update(visibility="unknown", visible_subregions=[], supported_features=[],
                     reason_codes=["face_unknown"])
    assert validate_candidate(draft, context).status == "partial"


def test_multiple_faces_requires_no_observations(draft, context):
    draft["photos"][0].update(face_count=2, face_assessability="multiple_faces")
    rejected(draft, context)


def bind(context):
    from datetime import datetime, timezone
    context.authorization = AuthorizationBinding(request_id=context.request_id,
        purpose="local_visual_experiment", confirmed_at=datetime(2026, 11, 6, tzinfo=timezone.utc),
        photo_set_id=context.photo_set_id,
        provider_config_id=context.provider_config_id, processing_approved=True, transfer_approved=True)


def test_authorization_binding_accepts_only_current_backend_set(context):
    bind(context)
    validate_authorization(context, remote=True)
    context.authorization.photo_set_id = "old-set"
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)


@pytest.mark.parametrize("field,value", [("processing_consent", False), ("transfer_consent", False),
    ("adult_confirmed", False), ("photo_source", "unknown"), ("same_person_same_session", False)])
def test_independent_authorization_declarations(context, field, value):
    bind(context)
    setattr(context.request.declarations, field, value)
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)


def test_missing_backend_approval_cannot_use_client_booleans(context):
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)


def test_remote_candidate_requires_trusted_approval(draft, context):
    context.origin = "model_candidate"
    context.remote_api_called = True
    rejected(draft, context)
    bind(context)
    assert validate_candidate(draft, context).remote_api_called is True


def test_model_cannot_forge_local_technical_or_orientation_check(draft, context):
    draft["photos"][0]["technical_quality"] = "accepted"
    rejected(draft, context)


def test_tampered_pydantic_instance_is_revalidated(draft, context):
    from meijian_v2.vision_contract import CandidateData
    candidate = CandidateData.model_validate(draft)
    candidate.observations[0].evidence[0].photo_id = "unknown"
    rejected(candidate, context)

def test_serialization_warning_cannot_leak_tampered_instance(draft, context):
    import warnings
    from meijian_v2.vision_contract import CandidateData
    candidate = CandidateData.model_validate(draft)
    candidate.observations[0].side = {"SECRET-SYNTHETIC": "do-not-log"}
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        rejected(candidate, context)
    assert not notices


def test_changed_photo_set_invalidates_prior_authorization(context):
    bind(context)
    context.request.photos.append(context.request.photos[0].model_copy(update={"photo_id": "P2"}))
    context.photo_checks.append(context.photo_checks[0].model_copy(update={"photo_id": "P2"}))
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)


def test_same_metadata_new_context_cannot_reuse_previous_binding(context):
    from meijian_v2.vision_contract import BackendContext
    bind(context)
    replacement = BackendContext.model_validate(context.model_dump())
    assert replacement.photo_set_id != context.photo_set_id
    with pytest.raises(ContractValidationError):
        validate_authorization(replacement, remote=True)


def test_empty_result_cannot_include_bad_photo_as_extra_evidence(draft, context):
    make_complete(context, draft)
    context.request.photos.append(context.request.photos[0].model_copy(update={"photo_id": "P3"}))
    context.photo_checks.append(context.photo_checks[0].model_copy(update={
        "photo_id": "P3", "technical_quality": "rejected", "quality_reasons": ["decode_failed"]}))
    p = deepcopy(draft["photos"][0])
    p["photo_id"] = "P3"
    for check in p["region_checks"].values():
        check.update(visibility="none", visible_subregions=[], supported_features=[],
                     reason_codes=["quality_limited"])
    draft["photos"].append(p)
    draft["observations"] = []
    draft["regions"]["B08"].update(conclusion="no_candidate_returned",
        observation_ids=[], evidence_photo_ids=["P1", "P2", "P3"])
    rejected(draft, context)


def test_incomparable_views_can_retain_explicitly_uncertain_attributes(draft, context):
    # C08 contour can be supported in front and profile; these views are not comparable.
    context.request.requested_regions = ["C08"]
    add_profile(context, draft)
    draft["regions"]["B08"] = empty_region()
    r = empty_region(True)
    r["retake_requirements"][0]["region_code"] = "C08"
    r.update(assessment="partial", conclusion="candidate_observed",
             observation_ids=["O1", "O2"], evidence_photo_ids=["P1", "P2"])
    draft["regions"]["C08"] = r
    for p in draft["photos"]:
        p["region_checks"]["C08"] = dict(visibility="partial", visible_subregions=["chin"],
            supported_features=[dict(subregion="chin", features=["contour"])],
            reason_codes=["missing_view"])
    observations = []
    for oid, pid, view, appearance in [("O1", "P1", "front", "convex"),
                                      ("O2", "P2", "left_profile", "concave")]:
        o = observation(oid, appearance=appearance, photo_id=pid, view=view)
        o.update(region_code="C08", subregion="chin")
        o["evidence"][0]["subregion"] = "chin"
        o["uncertainty_codes"].append("perspective_sensitive")
        observations.append(o)
    draft["observations"] = observations
    assert len(validate_candidate(draft, context).observations) == 2
    draft["observations"][0]["uncertainty_codes"] = ["candidate_only"]
    rejected(draft, context)


@pytest.mark.parametrize("count,status,reason", [(None, "needs_input", "face_unknown"),
                                               (0, "out_of_scope", "no_face"),
                                               (2, "out_of_scope", "multiple_faces")])
def test_no_usable_face_states(draft, context, count, status, reason):
    p = draft["photos"][0]
    p.update(face_count=count, face_assessability={None: "unknown", 0: "no_face", 2: "multiple_faces"}[count])
    for c in p["region_checks"].values():
        c.update(visibility="none", visible_subregions=[], supported_features=[], reason_codes=[reason])
    draft["observations"] = []
    draft["regions"]["B08"] = empty_region(True)
    draft["regions"]["B08"]["limitations"] = [reason]
    assert validate_candidate(draft, context).status == status


def test_failed_backend_artifact_is_not_a_retake_request(draft, context):
    data = validate_candidate(draft, context).model_dump(mode="json")
    data.update(status="failed", observations=[], error={"code": "PROVIDER_TIMEOUT", "retryable": True})
    data["regions"]["B08"] = dict(assessment="unassessable", conclusion="undetermined",
        observation_ids=[], evidence_photo_ids=[], limitations=["provider_failure"], retake_requirements=[])
    assert validate_response(data, context.request).status == "failed"


def test_remote_false_does_not_require_transfer_but_still_requires_processing(context):
    bind(context)
    context.request.declarations.transfer_consent = False
    # A changed declaration invalidates the old bound request; use a fresh backend context.
    from meijian_v2.vision_contract import BackendContext
    context = BackendContext.model_validate(context.model_dump())
    bind(context)
    validate_authorization(context, remote=False)
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)


def test_provider_failure_cannot_suppress_partial_retake(draft, context):
    draft["regions"]["B08"].update(limitations=["provider_failure"], retake_requirements=[])
    rejected(draft, context)


def test_provider_failure_is_not_a_model_photo_reason(draft, context):
    draft["photos"][0]["reason_codes"] = ["provider_failure"]
    rejected(draft, context)


def test_unknown_side_not_merged_with_known_side(draft, context):
    draft["observations"][0] = observation("O1", "nasal_ala", "convex", side="left")
    add_observation(draft, observation("O2", "nasal_ala", "concave", side="unknown"))
    assert len(validate_candidate(draft, context).observations) == 2


def test_limited_image_can_still_support_its_unaffected_subregion(draft, context):
    context.photo_checks[0].technical_quality = "limited"
    context.photo_checks[0].quality_reasons = ["exposure"]
    assert validate_candidate(draft, context).status == "partial"


def test_missing_local_photo_check_is_rejected(draft, context):
    context.photo_checks = []
    rejected(draft, context)


def test_authorization_record_includes_request_purpose_and_aware_time(context):
    from datetime import datetime, timezone
    record = AuthorizationBinding(photo_set_id=context.photo_set_id,
        request_id=context.request_id, provider_config_id=context.provider_config_id,
        purpose="local_visual_experiment", confirmed_at=datetime(2026, 11, 6, tzinfo=timezone.utc),
        processing_approved=True, transfer_approved=True)
    context.authorization = record
    validate_authorization(context, remote=True)
    record.request_id = "previous-request"
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)


@pytest.fixture
def all_regions_case():
    from conftest import PROVENANCE, REGIONS
    from meijian_v2.vision_contract import BackendContext, PAIRED, SUBREGIONS
    metadata = [dict(photo_id=pid, declared_view=view, declared_mirror="not_mirrored")
                for pid, view in [("P1", "front"), ("P2", "left_profile")]]
    context = BackendContext(request=dict(schema_version="meijian.vision.v1",
        requested_regions=list(REGIONS), photos=metadata, declarations={}),
        photo_checks=[dict(photo_id=p["photo_id"], technical_quality="accepted",
            quality_reasons=[], orientation_status="confirmed") for p in metadata],
        provenance=PROVENANCE, origin="synthetic_fixture", remote_api_called=False,
        provider_config_id="synthetic-provider", authorization=None)
    photos = []
    for p in metadata:
        checks = {}
        for region, subregions in SUBREGIONS.items():
            capabilities = []
            for s in sorted(subregions):
                features = ["contour", "transition", "shadow"]
                if p["declared_view"] == "front" and s in PAIRED:
                    features.append("asymmetry")
                if region == "C08" and p["declared_view"] == "left_profile":
                    features.append("relative_projection")
                capabilities.append(dict(subregion=s, features=features))
            checks[region] = dict(visibility="complete", visible_subregions=sorted(subregions),
                                 supported_features=capabilities, reason_codes=[])
        photos.append(dict(photo_id=p["photo_id"], face_count=1, face_assessability="single_face",
            observed_view=p["declared_view"], region_checks=checks, reason_codes=[], retake_requirements=[]))
    draft = dict(photos=photos, observations=[], regions={r: dict(assessment="assessable",
        conclusion="no_candidate_returned", observation_ids=[], evidence_photo_ids=["P1", "P2"],
        limitations=[], retake_requirements=[]) for r in REGIONS})
    return context, draft


def test_all_four_region_completeness_rules(all_regions_case):
    context, draft = all_regions_case
    result = validate_candidate(draft, context)
    assert result.status == "completed"
    assert set(result.regions) == {"B04", "B07", "B08", "C08"}
    assert all(r.conclusion == "no_candidate_returned" for r in result.regions.values())


@pytest.mark.parametrize("region,subregion,feature", [
    ("B04", "alar_base", "asymmetry"), ("B07", "nasal_dorsum", "transition"),
    ("C08", "chin", "relative_projection"),
])
def test_other_regions_cannot_fake_complete_capability(all_regions_case, region, subregion, feature):
    context, draft = all_regions_case
    for p in draft["photos"]:
        for cap in p["region_checks"][region]["supported_features"]:
            if cap["subregion"] == subregion and feature in cap["features"]:
                cap["features"].remove(feature)
    rejected(draft, context)


@pytest.mark.parametrize("region,subregion,side", [
    ("B04", "alar_base", "left"), ("B07", "nasal_dorsum", "midline"),
])
def test_b04_b07_curvature_needs_side_evidence(all_regions_case, region, subregion, side):
    context, draft = all_regions_case
    obs = observation(subregion=subregion, appearance="concave", photo_id="P2",
                      side=side, view="left_profile")
    obs["region_code"] = region
    draft["observations"] = [obs]
    draft["regions"][region] = dict(assessment="partial", conclusion="candidate_observed",
        observation_ids=["O1"], evidence_photo_ids=["P2"], limitations=["missing_view"],
        retake_requirements=[dict(region_code=region, subregion=None,
            required_view="front", action_code="add_view")])
    assert validate_candidate(draft, context).status == "partial"
    obs["evidence"][0].update(photo_id="P1", view="front")
    draft["regions"][region]["evidence_photo_ids"] = ["P1"]
    rejected(draft, context)

@pytest.fixture
def opposite_profile_case(all_regions_case):
    context, draft = all_regions_case
    context.request.photos.append(context.request.photos[1].model_copy(update={
        "photo_id": "P3", "declared_view": "right_profile"}))
    context.photo_checks.append(context.photo_checks[1].model_copy(update={"photo_id": "P3"}))
    photo = deepcopy(draft["photos"][1])
    photo.update(photo_id="P3", observed_view="right_profile")
    draft["photos"].append(photo)
    findings = []
    for oid, pid, view, appearance in [
        ("O1", "P2", "left_profile", "anterior"),
        ("O2", "P3", "right_profile", "posterior"),
    ]:
        finding = observation(oid, "chin", appearance, pid,
                              feature="relative_projection", view=view)
        finding.update(region_code="C08", reference="lower_lip")
        finding["uncertainty_codes"].append("perspective_sensitive")
        findings.append(finding)
    front = observation("O3", "chin", "rounded")
    front["region_code"] = "C08"
    findings.append(front)
    draft["observations"] = findings
    draft["regions"]["C08"].update(conclusion="candidate_observed",
        observation_ids=["O1", "O2", "O3"], evidence_photo_ids=["P1", "P2", "P3"])
    return context, draft


def test_p2_opposite_profile_projection_conflict_cannot_use_uncertainty_escape(opposite_profile_case):
    context, draft = opposite_profile_case
    # All evidence, capabilities and region coverage are valid; only projection disagrees.
    assert all("perspective_sensitive" in o["uncertainty_codes"] for o in draft["observations"][:2])
    rejected(draft, context)


def test_p2_opposite_profile_agreement_retains_distinct_photo_evidence(opposite_profile_case):
    context, draft = opposite_profile_case
    draft["observations"][1]["appearance"] = "anterior"
    result = validate_candidate(draft, context)
    assert result.status == "completed"
    assert [o.evidence[0].photo_id for o in result.observations[:2]] == ["P2", "P3"]


def test_p2_other_features_do_not_globally_merge_opposite_profiles(opposite_profile_case):
    context, draft = opposite_profile_case
    for finding, appearance in zip(draft["observations"][:2], ["concave", "convex"]):
        finding.update(feature="contour", appearance=appearance, reference=None)
    assert len(validate_candidate(draft, context).observations) == 3


@pytest.mark.parametrize("change_uncertainty", [False, True])
def test_p2_semantic_duplicate_with_new_id_rejected_at_both_ingress_paths(
        draft, context, change_uncertainty):
    from pydantic import ValidationError
    from meijian_v2.vision_contract import CandidateData, VisionResponse

    # Start with a valid backend artifact, so the response path cannot fail for unrelated metadata.
    artifact = validate_candidate(draft, context).model_dump(mode="json")
    duplicate = deepcopy(draft["observations"][0])
    duplicate["observation_id"] = "O2"
    if change_uncertainty:
        duplicate["uncertainty_codes"].append("perspective_sensitive")
    add_observation(draft, duplicate)
    artifact["observations"] = deepcopy(draft["observations"])
    artifact["regions"] = deepcopy(draft["regions"])
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)
    rejected(draft, context)
    with pytest.raises(ValidationError):
        VisionResponse.model_validate(artifact)
    with pytest.raises(ContractValidationError):
        validate_response(artifact, context.request)


def test_p2_duplicate_evidence_set_is_order_independent(draft, context):
    from pydantic import ValidationError
    from meijian_v2.vision_contract import CandidateData

    context.request.photos.append(context.request.photos[0].model_copy(update={"photo_id": "P2"}))
    context.photo_checks.append(context.photo_checks[0].model_copy(update={"photo_id": "P2"}))
    photo = deepcopy(draft["photos"][0])
    photo["photo_id"] = "P2"
    draft["photos"].append(photo)
    draft["observations"][0]["evidence"].append(dict(
        photo_id="P2", view="front", subregion="nasal_tip"))
    draft["regions"]["B08"]["evidence_photo_ids"] = ["P1", "P2"]
    # Both evidence orders are independently valid before adding the duplicate.
    assert validate_candidate(draft, context).status == "partial"
    duplicate = deepcopy(draft["observations"][0])
    duplicate["observation_id"] = "O2"
    duplicate["evidence"].reverse()
    add_observation(draft, duplicate)
    with pytest.raises(ValidationError):
        CandidateData.model_validate(draft)
    rejected(draft, context)


def test_p2_same_semantics_from_different_photos_are_complementary(draft, context):
    context.request.photos.append(context.request.photos[0].model_copy(update={"photo_id": "P2"}))
    context.photo_checks.append(context.photo_checks[0].model_copy(update={"photo_id": "P2"}))
    photo = deepcopy(draft["photos"][0])
    photo["photo_id"] = "P2"
    draft["photos"].append(photo)
    duplicate = deepcopy(draft["observations"][0])
    duplicate["observation_id"] = "O2"
    duplicate["evidence"][0]["photo_id"] = "P2"
    add_observation(draft, duplicate)
    result = validate_candidate(draft, context)
    assert len(result.observations) == 2
    assert result.regions["B08"].evidence_photo_ids == ["P1", "P2"]
