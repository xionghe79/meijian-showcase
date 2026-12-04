"""Deterministic metadata checks only; no image IO, network, env or logging."""

from itertools import combinations
from typing import get_args

from pydantic import BaseModel, ValidationError

from .candidate_diagnostics import (
    capture_evidence_support_failure, capture_graph_failure, capture_permitted_view_failure,
    capture_region_evidence_failure, capture_coverage_failure,
)
from . import brow_region, brow_tail_region, eye_shape_regions, forehead_region, glabella_region, jawline_region, lateral_canthus_region, mentolabial_region, mouth_corner_region, marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region, perioral_lines_region, midface_regions, tear_trough_region, under_eye_region, upper_lid_region
from .vision_contract import BackendContext, PAIRED, SUBREGIONS, View, VISION_CONTRACTS
from .oral_regions import ORAL_REGIONS

PROFILE = {"left_profile", "right_profile"}
OBLIQUE = {"left_oblique", "right_oblique"}


class ContractValidationError(ValueError):
    def __init__(self):
        super().__init__("VISION_CONTRACT_INVALID")


def check(condition, rule=None):
    if not condition:
        capture_graph_failure(rule)
        raise ContractValidationError()


def parse(model, data):
    # Do not retain/chain the underlying Pydantic error or copy untrusted locations.
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="python", warnings=False)
    try:
        return model.model_validate(data)
    except (ValidationError, ValueError, TypeError):
        pass
    raise ContractValidationError() from None


def checked_context(context):
    check(type(context) is BackendContext)
    value = parse(BackendContext, context)
    value._photo_set_id = context.photo_set_id
    value._request_id = context.request_id
    value._request_snapshot = context._request_snapshot
    if context._media_set_ref is not None:
        owner = context._media_set_ref()
        check(owner is not None and owner.matches_context(value))
        value._media_set_ref = context._media_set_ref
    return value


def validate_authorization(context, *, remote):
    """Check declarations against a trusted backend binding, without granting consent."""
    check(type(remote) is bool)
    context = checked_context(context)
    check(context._request_snapshot == context.request.model_dump(mode="python", warnings=False))
    d, binding = context.request.declarations, context.authorization
    check(d.processing_consent and d.adult_confirmed and d.same_person_same_session)
    check(d.photo_source in {"self", "authorized_subject"})
    check(binding is not None and binding.processing_approved)
    check(binding.request_id == context.request_id)
    check(binding.photo_set_id == context.photo_set_id)
    check(binding.provider_config_id == context.provider_config_id)
    if remote:
        check(d.transfer_consent and binding.transfer_approved)


def _unusable_reason(photo):
    if photo.technical_quality == "rejected":
        return "technical_rejected"
    if photo.face_count != 1 or photo.face_assessability != "single_face":
        return "single_face_required"
    if photo.orientation_status == "conflict":
        return "orientation_conflict"
    if "unknown" not in (photo.declared_view, photo.observed_view) and photo.declared_view != photo.observed_view:
        return "view_conflict"
    return None


def usable(photo):
    return _unusable_reason(photo) is None


def _unsupported_reason(photo, region, subregion, feature):
    reason = _unusable_reason(photo)
    if reason is not None:
        return reason
    part = photo.region_checks[region]
    if part.visibility not in {"complete", "partial"}:
        return "region_not_visible"
    if subregion not in part.visible_subregions:
        return "subregion_not_visible"
    if not any(s.subregion == subregion and feature in s.features for s in part.supported_features):
        return "feature_not_supported"
    return None


def supports(photo, region, subregion, feature):
    return _unsupported_reason(photo, region, subregion, feature) is None


def permitted_view(region, subregion, feature, view):
    if region == mentolabial_region.REGION:
        target = mentolabial_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in mentolabial_region.VIEWS
    if region == malar_profile_region.REGION:
        target = malar_profile_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in malar_profile_region.VIEWS
    if region == forehead_profile_region.REGION:
        target = forehead_profile_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in forehead_profile_region.VIEWS
    if region == brow_ridge_region.REGION:
        target = brow_ridge_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in brow_ridge_region.VIEWS
    if region == mandibular_angle_region.REGION:
        target = mandibular_angle_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in mandibular_angle_region.VIEWS
    if region == inner_c_region.REGION:
        target = inner_c_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in inner_c_region.VIEWS
    if region == skin_texture_region.REGION:
        return subregion in skin_texture_region.SUBREGIONS and feature == "texture" and view == "front"
    if region == temple_contour_region.REGION:
        target = temple_contour_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in temple_contour_region.VIEWS
    if region == preauricular_transition_region.REGION:
        target = preauricular_transition_region.TARGET
        return (subregion, feature) == (target.subregion, target.feature) and view in preauricular_transition_region.VIEWS
    if region in malar_crease_region.FRONT_TARGETS:
        target = malar_crease_region.FRONT_TARGETS[region]
        return subregion == target.subregion and feature == target.feature and view == midface_regions.VIEW
    if region == jawline_region.REGION:
        target = jawline_region.TARGETS.get(subregion)
        return target is not None and feature == target[1] and view in jawline_region.VIEWS
    if region in ORAL_REGIONS:
        return (view == "front" and feature == "contour"
                and any(subregion == sub for sub, _, _ in ORAL_REGIONS[region][1]))
    if feature == "relative_projection":
        return region == "C08" and view in PROFILE
    if feature == "asymmetry":
        return view == "front"
    if feature == "shadow":
        return view != "unknown"
    if region == "B04":
        return view in PROFILE | OBLIQUE
    if region == "B07":
        return view in PROFILE
    if region == "B08":
        return view in PROFILE | OBLIQUE if subregion == "columella" else view == "front"
    return view in {"front"} | PROFILE


def allowed_views(region, subregion, feature):
    """View-only necessary condition, not authorization or proof of visibility."""
    return tuple(v for v in get_args(View) if permitted_view(region, subregion, feature, v))


def jawline_supported_targets(photo):
    return {sub for sub, (_, feature, _) in jawline_region.TARGETS.items()
            if permitted_view(jawline_region.REGION, sub, feature, photo.observed_view)
            and supports(photo, jawline_region.REGION, sub, feature)}


def jawline_split_coverage(photos):
    capabilities = [jawline_supported_targets(p) for p in photos]
    targets = jawline_region.TARGETS.keys()
    return set().union(*capabilities) == targets and not any(group == targets for group in capabilities)


def _target_coverage_gap(region, photos, subregion, feature):
    eligible = [p for p in photos if usable(p)
                and permitted_view(region, subregion, feature, p.observed_view)]
    if not eligible:
        reason = "required_view"
    else:
        supported = [p for p in eligible if supports(p, region, subregion, feature)]
        if not supported:
            reason = "target_support"
        elif feature == "asymmetry" and not any(p.orientation_status == "confirmed" for p in supported):
            reason = "confirmed_orientation"
        else:
            return None
    return reason, subregion, feature


def _coverage_gap(region, photos):
    if not photos:
        return "no_evidence", None, None
    if region == jawline_region.REGION:
        if any(jawline_supported_targets(p) == jawline_region.TARGETS.keys() for p in photos):
            return None
        for subregion, (_, feature, _) in jawline_region.TARGETS.items():
            gap = _target_coverage_gap(region, photos, subregion, feature)
            if gap is not None:
                return gap
        return "same_profile", None, None
    if region == skin_texture_region.REGION:
        for sub in skin_texture_region.SUBREGIONS:
            gap = _target_coverage_gap(region, photos, sub, "texture")
            if gap is not None:
                return gap
        return None
    if region in inner_c_region.SINGLE_TARGETS:
        target = inner_c_region.SINGLE_TARGETS[region]
        return _target_coverage_gap(region, photos, target.subregion, target.feature)
    if region in ORAL_REGIONS:
        for subregion, _, _ in ORAL_REGIONS[region][1]:
            gap = _target_coverage_gap(region, photos, subregion, "contour")
            if gap is not None:
                return gap
        return None
    for subregion in sorted(SUBREGIONS[region]):
        features = ("contour", "transition", "asymmetry") if subregion in PAIRED else ("contour", "transition")
        for feature in features:
            gap = _target_coverage_gap(region, photos, subregion, feature)
            if gap is not None:
                return gap
    if region in {"B07", "C08"}:
        front = [p for p in photos if usable(p) and p.observed_view == "front"]
        if not front:
            return "front_view", None, None
        if not any(set(p.region_checks[region].visible_subregions) == SUBREGIONS[region] for p in front):
            return "front_subregions", None, None
        if not any(usable(p) and p.observed_view in PROFILE for p in photos):
            return "profile_view", None, None
    if region == "C08":
        return _target_coverage_gap(region, photos, "chin", "relative_projection")
    return None


def coverage_complete(region, photos):
    """Conservative completeness based on declared capabilities and usable views."""
    return _coverage_gap(region, tuple(photos)) is None


def complete_coverage(region, photos, *, photo_indices):
    gap = _coverage_gap(region, photos)
    if gap is not None:
        reason, subregion, feature = gap
        capture_coverage_failure(region_code=region, photo_indices=photo_indices,
                                 reason=reason, subregion=subregion, feature=feature)
        check(False, "complete_coverage")


def has_front_photo_conflict(region, photos, *, schema_version):
    if region not in inner_c_region.FRONT_TARGETS_BY_VERSION.get(schema_version, ()):
        return False
    capable = [p for p in photos if coverage_complete(region, [p])]
    return len(capable) == 2 and any("conflicting_views" in p.region_checks[region].reason_codes for p in capable)


def _irrelevant_quality_view(region, photo, schema_version):
    if (schema_version not in {jawline_region.SCHEMA_VERSION, *inner_c_region.FRONT_TARGETS_BY_VERSION}
            or photo.observed_view == "unknown"
            or photo.declared_view not in {"unknown", photo.observed_view}
            or photo.orientation_status == "conflict"):
        return False
    if region == jawline_region.REGION:
        targets = ((sub, feature) for sub, (_, feature, _) in jawline_region.TARGETS.items())
    elif region in ORAL_REGIONS:
        targets = ((sub, "contour") for sub, _, _ in ORAL_REGIONS[region][1])
    elif region == skin_texture_region.REGION:
        targets = ((sub, "texture") for sub in skin_texture_region.SUBREGIONS)
    elif region in inner_c_region.SINGLE_TARGETS:
        target = inner_c_region.SINGLE_TARGETS[region]
        targets = ((target.subregion, target.feature),)
    else:
        return False
    return not any(permitted_view(region, sub, feature, photo.observed_view) for sub, feature in targets)


def incomplete_assessment_has_no_photo_gap(region, result, photos, *, schema_version):
    """A processing limitation, never a substitute for missing photo capability."""
    if result.assessment != 'partial' or result.conclusion not in {'candidate_observed', 'undetermined'}:
        return False
    if not coverage_complete(region, photos):
        return False
    if region == skin_texture_region.REGION:
        photos = [photo for photo in photos if coverage_complete(region, [photo])]
        if not photos:
            return False
    quality_blockers = {"low_detail", "occluded", "quality_limited"}
    conflict_blockers = {"view_conflict", "orientation_unknown", "conflicting_views"}
    if region == inner_c_region.REGION:
        blockers = quality_blockers | (conflict_blockers - {"orientation_unknown"})
        return any(coverage_complete(region, [photo]) and not photo.quality_reasons
                   and blockers.isdisjoint(photo.reason_codes)
                   and blockers.isdisjoint(photo.region_checks[region].reason_codes)
                   for photo in photos)
    for photo in photos:
        if photo.face_count != 1:
            continue
        if (region == temple_contour_region.REGION and photo.observed_view not in temple_contour_region.VIEWS
                and photo.declared_view not in temple_contour_region.VIEWS):
            continue
        reasons = set(photo.reason_codes) | set(photo.region_checks[region].reason_codes)
        irrelevant_view = _irrelevant_quality_view(region, photo, schema_version)
        if region == skin_texture_region.REGION:
            reasons.discard("orientation_unknown")
        if region == temple_contour_region.REGION:
            # A valid profile suffices for a local contour without a side claim.
            reasons.discard("orientation_unknown")
        if (region in {"B07", "C08"} and schema_version == inner_c_region.SCHEMA_VERSION
                and result.conclusion == "candidate_observed"):
            # Front overview, profile shape and same-profile chin projection
            # do not require confirmed left/right orientation.
            reasons.discard("orientation_unknown")
        if schema_version in {mouth_corner_region.SCHEMA_VERSION, perioral_lines_region.SCHEMA_VERSION, marionette_lines_region.SCHEMA_VERSION, pericommissural_fullness_region.SCHEMA_VERSION, cheek_hollow_region.SCHEMA_VERSION, malar_crease_region.SCHEMA_VERSION, malar_profile_region.SCHEMA_VERSION, forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION} and region == "PHILTRUM":
            # The central contour needs a valid front view, but has no sidedness.
            reasons.discard("orientation_unknown")
            if irrelevant_view:
                reasons.difference_update(conflict_blockers)
        if (reasons & conflict_blockers or photo.orientation_status == "conflict"
                or photo.declared_view not in {"unknown", photo.observed_view}):
            return False
        if ((photo.quality_reasons or reasons & quality_blockers)
                and not irrelevant_view):
            return False
    return True


def dimension(observation):
    if observation.feature != "contour":
        return observation.feature
    if observation.appearance in {"concave", "convex", "flat"}:
        return "curvature"
    if observation.appearance in {"rounded", "angular"}:
        return "shape"
    return "regularity"


def comparable_views(feature, views_a, views_b):
    if feature == "relative_projection":
        # Either profile describes the same chin-to-lower-lip sagittal relationship.
        return bool(views_a & PROFILE and views_b & PROFILE)
    return bool(views_a & views_b)


def conflict_key(observation):
    # Each new subregion names one central target, even with unknown orientation.
    side = "midline" if observation.region_code in ORAL_REGIONS else observation.side
    return (observation.region_code, observation.subregion, side, observation.feature,
            observation.reference, dimension(observation))


def validate_conflicts(observations):
    for a, b in combinations(observations, 2):
        if conflict_key(a) != conflict_key(b) or a.appearance == b.appearance:
            continue
        views_a = {e.view for e in a.evidence}
        views_b = {e.view for e in b.evidence}
        if comparable_views(a.feature, views_a, views_b):
            # The same side/reference/dimension has mutually exclusive attributes.
            check(False, "comparable_conflict")
        else:
            # Retain candidates from incomparable views, explicitly marked uncertain.
            check("perspective_sensitive" in a.uncertainty_codes
                  and "perspective_sensitive" in b.uncertainty_codes, "perspective_uncertainty")


def derived_status(response, request):
    if response.error is not None:
        return "failed"
    if (any(p.face_count is not None and p.face_count > 1 for p in response.photos)
            or all(p.face_count == 0 for p in response.photos)):
        return "out_of_scope"
    selected = [response.regions[r] for r in request.requested_regions]
    if all(r.assessment == "assessable" for r in selected):
        return "completed"
    if any(r.conclusion in {"candidate_observed", "no_candidate_returned"} for r in selected):
        return "partial"
    return "needs_input"


def validate_graph(response, request):
    photos = {p.photo_id: p for p in response.photos}
    metadata = {p.photo_id: p for p in request.photos}
    check(set(photos) == set(metadata), "photo_binding")
    for pid, p in photos.items():
        check(p.declared_view == metadata[pid].declared_view, "declared_metadata")
        check(p.declared_mirror == metadata[pid].declared_mirror, "declared_metadata")
    if response.error is None:
        for photo in response.photos:
            check('assessment_incomplete' not in photo.reason_codes
                  and all('assessment_incomplete' not in c.reason_codes for c in photo.region_checks.values()),
                  'assessment_incomplete')
            check("provider_failure" not in photo.reason_codes, "provider_failure_reserved")
            check(all("provider_failure" not in c.reason_codes for c in photo.region_checks.values()),
                  "provider_failure_reserved")
        front_targets = inner_c_region.FRONT_TARGETS_BY_VERSION.get(response.schema_version, ())
        for region, result in response.regions.items():
            check("provider_failure" not in result.limitations, "provider_failure_reserved")
            conflict = region in front_targets and result.limitations == ["conflicting_views"]
            if region in front_targets and response.status != "out_of_scope":
                conflict_rule = {tear_trough_region.REGION: "tear_trough_conflict",
                                 **dict.fromkeys(eye_shape_regions.TARGETS, "eye_shape_conflict"),
                                 brow_tail_region.REGION: "brow_tail_conflict",
                                 under_eye_region.REGION: "under_eye_conflict",
                                 lateral_canthus_region.REGION: "lateral_canthus_conflict",
                                 glabella_region.REGION: "glabella_conflict",
                                 forehead_region.REGION: "forehead_conflict",
                                 brow_region.REGION: "brow_conflict",
                                 upper_lid_region.REGION: "upper_lid_conflict"}.get(region, "midface_conflict")
                check(conflict == has_front_photo_conflict(region, photos.values(),
                    schema_version=response.schema_version), conflict_rule)
                if "conflicting_views" in result.limitations:
                    check(conflict and (result.assessment, result.conclusion) == ("partial", "undetermined")
                          and not result.retake_requirements, conflict_rule)
            if result.assessment in {"partial", "unassessable"}:
                check(bool(result.retake_requirements) or result.limitations == ['assessment_incomplete']
                      or conflict and response.status != "out_of_scope", "retake_required")
            if "missing_view" in result.limitations:
                check(any(t.action_code == "add_view" for t in result.retake_requirements), "missing_view_retake")
    photo_order = tuple(metadata)
    findings = {o.observation_id: o for o in response.observations}
    referenced = []
    for region, result in response.regions.items():
        check((result.assessment == "not_requested") == (region not in request.requested_regions), "requested_regions")
        check(all(t.region_code == region for t in result.retake_requirements), "retake_region")
        referenced.extend(result.observation_ids)
        check(all(oid in findings and findings[oid].region_code == region for oid in result.observation_ids),
              "observation_reference")
        check(all(pid in photos for pid in result.evidence_photo_ids), "evidence_photo")
        if region == jawline_region.REGION or region in inner_c_region.SINGLE_TARGETS:
            check(len(result.evidence_photo_ids) <= 1, "region_evidence")
        if region in inner_c_region.SINGLE_TARGETS:
            check(len(result.observation_ids) <= 1, "region_evidence")
        if 'assessment_incomplete' in result.limitations:
            check(incomplete_assessment_has_no_photo_gap(region, result, list(photos.values()),
                  schema_version=response.schema_version),
                  'assessment_incomplete')
        if region == skin_texture_region.REGION:
            supported = [p for p in photos.values() if any(
                supports(p, region, sub, "texture") for sub in skin_texture_region.SUBREGIONS)]
            check(len(supported) <= 1 and len(result.evidence_photo_ids) <= 1, "skin_texture_single_front")
            check(result.conclusion != "no_candidate_returned", "skin_texture_explicit_empty")
            observed = [findings[oid].subregion for oid in result.observation_ids]
            check(len(observed) == len(set(observed)), "region_evidence")
            if result.assessment == "assessable":
                check(set(observed) == set(skin_texture_region.SUBREGIONS), "skin_texture_complete")
            if result.conclusion == "undetermined" and response.status not in {"failed", "out_of_scope"}:
                check(bool(supported) == (result.assessment == "partial"), "partial_evidence")
        if result.conclusion == "candidate_observed":
            union = {e.photo_id for oid in result.observation_ids for e in findings[oid].evidence}
            if set(result.evidence_photo_ids) != union:
                labels = dict(zip(metadata, ("P01", "P02", "P03")))
                capture_region_evidence_failure(region_code=region,
                    summary_photo_ids=tuple(labels[pid] for pid in metadata if pid in result.evidence_photo_ids),
                    observation_photo_ids=tuple(labels[pid] for pid in metadata if pid in union),
                    unknown_photo_count=len(union - set(metadata)))
            check(set(result.evidence_photo_ids) == union, "region_evidence")
        if result.conclusion == "no_candidate_returned":
            check(region != mouth_corner_region.REGION, "mouth_corner_explicit_empty")
            check(region != perioral_lines_region.REGION, "perioral_lines_explicit_empty")
            check(region != marionette_lines_region.REGION, "marionette_lines_explicit_empty")
            check(region != pericommissural_fullness_region.REGION, "pericommissural_fullness_explicit_empty")
            check(region != cheek_hollow_region.REGION, "cheek_hollow_explicit_empty")
            check(region != malar_crease_region.REGION, "malar_crease_explicit_empty")
            check(region != malar_profile_region.REGION, "malar_profile_explicit_empty")
            check(region != forehead_profile_region.REGION, "forehead_profile_explicit_empty")
            check(region != brow_ridge_region.REGION, "brow_ridge_explicit_empty")
            check(region != mandibular_angle_region.REGION, "mandibular_angle_explicit_empty")
            check(region != preauricular_transition_region.REGION, "preauricular_transition_explicit_empty")
            check(region != temple_contour_region.REGION, "temple_contour_explicit_empty")
            check(region != inner_c_region.REGION, "inner_c_explicit_empty")
            for pid in result.evidence_photo_ids:
                p = photos[pid]
                check(usable(p) and bool(p.region_checks[region].supported_features), "no_candidate_evidence")
        if result.assessment == "assessable":
            complete_coverage(region, [photos[pid] for pid in result.evidence_photo_ids],
                              photo_indices=tuple(photo_order.index(pid) for pid in result.evidence_photo_ids))
        if result.conclusion == "undetermined":
            if region == jawline_region.REGION and response.status not in {"failed", "out_of_scope"}:
                has_support = any(jawline_supported_targets(p) for p in photos.values())
                check(has_support == (result.assessment == "partial"), "partial_evidence")
            elif region in inner_c_region.SINGLE_TARGETS and response.status not in {"failed", "out_of_scope"}:
                check(coverage_complete(region, photos.values()) == (result.assessment == "partial"),
                      "partial_evidence")
            elif result.assessment == "partial":
                check(any(usable(p) and p.region_checks[region].visible_subregions for p in photos.values()),
                      "partial_evidence")
    check(len(referenced) == len(set(referenced)) and set(referenced) == set(findings), "observation_ownership")
    for obs in response.observations:
        check(obs.region_code in request.requested_regions, "requested_regions")
        for evidence in obs.evidence:
            check(evidence.photo_id in photos, "evidence_photo")
            p = photos[evidence.photo_id]
            support_failure = _unsupported_reason(p, obs.region_code, obs.subregion, obs.feature)
            if support_failure is not None:
                capture_evidence_support_failure(photo_index=tuple(metadata).index(evidence.photo_id),
                    region_code=obs.region_code, subregion=obs.subregion, feature=obs.feature,
                    reason=support_failure)
                check(False, "evidence_support")
            check(evidence.view == p.observed_view, "evidence_view")
            permitted = permitted_view(obs.region_code, obs.subregion, obs.feature, p.observed_view)
            if not permitted:
                capture_permitted_view_failure(photo_index=tuple(metadata).index(evidence.photo_id),
                    region_code=obs.region_code, subregion=obs.subregion, feature=obs.feature,
                    observed_view=p.observed_view,
                    allowed_views=allowed_views(obs.region_code, obs.subregion, obs.feature))
            check(permitted, "permitted_view")
            if obs.side in {"left", "right", "bilateral"}:
                check(p.orientation_status == "confirmed", "orientation_required")
            if obs.feature == "asymmetry":
                check(p.observed_view == "front", "asymmetry_front")
    validate_conflicts(response.observations)
    expected = derived_status(response, request)
    check(response.status == expected, "status_consistency")
    if expected in {"failed", "out_of_scope", "needs_input"}:
        check(not response.observations, "nonreportable_state")
        for region in request.requested_regions:
            result = response.regions[region]
            check(result.conclusion == "undetermined", "nonreportable_state")
            if expected in {"failed", "out_of_scope"}:
                check(result.assessment == "unassessable", "nonreportable_state")
            if expected != "failed":
                check(bool(result.retake_requirements) or result.limitations in (
                    ['assessment_incomplete'], ['conflicting_views']), "nonreportable_state")
    if expected == "failed":
        check(all(response.regions[r].limitations == ["provider_failure"] for r in request.requested_regions),
              "nonreportable_state")


def validate_response(data, request):
    """Validate an already backend-built artifact; NOT the model ingress API."""
    version = request.get("schema_version") if isinstance(request, dict) else getattr(request, "schema_version", None)
    check(type(version) is str and version in VISION_CONTRACTS)
    contract = VISION_CONTRACTS[version]
    request = parse(contract.request, request)
    response = parse(contract.response, data)
    validate_graph(response, request)
    return response


def validate_candidate(data, context):
    """Only model ingress. Backend metadata/status never comes from the candidate."""
    context = checked_context(context)
    if context.origin == "model_candidate":
        validate_authorization(context, remote=context.remote_api_called)
    contract = VISION_CONTRACTS[context.request.schema_version]
    draft = parse(contract.candidate, data)
    local = {p.photo_id: p for p in context.photo_checks}
    metadata = {p.photo_id: p for p in context.request.photos}
    check({p.photo_id for p in draft.photos} == set(local), "photo_binding")
    photos = []
    for photo in draft.photos:
        photos.append({**photo.model_dump(), **local[photo.photo_id].model_dump(),
                       **metadata[photo.photo_id].model_dump()})
    payload = dict(schema_version=context.request.schema_version, request_id=context.request_id,
                   origin=context.origin, remote_api_called=context.remote_api_called,
                   photos=photos, regions={k: v.model_dump() for k, v in draft.regions.items()},
                   observations=[o.model_dump() for o in draft.observations],
                   provenance=context.provenance.model_dump(), error=None)
    # Use a structurally valid provisional status, then derive solely from backend rules.
    response = parse(contract.response, dict(payload, status="needs_input"))
    payload["status"] = derived_status(response, context.request)
    return validate_response(payload, context.request)
