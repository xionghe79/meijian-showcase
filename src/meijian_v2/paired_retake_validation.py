"""Pair-only retake consistency on an already strictly validated response."""

from .candidate_diagnostics import capture_retake_failure
from . import jawline_region, inner_c_region, skin_texture_region
from .vision_contract import PAIRED, VISION_CONTRACTS
from .oral_regions import ORAL_REGIONS
from .vision_validation import check, jawline_split_coverage, permitted_view, supports, usable


def _targets(region, subregion, schema_version):
    subregions = VISION_CONTRACTS[schema_version].subregions[region]
    for sub in sorted(subregions if subregion is None else {subregion}):
        if region == skin_texture_region.REGION:
            yield sub, skin_texture_region.FEATURE
            continue
        if region in inner_c_region.SINGLE_TARGETS:
            yield sub, inner_c_region.SINGLE_TARGETS[region].feature
            continue
        if region == jawline_region.REGION:
            yield sub, jawline_region.TARGETS[sub][1]
            continue
        if region in ORAL_REGIONS:
            yield sub, "contour"
            continue
        for feature in ("contour", "transition"):
            yield sub, feature
        if sub in PAIRED:
            yield sub, "asymmetry"
        if region == "C08":
            yield sub, "relative_projection"


def _missing(response, region, subregion):
    if region == jawline_region.REGION and subregion is None and jawline_split_coverage(response.photos):
        return list(_targets(region, None, response.schema_version))
    return [(sub, feature) for sub, feature in _targets(region, subregion, response.schema_version)
        if not any(supports(p, region, sub, feature)
            and permitted_view(region, sub, feature, p.observed_view)
            and (feature != "asymmetry" or p.orientation_status == "confirmed")
            for p in response.photos)]


def _addresses_missing(response, item):
    if any(permitted_view(item.region_code, sub, feature, item.required_view)
            for sub, feature in _missing(response, item.region_code, item.subregion)):
        return True
    # B07/C08 also require a front overview; a contour's profile requirement
    # must not incorrectly prohibit a genuinely absent front overview.
    subregions = VISION_CONTRACTS[response.schema_version].subregions[item.region_code]
    targets = subregions if item.subregion is None else {item.subregion}
    return (item.region_code in {"B07", "C08"} and item.required_view == "front"
        and not any(usable(p) and p.observed_view == "front"
            and targets <= set(p.region_checks[item.region_code].visible_subregions) for p in response.photos))


def _photo_reasons(photo, region):
    reasons = set(photo.reason_codes) | set(photo.region_checks[region].reason_codes)
    if set(photo.quality_reasons) & {"blur", "low_resolution"}:
        reasons.add("low_detail")
    if "exposure" in photo.quality_reasons:
        reasons.add("quality_limited")
    return reasons


_ACTION_REASONS = {"add_view": {"missing_view"},
    "increase_detail": {"low_detail", "quality_limited"},
    "remove_occlusion": {"occluded"}, "even_lighting": {"quality_limited"}}


def _orientation_only_gap(response, region, sub, feature, item):
    # A direction action cannot stand in for an actually missing capability.
    # Check the existing record without changing any photo or evidence.
    owners = [p for p in response.photos if any(t is item for t in p.retake_requirements)]
    return any(p.technical_quality != "rejected" and p.face_count == 1
        and p.face_assessability == "single_face"
        and item.required_view in {None, "unknown", p.observed_view}
        and permitted_view(region, sub, feature, p.observed_view)
        and p.region_checks[region].visibility in {"complete", "partial"}
        and sub in p.region_checks[region].visible_subregions
        and any(c.subregion == sub and feature in c.features for c in p.region_checks[region].supported_features)
        and (p.orientation_status == "conflict" or p.declared_view not in {"unknown", p.observed_view}
            or feature == "asymmetry" and p.orientation_status != "confirmed") for p in (owners or response.photos))


def _planned_elsewhere(response, item, plans):
    return all(any(other is not item and other.region_code == item.region_code
        and other.subregion in {None, sub}
        and ((other.action_code == "confirm_orientation"
                and _orientation_only_gap(response, item.region_code, sub, feature, other))
            or other.action_code in _ACTION_REASONS
        and ((other.required_view in {None, "unknown"} and other.action_code == "add_view")
            or other.required_view not in {None, "unknown"}
            and permitted_view(item.region_code, sub, feature, other.required_view))) for other in plans)
        for sub, feature in _missing(response, item.region_code, item.subregion))


def _validate_item(response, item, reasons, plans, owner=None):
    def ensure(condition, rule):
        if not condition:
            capture_retake_failure(rule, region_code=item.region_code, subregion=item.subregion,
                required_view=item.required_view, action_code=item.action_code,
                scope="photo" if owner is not None else "region", photo_id=owner.photo_id if owner is not None else None,
                missing_targets=tuple(_missing(response, item.region_code, item.subregion)))
        check(condition, rule)

    required_reasons = _ACTION_REASONS.get(item.action_code)
    if required_reasons is None:
        return  # Identity/orientation actions do not assert a shape attribute.
    ensure(bool(reasons & required_reasons), "retake_action_reason")
    if item.required_view in {None, "unknown"}:
        return  # Do not invent a concrete view from an unspecified target.
    targets = list(_targets(item.region_code, item.subregion, response.schema_version))
    targets.extend((o.subregion, o.feature) for o in response.observations
        if o.region_code == item.region_code and item.subregion in {None, o.subregion})
    front_overview = item.region_code in {"B07", "C08"} and item.required_view == "front"
    ensure(front_overview or any(permitted_view(item.region_code, sub, feature, item.required_view)
        for sub, feature in targets), "retake_view")
    if item.action_code == "add_view":
        ensure(not any(usable(p) and p.observed_view == item.required_view for p in response.photos),
              "retake_existing_view")
        ensure(_addresses_missing(response, item), "retake_target_covered")
    else:
        if _missing(response, item.region_code, item.subregion):
            ensure(_addresses_missing(response, item) or _planned_elsewhere(response, item, plans),
                  "retake_target_covered")
        # A collection-level limitation cannot be borrowed from another view or
        # region. A photo-level improvement must refer to its own photo.
        photos = [owner] if owner is not None else response.photos
        ensure(any(p.observed_view == item.required_view and p.face_count == 1
            and bool(_photo_reasons(p, item.region_code) & required_reasons) for p in photos),
            "retake_action_reason")


def validate_paired_retakes(response):
    """Reject contradictions, without changing suggestions, evidence or status.

    No feature/photo binding is added to RetakeRequirement: unknown angles stay
    unknown. Missing capabilities, not missing candidate observations, are used.
    """
    if response.status in {"failed", "out_of_scope"}:
        return
    plans = [t for result in response.regions.values() for t in result.retake_requirements]
    plans.extend(t for photo in response.photos for t in photo.retake_requirements)
    for result in response.regions.values():
        for item in result.retake_requirements:
            _validate_item(response, item, set(result.limitations), plans)
    for photo in response.photos:
        for item in photo.retake_requirements:
            _validate_item(response, item, _photo_reasons(photo, item.region_code), plans, owner=photo)
