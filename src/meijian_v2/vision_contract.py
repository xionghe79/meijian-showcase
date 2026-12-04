"""Strict, image-free visual contracts. These structures do not verify image truth."""

from typing import Annotated, ClassVar, Literal, NamedTuple
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from .candidate_diagnostics import (
    capture_paired_photo_failure, capture_region_check_failure, capture_validation_error, note_duplicate_failure,
)
from . import brow_region, brow_tail_region, eye_shape_regions, forehead_region, glabella_region, jawline_region, lateral_canthus_region, mentolabial_region, mouth_corner_region, marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region, perioral_lines_region, midface_regions, tear_trough_region, under_eye_region, upper_lid_region
from .oral_regions import DICTIONARY_VERSION, ORAL_REGIONS, SCHEMA_VERSION

Region = Literal["B04", "B07", "B08", "C08"]
OralRegion = Literal[Region, "PHILTRUM", "VERMILION"]
Subregion = Literal["alar_base", "nasolabial_junction", "nasal_root", "nasal_bridge",
                    "nasal_dorsum", "nasal_tip", "nasal_ala", "columella", "chin"]
View = Literal["front", "left_oblique", "right_oblique", "left_profile", "right_profile", "unknown"]
Feature = Literal["contour", "shadow", "asymmetry", "transition", "relative_projection"]
Appearance = Literal["concave", "convex", "flat", "rounded", "angular", "irregular",
                     "darker", "different", "continuous", "interrupted", "anterior", "posterior"]
Reason = Literal["missing_view", "occluded", "low_detail", "quality_limited", "orientation_unknown",
                 "view_conflict", "conflicting_views", "face_unknown", "no_face", "multiple_faces",
                  "provider_failure", "assessment_incomplete"]
QualityReason = Literal["low_resolution", "blur", "exposure", "decode_failed", "oversize", "pixel_limit"]
Uncertainty = Literal["light_sensitive", "perspective_sensitive", "occluded", "low_detail",
                      "mirror_unknown", "candidate_only", "conflicting_views"]
Mirror = Literal["mirrored", "not_mirrored", "unknown"]
Orientation = Literal["confirmed", "unknown", "conflict"]
Quality = Literal["accepted", "limited", "rejected"]
Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")]
Ids = Annotated[list[Identifier], Field(max_length=24)]
Reasons = Annotated[list[Reason], Field(max_length=12)]
SUBREGIONS = {
    "B04": {"alar_base", "nasolabial_junction"},
    "B07": {"nasal_root", "nasal_bridge", "nasal_dorsum"},
    "B08": {"nasal_tip", "nasal_ala", "columella"},
    "C08": {"chin"},
}
APPEARANCES = {
    "contour": {"concave", "convex", "flat", "rounded", "angular", "irregular"},
    "shadow": {"darker"}, "asymmetry": {"different"},
    "transition": {"continuous", "interrupted"}, "relative_projection": {"anterior", "posterior"},
}
PAIRED = {"alar_base", "nasolabial_junction", "nasal_ala"}
ORAL_SUBREGIONS = SUBREGIONS | {
    region: frozenset(sub for sub, _, _ in entries) for region, (_, entries) in ORAL_REGIONS.items()
}
JAWLINE_SUBREGIONS = ORAL_SUBREGIONS | {jawline_region.REGION: frozenset(jawline_region.TARGETS)}
JawlineRegion = Literal[OralRegion, "JAWLINE"]
JawlineSubregion = Literal[*sorted(set().union(*JAWLINE_SUBREGIONS.values()))]
MIDFACE_SUBREGIONS = JAWLINE_SUBREGIONS | {
    region: frozenset({target.subregion}) for region, target in midface_regions.TARGETS.items()
}
MidfaceRegion = Literal[JawlineRegion, "CHEEK", "NASOLABIAL_FOLD"]
MidfaceSubregion = Literal[*sorted(set().union(*MIDFACE_SUBREGIONS.values()))]
MidfaceFeature = Literal[Feature, "crease"]
MidfaceAppearance = Literal[Appearance, "visible"]
UPPER_LID_SUBREGIONS = MIDFACE_SUBREGIONS | {
    upper_lid_region.REGION: frozenset({upper_lid_region.TARGET.subregion})
}
UpperLidRegion = Literal[MidfaceRegion, "UPPER_EYELID"]
UpperLidSubregion = Literal[*sorted(set().union(*UPPER_LID_SUBREGIONS.values()))]
BROW_SUBREGIONS = UPPER_LID_SUBREGIONS | {brow_region.REGION: frozenset({brow_region.TARGET.subregion})}
BrowRegion = Literal[UpperLidRegion, "BROW"]
BrowSubregion = Literal[*sorted(set().union(*BROW_SUBREGIONS.values()))]
FOREHEAD_SUBREGIONS = BROW_SUBREGIONS | {forehead_region.REGION: frozenset({forehead_region.TARGET.subregion})}
ForeheadRegion = Literal[BrowRegion, "FOREHEAD"]
ForeheadSubregion = Literal[*sorted(set().union(*FOREHEAD_SUBREGIONS.values()))]
GLABELLA_SUBREGIONS = FOREHEAD_SUBREGIONS | {glabella_region.REGION: frozenset({glabella_region.TARGET.subregion})}
GlabellaRegion = Literal[ForeheadRegion, "GLABELLA"]
GlabellaSubregion = Literal[*sorted(set().union(*GLABELLA_SUBREGIONS.values()))]
LATERAL_CANTHUS_SUBREGIONS = GLABELLA_SUBREGIONS | {
    lateral_canthus_region.REGION: frozenset({lateral_canthus_region.TARGET.subregion}),
}
LateralCanthusRegion = Literal[GlabellaRegion, "LATERAL_CANTHUS"]
LateralCanthusSubregion = Literal[*sorted(set().union(*LATERAL_CANTHUS_SUBREGIONS.values()))]
UNDER_EYE_SUBREGIONS = LATERAL_CANTHUS_SUBREGIONS | {
    under_eye_region.REGION: frozenset({under_eye_region.TARGET.subregion}),
}
UnderEyeRegion = Literal[LateralCanthusRegion, "PERIORBITAL"]
UnderEyeSubregion = Literal[*sorted(set().union(*UNDER_EYE_SUBREGIONS.values()))]
BROW_TAIL_SUBREGIONS = UNDER_EYE_SUBREGIONS | {
    brow_tail_region.REGION: frozenset({brow_tail_region.TARGET.subregion}),
}
BrowTailRegion = Literal[UnderEyeRegion, "BROW_TAIL"]
BrowTailSubregion = Literal[*sorted(set().union(*BROW_TAIL_SUBREGIONS.values()))]
EYE_SHAPE_SUBREGIONS = BROW_TAIL_SUBREGIONS | {
    region: frozenset({target.subregion}) for region, target in eye_shape_regions.TARGETS.items()
}
EyeShapeRegion = Literal[BrowTailRegion, "EYE_APERTURE", "LOWER_EYELID"]
EyeShapeSubregion = Literal[*sorted(set().union(*EYE_SHAPE_SUBREGIONS.values()))]
TEAR_TROUGH_SUBREGIONS = EYE_SHAPE_SUBREGIONS | {
    tear_trough_region.REGION: frozenset({tear_trough_region.TARGET.subregion}),
}
TearTroughRegion = Literal[EyeShapeRegion, "TEAR_TROUGH"]
TearTroughSubregion = Literal[*sorted(set().union(*TEAR_TROUGH_SUBREGIONS.values()))]
MENTOLABIAL_SUBREGIONS = TEAR_TROUGH_SUBREGIONS | {
    mentolabial_region.REGION: frozenset({mentolabial_region.TARGET.subregion}),
}
MentolabialRegion = Literal[TearTroughRegion, "MENTOLABIAL_TRANSITION"]
MentolabialSubregion = Literal[*sorted(set().union(*MENTOLABIAL_SUBREGIONS.values()))]

MOUTH_CORNER_SUBREGIONS = MENTOLABIAL_SUBREGIONS | {
    mouth_corner_region.REGION: frozenset({mouth_corner_region.TARGET.subregion}),
}
MouthCornerRegion = Literal[MentolabialRegion, "MOUTH_CORNER"]
MouthCornerSubregion = Literal[*sorted(set().union(*MOUTH_CORNER_SUBREGIONS.values()))]

PERIORAL_LINES_SUBREGIONS = MOUTH_CORNER_SUBREGIONS | {
    perioral_lines_region.REGION: frozenset({perioral_lines_region.TARGET.subregion}),
}
PerioralLinesRegion = Literal[MouthCornerRegion, "PERIORAL_LINES"]
PerioralLinesSubregion = Literal[*sorted(set().union(*PERIORAL_LINES_SUBREGIONS.values()))]
OralSubregion = Literal[*sorted(set().union(*ORAL_SUBREGIONS.values()))]

MARIONETTE_LINES_SUBREGIONS = PERIORAL_LINES_SUBREGIONS | {
    marionette_lines_region.REGION: frozenset({marionette_lines_region.TARGET.subregion}),
}
MarionetteLinesRegion = Literal[PerioralLinesRegion, "MARIONETTE_LINES"]
MarionetteLinesSubregion = Literal[*sorted(set().union(*MARIONETTE_LINES_SUBREGIONS.values()))]

PERICOMMISSURAL_FULLNESS_SUBREGIONS = MARIONETTE_LINES_SUBREGIONS | {
    pericommissural_fullness_region.REGION: frozenset({pericommissural_fullness_region.TARGET.subregion}),
}
PericommissuralFullnessRegion = Literal[MarionetteLinesRegion, "PERICOMMISSURAL_FULLNESS"]
PericommissuralFullnessSubregion = Literal[*sorted(set().union(*PERICOMMISSURAL_FULLNESS_SUBREGIONS.values()))]

CHEEK_HOLLOW_SUBREGIONS = PERICOMMISSURAL_FULLNESS_SUBREGIONS | {
    cheek_hollow_region.REGION: frozenset({cheek_hollow_region.TARGET.subregion}),
}
CheekHollowRegion = Literal[PericommissuralFullnessRegion, "CHEEK_HOLLOW"]
CheekHollowSubregion = Literal[*sorted(set().union(*CHEEK_HOLLOW_SUBREGIONS.values()))]

MALAR_CREASE_SUBREGIONS = CHEEK_HOLLOW_SUBREGIONS | {
    malar_crease_region.REGION: frozenset({malar_crease_region.TARGET.subregion}),
}
MalarCreaseRegion = Literal[CheekHollowRegion, "MALAR_CREASE"]
MalarCreaseSubregion = Literal[*sorted(set().union(*MALAR_CREASE_SUBREGIONS.values()))]

MALAR_PROFILE_SUBREGIONS = MALAR_CREASE_SUBREGIONS | {
    malar_profile_region.REGION: frozenset({malar_profile_region.TARGET.subregion}),
}
MalarProfileRegion = Literal[MalarCreaseRegion, "MALAR_PROFILE"]
MalarProfileSubregion = Literal[*sorted(set().union(*MALAR_PROFILE_SUBREGIONS.values()))]

FOREHEAD_PROFILE_SUBREGIONS = MALAR_PROFILE_SUBREGIONS | {
    forehead_profile_region.REGION: frozenset({forehead_profile_region.TARGET.subregion}),
}
ForeheadProfileRegion = Literal[MalarProfileRegion, "FOREHEAD_PROFILE"]
ForeheadProfileSubregion = Literal[*sorted(set().union(*FOREHEAD_PROFILE_SUBREGIONS.values()))]

BROW_RIDGE_SUBREGIONS = FOREHEAD_PROFILE_SUBREGIONS | {
    brow_ridge_region.REGION: frozenset({brow_ridge_region.TARGET.subregion}),
}
BrowRidgeRegion = Literal[ForeheadProfileRegion, "BROW_RIDGE"]
BrowRidgeSubregion = Literal[*sorted(set().union(*BROW_RIDGE_SUBREGIONS.values()))]

MANDIBULAR_ANGLE_SUBREGIONS = BROW_RIDGE_SUBREGIONS | {
    mandibular_angle_region.REGION: frozenset({mandibular_angle_region.TARGET.subregion}),
}
MandibularAngleRegion = Literal[BrowRidgeRegion, "MANDIBULAR_ANGLE"]
MandibularAngleSubregion = Literal[*sorted(set().union(*MANDIBULAR_ANGLE_SUBREGIONS.values()))]

PREAURICULAR_TRANSITION_SUBREGIONS = MANDIBULAR_ANGLE_SUBREGIONS | {
    preauricular_transition_region.REGION: frozenset({preauricular_transition_region.TARGET.subregion}),
}
PreauricularTransitionRegion = Literal[MandibularAngleRegion, "PREAURICULAR_TRANSITION"]
PreauricularTransitionSubregion = Literal[*sorted(set().union(*PREAURICULAR_TRANSITION_SUBREGIONS.values()))]

TEMPLE_CONTOUR_SUBREGIONS = PREAURICULAR_TRANSITION_SUBREGIONS | {
    temple_contour_region.REGION: frozenset({temple_contour_region.TARGET.subregion}),
}
TempleContourRegion = Literal[PreauricularTransitionRegion, "TEMPLE_CONTOUR"]
TempleContourSubregion = Literal[*sorted(set().union(*TEMPLE_CONTOUR_SUBREGIONS.values()))]

SKIN_TEXTURE_SUBREGIONS = TEMPLE_CONTOUR_SUBREGIONS | {
    skin_texture_region.REGION: frozenset(skin_texture_region.SUBREGIONS),
}
SkinTextureRegion = Literal[TempleContourRegion, "SKIN_TEXTURE"]
SkinTextureSubregion = Literal[*sorted(set().union(*SKIN_TEXTURE_SUBREGIONS.values()))]
SkinTextureFeature = Literal[MidfaceFeature, "texture"]

INNER_C_SUBREGIONS = SKIN_TEXTURE_SUBREGIONS | {
    inner_c_region.REGION: frozenset({inner_c_region.TARGET.subregion}),
}
InnerCRegion = Literal[SkinTextureRegion, "INNER_C"]
InnerCSubregion = Literal[*sorted(set().union(*INNER_C_SUBREGIONS.values()))]




def require(condition, *, duplicate=False, region_check_rule=None):
    if not condition:
        if duplicate:
            note_duplicate_failure()
        if region_check_rule is not None:
            capture_region_check_failure(region_check_rule)
        raise ValueError("VISION_CONTRACT_INVALID")


def distinct(values):
    require(len(values) == len(set(values)), duplicate=True)


def redacted_error(title):
    return ValidationError.from_exception_data(title, [{
        "type": "value_error", "loc": (), "input": None,
        "ctx": {"error": ValueError("VISION_CONTRACT_INVALID")},
    }])


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True,
                              validate_default=True, revalidate_instances="always")

    def __init__(self, **data):
        try:
            super().__init__(**data)
            return
        except ValidationError as error:
            capture_validation_error(type(self), error, data)
        raise redacted_error(type(self).__name__) from None

    @classmethod
    def model_validate(cls, obj, **kwargs):
        # Reparse even previously constructed instances; model_copy can bypass validation.
        if isinstance(obj, BaseModel):
            obj = obj.model_dump(mode="python", warnings=False)
        try:
            return super().model_validate(obj, **kwargs)
        except ValidationError as error:
            capture_validation_error(cls, error)
        raise redacted_error(cls.__name__) from None

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        try:
            return super().model_validate_json(json_data, **kwargs)
        except ValidationError as error:
            capture_validation_error(cls, error)
        raise redacted_error(cls.__name__) from None

    @model_validator(mode="after")
    def check_fields(self):
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, list):
                for index, item in enumerate(value):
                    require(item not in value[:index], duplicate=True)
        self._check()
        return self

    def _check(self):
        pass


class Declarations(StrictModel):
    processing_consent: bool = False
    transfer_consent: bool = False
    adult_confirmed: bool = False
    photo_source: Literal["self", "authorized_subject", "unknown"] = "unknown"
    same_person_same_session: bool = False


class PhotoMetadata(StrictModel):
    photo_id: Identifier
    declared_view: View
    declared_mirror: Mirror


class AnalysisRequest(StrictModel):
    schema_version: Literal["meijian.vision.v1"]
    requested_regions: Annotated[list[Region], Field(min_length=1, max_length=4)]
    photos: Annotated[list[PhotoMetadata], Field(min_length=1, max_length=3)]
    declarations: Declarations

    def _check(self):
        distinct([p.photo_id for p in self.photos])


class RetakeRequirement(StrictModel):
    _subregions: ClassVar = SUBREGIONS
    region_code: Region
    subregion: Subregion | None
    required_view: View | None
    action_code: Literal["even_lighting", "remove_occlusion", "increase_detail",
                         "add_view", "confirm_orientation", "single_person"]

    def _check(self):
        require(self.subregion is None or self.subregion in self._subregions[self.region_code])


Retakes = Annotated[list[RetakeRequirement], Field(max_length=24)]


class SupportedFeatures(StrictModel):
    subregion: Subregion
    features: Annotated[list[Feature], Field(min_length=1, max_length=5)]


class RegionCheck(StrictModel):
    _allow_unknown_limitation_reason: ClassVar = False
    visibility: Literal["complete", "partial", "none", "unknown"]
    visible_subregions: Annotated[list[Subregion], Field(max_length=3)]
    supported_features: Annotated[list[SupportedFeatures], Field(max_length=3)]
    reason_codes: Reasons

    def _check(self):
        distinct([x.subregion for x in self.supported_features])
        require(all(x.subregion in self.visible_subregions for x in self.supported_features),
                region_check_rule="supported_subregion_visible")
        if self.visibility in {"none", "unknown"}:
            require(not self.visible_subregions and not self.supported_features,
                    region_check_rule="hidden_region_empty")
        else:
            require(bool(self.visible_subregions), region_check_rule="visible_region_nonempty")
        if self.visibility != "complete" and not self._allow_unknown_limitation_reason:
            require(bool(self.reason_codes), region_check_rule="limited_region_reason")


class CandidatePhoto(StrictModel):
    _subregions: ClassVar = SUBREGIONS
    photo_id: Identifier
    face_count: Annotated[int, Field(ge=0, le=20)] | None
    face_assessability: Literal["single_face", "no_face", "multiple_faces", "unknown"]
    observed_view: View
    region_checks: dict[Region, RegionCheck]
    reason_codes: Reasons
    retake_requirements: Retakes

    def _require_photo_relation(self, condition, rule, region=None):
        if not condition and (self._subregions is MENTOLABIAL_SUBREGIONS or self._subregions is MOUTH_CORNER_SUBREGIONS
                              or self._subregions is PERIORAL_LINES_SUBREGIONS
                              or self._subregions is MARIONETTE_LINES_SUBREGIONS
                              or self._subregions is PERICOMMISSURAL_FULLNESS_SUBREGIONS
                              or self._subregions is CHEEK_HOLLOW_SUBREGIONS
                              or self._subregions is MALAR_CREASE_SUBREGIONS
                              or self._subregions is MALAR_PROFILE_SUBREGIONS
                              or self._subregions is FOREHEAD_PROFILE_SUBREGIONS
                              or self._subregions is BROW_RIDGE_SUBREGIONS
                              or self._subregions is MANDIBULAR_ANGLE_SUBREGIONS
                              or self._subregions is PREAURICULAR_TRANSITION_SUBREGIONS
                              or self._subregions is TEMPLE_CONTOUR_SUBREGIONS
                              or self._subregions is SKIN_TEXTURE_SUBREGIONS
                              or self._subregions is INNER_C_SUBREGIONS):
            capabilities = self.region_checks[region].supported_features if region in self.region_checks else ()
            features = tuple(dict.fromkeys(feature for capability in capabilities for feature in capability.features))
            capture_paired_photo_failure(rule, photo_id=self.photo_id, region_code=region,
                observed_view=self.observed_view, supported_features=features)
        require(condition)

    def _check(self):
        count = self.face_count
        expected = ("unknown" if count is None else "no_face" if count == 0
                    else "single_face" if count == 1 else "multiple_faces")
        self._require_photo_relation(self.face_assessability == expected, "photo_face_assessability")
        self._require_photo_relation(set(self.region_checks) == set(self._subregions), "photo_region_keys")
        for region, check in self.region_checks.items():
            self._require_photo_relation(set(check.visible_subregions) <= self._subregions[region],
                                         "photo_subregion_membership", region)
            if check.visibility == "complete":
                self._require_photo_relation(set(check.visible_subregions) == self._subregions[region],
                                             "photo_complete_subregions", region)
            if region in {mentolabial_region.REGION, mouth_corner_region.REGION, perioral_lines_region.REGION,
                          marionette_lines_region.REGION, pericommissural_fullness_region.REGION,
                          cheek_hollow_region.REGION, malar_crease_region.REGION,
                          malar_profile_region.REGION, forehead_profile_region.REGION, brow_ridge_region.REGION, mandibular_angle_region.REGION, preauricular_transition_region.REGION, temple_contour_region.REGION, inner_c_region.REGION} and check.supported_features:
                self._require_photo_relation(mentolabial_region.CAPABILITY_BLOCKERS.isdisjoint(check.reason_codes),
                    "photo_mouth_corner_capability_blocked" if region == mouth_corner_region.REGION
                    else "photo_perioral_lines_capability_blocked" if region == perioral_lines_region.REGION
                    else "photo_marionette_lines_capability_blocked" if region == marionette_lines_region.REGION
                    else "photo_pericommissural_fullness_capability_blocked" if region == pericommissural_fullness_region.REGION
                    else "photo_cheek_hollow_capability_blocked" if region == cheek_hollow_region.REGION
                    else "photo_malar_crease_capability_blocked" if region == malar_crease_region.REGION
                    else "photo_malar_profile_capability_blocked" if region == malar_profile_region.REGION
                    else "photo_forehead_profile_capability_blocked" if region == forehead_profile_region.REGION
                    else "photo_brow_ridge_capability_blocked" if region == brow_ridge_region.REGION
                    else "photo_mandibular_angle_capability_blocked" if region == mandibular_angle_region.REGION
                    else "photo_preauricular_transition_capability_blocked" if region == preauricular_transition_region.REGION
                    else "photo_temple_contour_capability_blocked" if region == temple_contour_region.REGION
                    else "photo_inner_c_capability_blocked" if region == inner_c_region.REGION
                    else "photo_capability_blocked", region)
            if region == skin_texture_region.REGION and check.supported_features:
                supported = {c.subregion for c in check.supported_features}
                blockers = set(check.reason_codes) - {"orientation_unknown"}
                self._require_photo_relation(self.observed_view == "front", "photo_skin_texture_view", region)
                self._require_photo_relation(all(c.features == ["texture"] for c in check.supported_features),
                                             "photo_skin_texture_feature", region)
                self._require_photo_relation(
                    not {"low_detail", "occluded", "quality_limited"}.intersection(self.reason_codes),
                    "photo_skin_texture_photo_limit", region)
                self._require_photo_relation(not blockers or supported != self._subregions[region],
                                             "photo_skin_texture_both_sides_limited", region)
                self._require_photo_relation(blockers <= {"low_detail", "occluded"},
                                             "photo_skin_texture_unsupported_local_limit", region)
            if region == inner_c_region.REGION and check.supported_features:
                self._require_photo_relation(
                    not {"low_detail", "occluded", "quality_limited"}.intersection(self.reason_codes),
                    "photo_inner_c_capability_blocked", region)
            for capability in check.supported_features:
                self._require_photo_relation("texture" not in capability.features or region == skin_texture_region.REGION,
                                             "photo_capability_view_or_feature", region)
                if "relative_projection" in capability.features:
                    self._require_photo_relation(region == "C08" and capability.subregion == "chin",
                                                 "photo_capability_view_or_feature", region)
                if region in ORAL_REGIONS:
                    self._require_photo_relation(capability.features == ["contour"] and self.observed_view == "front",
                                                 "photo_capability_view_or_feature", region)
                if region == jawline_region.REGION:
                    self._require_photo_relation(self.observed_view in jawline_region.VIEWS
                        and capability.features == [jawline_region.TARGETS[capability.subregion][1]],
                        "photo_capability_view_or_feature", region)
                if region in inner_c_region.SINGLE_TARGETS:
                    views = (mentolabial_region.VIEWS if region == mentolabial_region.REGION
                             else malar_profile_region.VIEWS if region == malar_profile_region.REGION
                             else forehead_profile_region.VIEWS if region == forehead_profile_region.REGION
                             else brow_ridge_region.VIEWS if region == brow_ridge_region.REGION
                             else mandibular_angle_region.VIEWS if region == mandibular_angle_region.REGION
                             else preauricular_transition_region.VIEWS if region == preauricular_transition_region.REGION
                             else temple_contour_region.VIEWS if region == temple_contour_region.REGION
                             else inner_c_region.VIEWS if region == inner_c_region.REGION
                             else (midface_regions.VIEW,))
                    self._require_photo_relation(self.observed_view in views
                        and capability.features == [inner_c_region.SINGLE_TARGETS[region].feature],
                        "photo_capability_view_or_feature", region)
                else:
                    self._require_photo_relation("crease" not in capability.features,
                                                 "photo_capability_view_or_feature", region)
            if count != 1:
                self._require_photo_relation(check.visibility in {"none", "unknown"},
                                             "photo_single_face_visibility", region)


class LocalPhotoCheck(StrictModel):
    photo_id: Identifier
    technical_quality: Quality
    quality_reasons: Annotated[list[QualityReason], Field(max_length=6)]
    orientation_status: Orientation

    def _check(self):
        if self.technical_quality != "accepted":
            require(bool(self.quality_reasons))


class PhotoCheck(CandidatePhoto):
    technical_quality: Quality
    quality_reasons: Annotated[list[QualityReason], Field(max_length=6)]
    declared_view: View
    declared_mirror: Mirror
    orientation_status: Orientation

    def _check(self):
        super()._check()
        if self.technical_quality != "accepted":
            require(bool(self.quality_reasons))
        if self.technical_quality == "rejected":
            require(all(c.visibility == "none" for c in self.region_checks.values()))
        if self.orientation_status == "confirmed":
            require(self.declared_view != "unknown" and self.declared_mirror != "unknown")


RegionAssessment = Literal["assessable", "partial", "unassessable", "not_requested"]
RegionConclusion = Literal["candidate_observed", "no_candidate_returned", "undetermined", "not_requested"]


class RegionResult(StrictModel):
    _no_retake_reasons: ClassVar = {"provider_failure", "assessment_incomplete"}
    assessment: RegionAssessment
    conclusion: RegionConclusion
    observation_ids: Ids
    evidence_photo_ids: Ids
    limitations: Reasons
    retake_requirements: Retakes

    def _check(self):
        a, c = self.assessment, self.conclusion
        if 'assessment_incomplete' in self.limitations:
            require(a == 'partial' and c in {'candidate_observed', 'undetermined'}
                    and self.limitations == ['assessment_incomplete'] and not self.retake_requirements)
        require((a, c) in {
            ("assessable", "candidate_observed"), ("partial", "candidate_observed"),
            ("assessable", "no_candidate_returned"), ("partial", "undetermined"),
            ("unassessable", "undetermined"), ("not_requested", "not_requested")})
        if c == "candidate_observed":
            require(bool(self.observation_ids) and bool(self.evidence_photo_ids))
        elif c == "no_candidate_returned":
            require(not self.observation_ids and bool(self.evidence_photo_ids))
        else:
            require(not self.observation_ids and not self.evidence_photo_ids)
        if a == "not_requested":
            require(not self.limitations and not self.retake_requirements)
        elif a in {"partial", "unassessable"}:
            require(bool(self.limitations))
            # Technical failure is not fixed by retaking a photograph.
            require(bool(self.retake_requirements) or
                    len(self.limitations) == 1 and self.limitations[0] in self._no_retake_reasons)


class Evidence(StrictModel):
    photo_id: Identifier
    view: View
    subregion: Subregion


class Observation(StrictModel):
    _subregions: ClassVar = SUBREGIONS
    _appearances: ClassVar = APPEARANCES
    observation_id: Identifier
    region_code: Region
    subregion: Subregion
    side: Literal["left", "right", "bilateral", "midline", "unknown"]
    feature: Feature
    appearance: Appearance
    reference: Literal["lower_lip"] | None
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=3)]
    uncertainty_codes: Annotated[list[Uncertainty], Field(min_length=1, max_length=7)]

    def _check(self):
        require(self.subregion in self._subregions[self.region_code])
        require(self.appearance in self._appearances[self.feature])
        distinct([e.photo_id for e in self.evidence])
        require(all(e.subregion == self.subregion for e in self.evidence))
        if self.feature == "relative_projection":
            require(self.region_code == "C08" and self.reference == "lower_lip")
        else:
            require(self.reference is None)
        if self.feature == "asymmetry":
            require(self.side == "bilateral")
        elif self.subregion in PAIRED:
            require(self.side != "midline")
        else:
            require(self.side in {"midline", "unknown"})

    def semantic_key(self):
        # IDs and uncertainty labels cannot turn the same assertion into a new finding.
        evidence = frozenset((e.photo_id, e.view, e.subregion) for e in self.evidence)
        return (self.region_code, self.subregion, self.side, self.feature,
                self.appearance, self.reference, evidence)


class CandidateData(StrictModel):
    _subregions: ClassVar = SUBREGIONS
    photos: Annotated[list[CandidatePhoto], Field(min_length=1, max_length=3)]
    regions: dict[Region, RegionResult]
    observations: Annotated[list[Observation], Field(max_length=24)]

    def _check(self):
        require(set(self.regions) == set(self._subregions))
        distinct([p.photo_id for p in self.photos])
        distinct([o.observation_id for o in self.observations])
        distinct([o.semantic_key() for o in self.observations])


class Provenance(StrictModel):
    requested_model: Identifier
    resolved_model_revision: Identifier | None
    prompt_version: Identifier
    preprocess_version: Identifier
    validator_version: Identifier


class ResponseError(StrictModel):
    code: Literal["MODEL_NOT_CONFIGURED", "REMOTE_NOT_AUTHORIZED", "PROVIDER_UNVERIFIED",
                  "PROVIDER_PROTOCOL_UNSUPPORTED", "PROVIDER_TIMEOUT", "PROVIDER_ERROR",
                  "MODEL_OUTPUT_INVALID", "RESPONSE_TRUNCATED"]
    retryable: bool


class VisionResponse(StrictModel):
    _subregions: ClassVar = SUBREGIONS
    schema_version: Literal["meijian.vision.v1"]
    request_id: Identifier
    origin: Literal["model_candidate", "synthetic_fixture"]
    remote_api_called: bool
    status: Literal["completed", "partial", "needs_input", "failed", "out_of_scope"]
    photos: Annotated[list[PhotoCheck], Field(min_length=1, max_length=3)]
    regions: dict[Region, RegionResult]
    observations: Annotated[list[Observation], Field(max_length=24)]
    provenance: Provenance
    error: ResponseError | None

    def _check(self):
        require(set(self.regions) == set(self._subregions))
        distinct([p.photo_id for p in self.photos])
        distinct([o.observation_id for o in self.observations])
        distinct([o.semantic_key() for o in self.observations])
        require((self.status == "failed") == (self.error is not None))
        if self.origin == "synthetic_fixture":
            require(not self.remote_api_called)
        if not self.remote_api_called:
            require(self.provenance.resolved_model_revision is None)


class OralAnalysisRequest(AnalysisRequest):
    schema_version: Literal[SCHEMA_VERSION]
    dictionary_version: Literal[DICTIONARY_VERSION] = DICTIONARY_VERSION
    requested_regions: Annotated[list[OralRegion], Field(min_length=6, max_length=6)]
    photos: Annotated[list[PhotoMetadata], Field(min_length=2, max_length=2)]

    def _check(self):
        super()._check()
        require(set(self.requested_regions) == set(ORAL_SUBREGIONS))


class OralRetakeRequirement(RetakeRequirement):
    _subregions = ORAL_SUBREGIONS
    region_code: OralRegion
    subregion: OralSubregion | None


OralRetakes = Annotated[list[OralRetakeRequirement], Field(max_length=24)]


class OralSupportedFeatures(SupportedFeatures):
    subregion: OralSubregion


class OralRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[OralSubregion], Field(max_length=3)]
    supported_features: Annotated[list[OralSupportedFeatures], Field(max_length=3)]


class OralCandidatePhoto(CandidatePhoto):
    _subregions = ORAL_SUBREGIONS
    region_checks: dict[OralRegion, OralRegionCheck]
    retake_requirements: OralRetakes

class OralPhotoCheck(PhotoCheck):
    _subregions = ORAL_SUBREGIONS
    region_checks: dict[OralRegion, OralRegionCheck]
    retake_requirements: OralRetakes


class OralRegionResult(RegionResult):
    retake_requirements: OralRetakes


class OralEvidence(Evidence):
    subregion: OralSubregion


class OralObservation(Observation):
    _subregions = ORAL_SUBREGIONS
    region_code: OralRegion
    subregion: OralSubregion
    evidence: Annotated[list[OralEvidence], Field(min_length=1, max_length=3)]

    def _check(self):
        super()._check()
        if self.region_code in ORAL_REGIONS:
            require(self.feature == "contour")
            require(any(self.subregion == sub and self.appearance in appearances
                        for sub, _, appearances in ORAL_REGIONS[self.region_code][1]))


class OralCandidateData(CandidateData):
    _subregions = ORAL_SUBREGIONS
    photos: Annotated[list[OralCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[OralRegion, OralRegionResult]
    observations: Annotated[list[OralObservation], Field(max_length=24)]


class OralVisionResponse(VisionResponse):
    _subregions = ORAL_SUBREGIONS
    schema_version: Literal[SCHEMA_VERSION]
    dictionary_version: Literal[DICTIONARY_VERSION] = DICTIONARY_VERSION
    photos: Annotated[list[OralPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[OralRegion, OralRegionResult]
    observations: Annotated[list[OralObservation], Field(max_length=24)]


class JawlineAnalysisRequest(AnalysisRequest):
    _subregions: ClassVar = JAWLINE_SUBREGIONS
    schema_version: Literal[jawline_region.SCHEMA_VERSION]
    dictionary_version: Literal[jawline_region.DICTIONARY_VERSION] = jawline_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[JawlineRegion], Field(min_length=7, max_length=7)]
    photos: Annotated[list[PhotoMetadata], Field(min_length=2, max_length=2)]

    def _check(self):
        super()._check()
        require(set(self.requested_regions) == set(self._subregions))
        require([photo.photo_id for photo in self.photos] == ["P01", "P02"])


class JawlineRetakeRequirement(RetakeRequirement):
    _subregions = JAWLINE_SUBREGIONS
    region_code: JawlineRegion
    subregion: JawlineSubregion | None


JawlineRetakes = Annotated[list[JawlineRetakeRequirement], Field(max_length=24)]


class JawlineSupportedFeatures(SupportedFeatures):
    subregion: JawlineSubregion


class JawlineRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[JawlineSubregion], Field(max_length=3)]
    supported_features: Annotated[list[JawlineSupportedFeatures], Field(max_length=3)]


class JawlineCandidatePhoto(CandidatePhoto):
    _subregions = JAWLINE_SUBREGIONS
    region_checks: dict[JawlineRegion, JawlineRegionCheck]
    retake_requirements: JawlineRetakes

class JawlinePhotoCheck(PhotoCheck):
    _subregions = JAWLINE_SUBREGIONS
    region_checks: dict[JawlineRegion, JawlineRegionCheck]
    retake_requirements: JawlineRetakes


class JawlineRegionResult(RegionResult):
    retake_requirements: JawlineRetakes


class JawlineEvidence(Evidence):
    subregion: JawlineSubregion


class JawlineObservation(Observation):
    _subregions = JAWLINE_SUBREGIONS
    region_code: JawlineRegion
    subregion: JawlineSubregion
    evidence: Annotated[list[JawlineEvidence], Field(min_length=1, max_length=3)]

    def _check(self):
        super()._check()
        if self.region_code in ORAL_REGIONS:
            require(self.feature == "contour")
            require(any(self.subregion == sub and self.appearance in appearances
                        for sub, _, appearances in ORAL_REGIONS[self.region_code][1]))
        if self.region_code == jawline_region.REGION:
            _, feature, appearances = jawline_region.TARGETS[self.subregion]
            require(self.side == "unknown" and self.feature == feature and self.appearance in appearances)
            require(len(self.evidence) == 1 and self.evidence[0].view in jawline_region.VIEWS)


class JawlineCandidateData(CandidateData):
    _subregions = JAWLINE_SUBREGIONS
    photos: Annotated[list[JawlineCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[JawlineRegion, JawlineRegionResult]
    observations: Annotated[list[JawlineObservation], Field(max_length=24)]


class JawlineVisionResponse(VisionResponse):
    _subregions = JAWLINE_SUBREGIONS
    schema_version: Literal[jawline_region.SCHEMA_VERSION]
    dictionary_version: Literal[jawline_region.DICTIONARY_VERSION] = jawline_region.DICTIONARY_VERSION
    photos: Annotated[list[JawlinePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[JawlineRegion, JawlineRegionResult]
    observations: Annotated[list[JawlineObservation], Field(max_length=24)]


class MidfaceAnalysisRequest(JawlineAnalysisRequest):
    _subregions = MIDFACE_SUBREGIONS
    schema_version: Literal[midface_regions.SCHEMA_VERSION]
    dictionary_version: Literal[midface_regions.DICTIONARY_VERSION] = midface_regions.DICTIONARY_VERSION
    requested_regions: Annotated[list[MidfaceRegion], Field(min_length=9, max_length=9)]


class MidfaceRetakeRequirement(RetakeRequirement):
    _subregions = MIDFACE_SUBREGIONS
    region_code: MidfaceRegion
    subregion: MidfaceSubregion | None


MidfaceRetakes = Annotated[list[MidfaceRetakeRequirement], Field(max_length=24)]


class MidfaceSupportedFeatures(SupportedFeatures):
    subregion: MidfaceSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class MidfaceRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[MidfaceSubregion], Field(max_length=3)]
    supported_features: Annotated[list[MidfaceSupportedFeatures], Field(max_length=3)]


class MidfaceCandidatePhoto(CandidatePhoto):
    _subregions = MIDFACE_SUBREGIONS
    region_checks: dict[MidfaceRegion, MidfaceRegionCheck]
    retake_requirements: MidfaceRetakes


class MidfacePhotoCheck(PhotoCheck):
    _subregions = MIDFACE_SUBREGIONS
    region_checks: dict[MidfaceRegion, MidfaceRegionCheck]
    retake_requirements: MidfaceRetakes


class MidfaceRegionResult(RegionResult):
    _no_retake_reasons = RegionResult._no_retake_reasons | {"conflicting_views"}
    retake_requirements: MidfaceRetakes


class MidfaceEvidence(Evidence):
    subregion: MidfaceSubregion


class MidfaceObservation(JawlineObservation):
    _subregions = MIDFACE_SUBREGIONS
    _appearances = APPEARANCES | {"crease": {"visible"}}
    region_code: MidfaceRegion
    subregion: MidfaceSubregion
    feature: MidfaceFeature
    appearance: MidfaceAppearance
    evidence: Annotated[list[MidfaceEvidence], Field(min_length=1, max_length=3)]

    def _check(self):
        super()._check()
        target = inner_c_region.SINGLE_TARGETS.get(self.region_code)
        if self.region_code == mentolabial_region.REGION:
            require((self.feature, self.appearance) == (target.feature, target.appearance))
            require(self.side == mentolabial_region.SIDE and len(self.evidence) == 1)
        elif target is None:
            require(self.feature != "crease")
        else:
            require((self.feature, self.appearance) == (target.feature, target.appearance) and self.side == "unknown")
            views = (malar_profile_region.VIEWS if self.region_code == malar_profile_region.REGION
                     else forehead_profile_region.VIEWS if self.region_code == forehead_profile_region.REGION
                     else brow_ridge_region.VIEWS if self.region_code == brow_ridge_region.REGION
                     else mandibular_angle_region.VIEWS if self.region_code == mandibular_angle_region.REGION
                     else preauricular_transition_region.VIEWS if self.region_code == preauricular_transition_region.REGION
                     else temple_contour_region.VIEWS if self.region_code == temple_contour_region.REGION
                     else inner_c_region.VIEWS if self.region_code == inner_c_region.REGION
                     else (midface_regions.VIEW,))
            require(len(self.evidence) == 1 and self.evidence[0].view in views)


class MidfaceCandidateData(CandidateData):
    _subregions = MIDFACE_SUBREGIONS
    photos: Annotated[list[MidfaceCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[MidfaceRegion, MidfaceRegionResult]
    observations: Annotated[list[MidfaceObservation], Field(max_length=24)]


class MidfaceVisionResponse(JawlineVisionResponse):
    _subregions = MIDFACE_SUBREGIONS
    schema_version: Literal[midface_regions.SCHEMA_VERSION]
    dictionary_version: Literal[midface_regions.DICTIONARY_VERSION] = midface_regions.DICTIONARY_VERSION
    photos: Annotated[list[MidfacePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[MidfaceRegion, MidfaceRegionResult]
    observations: Annotated[list[MidfaceObservation], Field(max_length=24)]


class UpperLidAnalysisRequest(JawlineAnalysisRequest):
    _subregions = UPPER_LID_SUBREGIONS
    schema_version: Literal[upper_lid_region.SCHEMA_VERSION]
    dictionary_version: Literal[upper_lid_region.DICTIONARY_VERSION] = upper_lid_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[UpperLidRegion], Field(min_length=10, max_length=10)]


class UpperLidRetakeRequirement(RetakeRequirement):
    _subregions = UPPER_LID_SUBREGIONS
    region_code: UpperLidRegion
    subregion: UpperLidSubregion | None


UpperLidRetakes = Annotated[list[UpperLidRetakeRequirement], Field(max_length=24)]


class UpperLidSupportedFeatures(SupportedFeatures):
    subregion: UpperLidSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class UpperLidRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[UpperLidSubregion], Field(max_length=3)]
    supported_features: Annotated[list[UpperLidSupportedFeatures], Field(max_length=3)]


class UpperLidCandidatePhoto(CandidatePhoto):
    _subregions = UPPER_LID_SUBREGIONS
    region_checks: dict[UpperLidRegion, UpperLidRegionCheck]
    retake_requirements: UpperLidRetakes


class UpperLidPhotoCheck(PhotoCheck):
    _subregions = UPPER_LID_SUBREGIONS
    region_checks: dict[UpperLidRegion, UpperLidRegionCheck]
    retake_requirements: UpperLidRetakes


class UpperLidRegionResult(MidfaceRegionResult):
    retake_requirements: UpperLidRetakes


class UpperLidEvidence(Evidence):
    subregion: UpperLidSubregion


class UpperLidObservation(MidfaceObservation):
    _subregions = UPPER_LID_SUBREGIONS
    region_code: UpperLidRegion
    subregion: UpperLidSubregion
    evidence: Annotated[list[UpperLidEvidence], Field(min_length=1, max_length=3)]


class UpperLidCandidateData(CandidateData):
    _subregions = UPPER_LID_SUBREGIONS
    photos: Annotated[list[UpperLidCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[UpperLidRegion, UpperLidRegionResult]
    observations: Annotated[list[UpperLidObservation], Field(max_length=24)]


class UpperLidVisionResponse(JawlineVisionResponse):
    _subregions = UPPER_LID_SUBREGIONS
    schema_version: Literal[upper_lid_region.SCHEMA_VERSION]
    dictionary_version: Literal[upper_lid_region.DICTIONARY_VERSION] = upper_lid_region.DICTIONARY_VERSION
    photos: Annotated[list[UpperLidPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[UpperLidRegion, UpperLidRegionResult]
    observations: Annotated[list[UpperLidObservation], Field(max_length=24)]


class BrowAnalysisRequest(JawlineAnalysisRequest):
    _subregions = BROW_SUBREGIONS
    schema_version: Literal[brow_region.SCHEMA_VERSION]
    dictionary_version: Literal[brow_region.DICTIONARY_VERSION] = brow_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[BrowRegion], Field(min_length=11, max_length=11)]


class BrowRetakeRequirement(RetakeRequirement):
    _subregions = BROW_SUBREGIONS
    region_code: BrowRegion
    subregion: BrowSubregion | None


BrowRetakes = Annotated[list[BrowRetakeRequirement], Field(max_length=24)]


class BrowSupportedFeatures(SupportedFeatures):
    subregion: BrowSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class BrowRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[BrowSubregion], Field(max_length=3)]
    supported_features: Annotated[list[BrowSupportedFeatures], Field(max_length=3)]


class BrowCandidatePhoto(CandidatePhoto):
    _subregions = BROW_SUBREGIONS
    region_checks: dict[BrowRegion, BrowRegionCheck]
    retake_requirements: BrowRetakes


class BrowPhotoCheck(PhotoCheck):
    _subregions = BROW_SUBREGIONS
    region_checks: dict[BrowRegion, BrowRegionCheck]
    retake_requirements: BrowRetakes


class BrowRegionResult(MidfaceRegionResult):
    retake_requirements: BrowRetakes


class BrowEvidence(Evidence):
    subregion: BrowSubregion


class BrowObservation(MidfaceObservation):
    _subregions = BROW_SUBREGIONS
    region_code: BrowRegion
    subregion: BrowSubregion
    evidence: Annotated[list[BrowEvidence], Field(min_length=1, max_length=3)]


class BrowCandidateData(CandidateData):
    _subregions = BROW_SUBREGIONS
    photos: Annotated[list[BrowCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[BrowRegion, BrowRegionResult]
    observations: Annotated[list[BrowObservation], Field(max_length=24)]


class BrowVisionResponse(JawlineVisionResponse):
    _subregions = BROW_SUBREGIONS
    schema_version: Literal[brow_region.SCHEMA_VERSION]
    dictionary_version: Literal[brow_region.DICTIONARY_VERSION] = brow_region.DICTIONARY_VERSION
    photos: Annotated[list[BrowPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[BrowRegion, BrowRegionResult]
    observations: Annotated[list[BrowObservation], Field(max_length=24)]


class ForeheadAnalysisRequest(JawlineAnalysisRequest):
    _subregions = FOREHEAD_SUBREGIONS
    schema_version: Literal[forehead_region.SCHEMA_VERSION]
    dictionary_version: Literal[forehead_region.DICTIONARY_VERSION] = forehead_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[ForeheadRegion], Field(min_length=12, max_length=12)]


class ForeheadRetakeRequirement(RetakeRequirement):
    _subregions = FOREHEAD_SUBREGIONS
    region_code: ForeheadRegion
    subregion: ForeheadSubregion | None


ForeheadRetakes = Annotated[list[ForeheadRetakeRequirement], Field(max_length=24)]


class ForeheadSupportedFeatures(SupportedFeatures):
    subregion: ForeheadSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class ForeheadRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[ForeheadSubregion], Field(max_length=3)]
    supported_features: Annotated[list[ForeheadSupportedFeatures], Field(max_length=3)]


class ForeheadCandidatePhoto(CandidatePhoto):
    _subregions = FOREHEAD_SUBREGIONS
    region_checks: dict[ForeheadRegion, ForeheadRegionCheck]
    retake_requirements: ForeheadRetakes


class ForeheadPhotoCheck(PhotoCheck):
    _subregions = FOREHEAD_SUBREGIONS
    region_checks: dict[ForeheadRegion, ForeheadRegionCheck]
    retake_requirements: ForeheadRetakes


class ForeheadRegionResult(MidfaceRegionResult):
    retake_requirements: ForeheadRetakes


class ForeheadEvidence(Evidence):
    subregion: ForeheadSubregion


class ForeheadObservation(MidfaceObservation):
    _subregions = FOREHEAD_SUBREGIONS
    region_code: ForeheadRegion
    subregion: ForeheadSubregion
    evidence: Annotated[list[ForeheadEvidence], Field(min_length=1, max_length=3)]


class ForeheadCandidateData(CandidateData):
    _subregions = FOREHEAD_SUBREGIONS
    photos: Annotated[list[ForeheadCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[ForeheadRegion, ForeheadRegionResult]
    observations: Annotated[list[ForeheadObservation], Field(max_length=24)]


class ForeheadVisionResponse(JawlineVisionResponse):
    _subregions = FOREHEAD_SUBREGIONS
    schema_version: Literal[forehead_region.SCHEMA_VERSION]
    dictionary_version: Literal[forehead_region.DICTIONARY_VERSION] = forehead_region.DICTIONARY_VERSION
    photos: Annotated[list[ForeheadPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[ForeheadRegion, ForeheadRegionResult]
    observations: Annotated[list[ForeheadObservation], Field(max_length=24)]


class GlabellaAnalysisRequest(JawlineAnalysisRequest):
    _subregions = GLABELLA_SUBREGIONS
    schema_version: Literal[glabella_region.SCHEMA_VERSION]
    dictionary_version: Literal[glabella_region.DICTIONARY_VERSION] = glabella_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[GlabellaRegion], Field(min_length=13, max_length=13)]


class GlabellaRetakeRequirement(RetakeRequirement):
    _subregions = GLABELLA_SUBREGIONS
    region_code: GlabellaRegion
    subregion: GlabellaSubregion | None


GlabellaRetakes = Annotated[list[GlabellaRetakeRequirement], Field(max_length=24)]


class GlabellaSupportedFeatures(SupportedFeatures):
    subregion: GlabellaSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class GlabellaRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[GlabellaSubregion], Field(max_length=3)]
    supported_features: Annotated[list[GlabellaSupportedFeatures], Field(max_length=3)]


class GlabellaCandidatePhoto(CandidatePhoto):
    _subregions = GLABELLA_SUBREGIONS
    region_checks: dict[GlabellaRegion, GlabellaRegionCheck]
    retake_requirements: GlabellaRetakes


class GlabellaPhotoCheck(PhotoCheck):
    _subregions = GLABELLA_SUBREGIONS
    region_checks: dict[GlabellaRegion, GlabellaRegionCheck]
    retake_requirements: GlabellaRetakes


class GlabellaRegionResult(MidfaceRegionResult):
    retake_requirements: GlabellaRetakes


class GlabellaEvidence(Evidence):
    subregion: GlabellaSubregion


class GlabellaObservation(MidfaceObservation):
    _subregions = GLABELLA_SUBREGIONS
    region_code: GlabellaRegion
    subregion: GlabellaSubregion
    evidence: Annotated[list[GlabellaEvidence], Field(min_length=1, max_length=3)]


class GlabellaCandidateData(CandidateData):
    _subregions = GLABELLA_SUBREGIONS
    photos: Annotated[list[GlabellaCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[GlabellaRegion, GlabellaRegionResult]
    observations: Annotated[list[GlabellaObservation], Field(max_length=24)]


class GlabellaVisionResponse(JawlineVisionResponse):
    _subregions = GLABELLA_SUBREGIONS
    schema_version: Literal[glabella_region.SCHEMA_VERSION]
    dictionary_version: Literal[glabella_region.DICTIONARY_VERSION] = glabella_region.DICTIONARY_VERSION
    photos: Annotated[list[GlabellaPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[GlabellaRegion, GlabellaRegionResult]
    observations: Annotated[list[GlabellaObservation], Field(max_length=24)]


class LateralCanthusAnalysisRequest(JawlineAnalysisRequest):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    schema_version: Literal[lateral_canthus_region.SCHEMA_VERSION]
    dictionary_version: Literal[lateral_canthus_region.DICTIONARY_VERSION] = lateral_canthus_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[LateralCanthusRegion], Field(min_length=14, max_length=14)]


class LateralCanthusRetakeRequirement(RetakeRequirement):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    region_code: LateralCanthusRegion
    subregion: LateralCanthusSubregion | None


LateralCanthusRetakes = Annotated[list[LateralCanthusRetakeRequirement], Field(max_length=24)]
# The pair planner can attach three quality actions per region and one
# additional B07 orientation check to a single photo.
LateralCanthusPhotoRetakes = Annotated[list[LateralCanthusRetakeRequirement],
    Field(max_length=3 * len(LATERAL_CANTHUS_SUBREGIONS) + 1)]


class LateralCanthusSupportedFeatures(SupportedFeatures):
    subregion: LateralCanthusSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class LateralCanthusRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[LateralCanthusSubregion], Field(max_length=3)]
    supported_features: Annotated[list[LateralCanthusSupportedFeatures], Field(max_length=3)]


class LateralCanthusCandidatePhoto(CandidatePhoto):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    region_checks: dict[LateralCanthusRegion, LateralCanthusRegionCheck]
    retake_requirements: LateralCanthusPhotoRetakes


class LateralCanthusPhotoCheck(PhotoCheck):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    region_checks: dict[LateralCanthusRegion, LateralCanthusRegionCheck]
    retake_requirements: LateralCanthusPhotoRetakes


class LateralCanthusRegionResult(MidfaceRegionResult):
    retake_requirements: LateralCanthusRetakes


class LateralCanthusEvidence(Evidence):
    subregion: LateralCanthusSubregion


class LateralCanthusObservation(MidfaceObservation):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    region_code: LateralCanthusRegion
    subregion: LateralCanthusSubregion
    evidence: Annotated[list[LateralCanthusEvidence], Field(min_length=1, max_length=3)]


class LateralCanthusCandidateData(CandidateData):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    photos: Annotated[list[LateralCanthusCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[LateralCanthusRegion, LateralCanthusRegionResult]
    observations: Annotated[list[LateralCanthusObservation], Field(max_length=24)]


class LateralCanthusVisionResponse(JawlineVisionResponse):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    schema_version: Literal[lateral_canthus_region.SCHEMA_VERSION]
    dictionary_version: Literal[lateral_canthus_region.DICTIONARY_VERSION] = lateral_canthus_region.DICTIONARY_VERSION
    photos: Annotated[list[LateralCanthusPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[LateralCanthusRegion, LateralCanthusRegionResult]
    observations: Annotated[list[LateralCanthusObservation], Field(max_length=24)]


class UnderEyeAnalysisRequest(JawlineAnalysisRequest):
    _subregions = UNDER_EYE_SUBREGIONS
    schema_version: Literal[under_eye_region.SCHEMA_VERSION]
    dictionary_version: Literal[under_eye_region.DICTIONARY_VERSION] = under_eye_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[UnderEyeRegion], Field(min_length=15, max_length=15)]


class UnderEyeRetakeRequirement(RetakeRequirement):
    _subregions = UNDER_EYE_SUBREGIONS
    region_code: UnderEyeRegion
    subregion: UnderEyeSubregion | None


UnderEyeRetakes = Annotated[list[UnderEyeRetakeRequirement], Field(max_length=24)]
UnderEyePhotoRetakes = Annotated[list[UnderEyeRetakeRequirement],
    Field(max_length=3 * len(UNDER_EYE_SUBREGIONS) + 1)]


class UnderEyeSupportedFeatures(SupportedFeatures):
    subregion: UnderEyeSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class UnderEyeRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[UnderEyeSubregion], Field(max_length=3)]
    supported_features: Annotated[list[UnderEyeSupportedFeatures], Field(max_length=3)]


class UnderEyeCandidatePhoto(CandidatePhoto):
    _subregions = UNDER_EYE_SUBREGIONS
    region_checks: dict[UnderEyeRegion, UnderEyeRegionCheck]
    retake_requirements: UnderEyePhotoRetakes


class UnderEyePhotoCheck(PhotoCheck):
    _subregions = UNDER_EYE_SUBREGIONS
    region_checks: dict[UnderEyeRegion, UnderEyeRegionCheck]
    retake_requirements: UnderEyePhotoRetakes


class UnderEyeRegionResult(MidfaceRegionResult):
    retake_requirements: UnderEyeRetakes


class UnderEyeEvidence(Evidence):
    subregion: UnderEyeSubregion


class UnderEyeObservation(MidfaceObservation):
    _subregions = UNDER_EYE_SUBREGIONS
    region_code: UnderEyeRegion
    subregion: UnderEyeSubregion
    evidence: Annotated[list[UnderEyeEvidence], Field(min_length=1, max_length=3)]


class UnderEyeCandidateData(CandidateData):
    _subregions = UNDER_EYE_SUBREGIONS
    photos: Annotated[list[UnderEyeCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[UnderEyeRegion, UnderEyeRegionResult]
    observations: Annotated[list[UnderEyeObservation], Field(max_length=24)]


class UnderEyeVisionResponse(JawlineVisionResponse):
    _subregions = UNDER_EYE_SUBREGIONS
    schema_version: Literal[under_eye_region.SCHEMA_VERSION]
    dictionary_version: Literal[under_eye_region.DICTIONARY_VERSION] = under_eye_region.DICTIONARY_VERSION
    photos: Annotated[list[UnderEyePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[UnderEyeRegion, UnderEyeRegionResult]
    observations: Annotated[list[UnderEyeObservation], Field(max_length=24)]


class BrowTailAnalysisRequest(JawlineAnalysisRequest):
    _subregions = BROW_TAIL_SUBREGIONS
    schema_version: Literal[brow_tail_region.SCHEMA_VERSION]
    dictionary_version: Literal[brow_tail_region.DICTIONARY_VERSION] = brow_tail_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[BrowTailRegion], Field(min_length=16, max_length=16)]


class BrowTailRetakeRequirement(RetakeRequirement):
    _subregions = BROW_TAIL_SUBREGIONS
    region_code: BrowTailRegion
    subregion: BrowTailSubregion | None


BrowTailRetakes = Annotated[list[BrowTailRetakeRequirement], Field(max_length=24)]
BrowTailPhotoRetakes = Annotated[list[BrowTailRetakeRequirement],
    Field(max_length=3 * len(BROW_TAIL_SUBREGIONS) + 1)]


class BrowTailSupportedFeatures(SupportedFeatures):
    subregion: BrowTailSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class BrowTailRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[BrowTailSubregion], Field(max_length=3)]
    supported_features: Annotated[list[BrowTailSupportedFeatures], Field(max_length=3)]


class BrowTailCandidatePhoto(CandidatePhoto):
    _subregions = BROW_TAIL_SUBREGIONS
    region_checks: dict[BrowTailRegion, BrowTailRegionCheck]
    retake_requirements: BrowTailPhotoRetakes


class BrowTailPhotoCheck(PhotoCheck):
    _subregions = BROW_TAIL_SUBREGIONS
    region_checks: dict[BrowTailRegion, BrowTailRegionCheck]
    retake_requirements: BrowTailPhotoRetakes


class BrowTailRegionResult(MidfaceRegionResult):
    retake_requirements: BrowTailRetakes


class BrowTailEvidence(Evidence):
    subregion: BrowTailSubregion


class BrowTailObservation(MidfaceObservation):
    _subregions = BROW_TAIL_SUBREGIONS
    region_code: BrowTailRegion
    subregion: BrowTailSubregion
    evidence: Annotated[list[BrowTailEvidence], Field(min_length=1, max_length=3)]


class BrowTailCandidateData(CandidateData):
    _subregions = BROW_TAIL_SUBREGIONS
    photos: Annotated[list[BrowTailCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[BrowTailRegion, BrowTailRegionResult]
    observations: Annotated[list[BrowTailObservation], Field(max_length=24)]


class BrowTailVisionResponse(JawlineVisionResponse):
    _subregions = BROW_TAIL_SUBREGIONS
    schema_version: Literal[brow_tail_region.SCHEMA_VERSION]
    dictionary_version: Literal[brow_tail_region.DICTIONARY_VERSION] = brow_tail_region.DICTIONARY_VERSION
    photos: Annotated[list[BrowTailPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[BrowTailRegion, BrowTailRegionResult]
    observations: Annotated[list[BrowTailObservation], Field(max_length=24)]


class EyeShapeAnalysisRequest(JawlineAnalysisRequest):
    _subregions = EYE_SHAPE_SUBREGIONS
    schema_version: Literal[eye_shape_regions.SCHEMA_VERSION]
    dictionary_version: Literal[eye_shape_regions.DICTIONARY_VERSION] = eye_shape_regions.DICTIONARY_VERSION
    requested_regions: Annotated[list[EyeShapeRegion], Field(min_length=18, max_length=18)]


class EyeShapeRetakeRequirement(RetakeRequirement):
    _subregions = EYE_SHAPE_SUBREGIONS
    region_code: EyeShapeRegion
    subregion: EyeShapeSubregion | None


EyeShapeRetakes = Annotated[list[EyeShapeRetakeRequirement], Field(max_length=24)]
EyeShapePhotoRetakes = Annotated[list[EyeShapeRetakeRequirement],
    Field(max_length=3 * len(EYE_SHAPE_SUBREGIONS) + 1)]


class EyeShapeSupportedFeatures(SupportedFeatures):
    subregion: EyeShapeSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class EyeShapeRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[EyeShapeSubregion], Field(max_length=3)]
    supported_features: Annotated[list[EyeShapeSupportedFeatures], Field(max_length=3)]


class EyeShapeCandidatePhoto(CandidatePhoto):
    _subregions = EYE_SHAPE_SUBREGIONS
    region_checks: dict[EyeShapeRegion, EyeShapeRegionCheck]
    retake_requirements: EyeShapePhotoRetakes


class EyeShapePhotoCheck(PhotoCheck):
    _subregions = EYE_SHAPE_SUBREGIONS
    region_checks: dict[EyeShapeRegion, EyeShapeRegionCheck]
    retake_requirements: EyeShapePhotoRetakes


class EyeShapeRegionResult(MidfaceRegionResult):
    retake_requirements: EyeShapeRetakes


class EyeShapeEvidence(Evidence):
    subregion: EyeShapeSubregion


class EyeShapeObservation(MidfaceObservation):
    _subregions = EYE_SHAPE_SUBREGIONS
    region_code: EyeShapeRegion
    subregion: EyeShapeSubregion
    evidence: Annotated[list[EyeShapeEvidence], Field(min_length=1, max_length=3)]


class EyeShapeCandidateData(CandidateData):
    _subregions = EYE_SHAPE_SUBREGIONS
    photos: Annotated[list[EyeShapeCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[EyeShapeRegion, EyeShapeRegionResult]
    observations: Annotated[list[EyeShapeObservation], Field(max_length=24)]


class EyeShapeVisionResponse(JawlineVisionResponse):
    _subregions = EYE_SHAPE_SUBREGIONS
    schema_version: Literal[eye_shape_regions.SCHEMA_VERSION]
    dictionary_version: Literal[eye_shape_regions.DICTIONARY_VERSION] = eye_shape_regions.DICTIONARY_VERSION
    photos: Annotated[list[EyeShapePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[EyeShapeRegion, EyeShapeRegionResult]
    observations: Annotated[list[EyeShapeObservation], Field(max_length=24)]


class TearTroughAnalysisRequest(JawlineAnalysisRequest):
    _subregions = TEAR_TROUGH_SUBREGIONS
    schema_version: Literal[tear_trough_region.SCHEMA_VERSION]
    dictionary_version: Literal[tear_trough_region.DICTIONARY_VERSION] = tear_trough_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[TearTroughRegion], Field(min_length=19, max_length=19)]


class TearTroughRetakeRequirement(RetakeRequirement):
    _subregions = TEAR_TROUGH_SUBREGIONS
    region_code: TearTroughRegion
    subregion: TearTroughSubregion | None


TearTroughRetakes = Annotated[list[TearTroughRetakeRequirement], Field(max_length=24)]
TearTroughPhotoRetakes = Annotated[list[TearTroughRetakeRequirement],
    Field(max_length=3 * len(TEAR_TROUGH_SUBREGIONS) + 1)]


class TearTroughSupportedFeatures(SupportedFeatures):
    subregion: TearTroughSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class TearTroughRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[TearTroughSubregion], Field(max_length=3)]
    supported_features: Annotated[list[TearTroughSupportedFeatures], Field(max_length=3)]


class TearTroughCandidatePhoto(CandidatePhoto):
    _subregions = TEAR_TROUGH_SUBREGIONS
    region_checks: dict[TearTroughRegion, TearTroughRegionCheck]
    retake_requirements: TearTroughPhotoRetakes


class TearTroughPhotoCheck(PhotoCheck):
    _subregions = TEAR_TROUGH_SUBREGIONS
    region_checks: dict[TearTroughRegion, TearTroughRegionCheck]
    retake_requirements: TearTroughPhotoRetakes


class TearTroughRegionResult(MidfaceRegionResult):
    retake_requirements: TearTroughRetakes


class TearTroughEvidence(Evidence):
    subregion: TearTroughSubregion


class TearTroughObservation(MidfaceObservation):
    _subregions = TEAR_TROUGH_SUBREGIONS
    region_code: TearTroughRegion
    subregion: TearTroughSubregion
    evidence: Annotated[list[TearTroughEvidence], Field(min_length=1, max_length=3)]


class TearTroughCandidateData(CandidateData):
    _subregions = TEAR_TROUGH_SUBREGIONS
    photos: Annotated[list[TearTroughCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[TearTroughRegion, TearTroughRegionResult]
    observations: Annotated[list[TearTroughObservation], Field(max_length=24)]


class TearTroughVisionResponse(JawlineVisionResponse):
    _subregions = TEAR_TROUGH_SUBREGIONS
    schema_version: Literal[tear_trough_region.SCHEMA_VERSION]
    dictionary_version: Literal[tear_trough_region.DICTIONARY_VERSION] = tear_trough_region.DICTIONARY_VERSION
    photos: Annotated[list[TearTroughPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[TearTroughRegion, TearTroughRegionResult]
    observations: Annotated[list[TearTroughObservation], Field(max_length=24)]


class MentolabialAnalysisRequest(JawlineAnalysisRequest):
    _subregions = MENTOLABIAL_SUBREGIONS
    schema_version: Literal[mentolabial_region.SCHEMA_VERSION]
    dictionary_version: Literal[mentolabial_region.DICTIONARY_VERSION] = mentolabial_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[MentolabialRegion], Field(min_length=20, max_length=20)]


class MentolabialRetakeRequirement(RetakeRequirement):
    _subregions = MENTOLABIAL_SUBREGIONS
    region_code: MentolabialRegion
    subregion: MentolabialSubregion | None


MentolabialRetakes = Annotated[list[MentolabialRetakeRequirement], Field(max_length=24)]
MentolabialPhotoRetakes = Annotated[list[MentolabialRetakeRequirement],
    Field(max_length=3 * len(MENTOLABIAL_SUBREGIONS) + 1)]


class MentolabialSupportedFeatures(SupportedFeatures):
    subregion: MentolabialSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class MentolabialRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[MentolabialSubregion], Field(max_length=3)]
    supported_features: Annotated[list[MentolabialSupportedFeatures], Field(max_length=3)]


class MentolabialCandidatePhoto(CandidatePhoto):
    _subregions = MENTOLABIAL_SUBREGIONS
    region_checks: dict[MentolabialRegion, MentolabialRegionCheck]
    retake_requirements: MentolabialPhotoRetakes


class MentolabialPhotoCheck(PhotoCheck):
    _subregions = MENTOLABIAL_SUBREGIONS
    region_checks: dict[MentolabialRegion, MentolabialRegionCheck]
    retake_requirements: MentolabialPhotoRetakes


class MentolabialRegionResult(MidfaceRegionResult):
    retake_requirements: MentolabialRetakes


class MentolabialEvidence(Evidence):
    subregion: MentolabialSubregion


class MentolabialObservation(MidfaceObservation):
    _subregions = MENTOLABIAL_SUBREGIONS
    region_code: MentolabialRegion
    subregion: MentolabialSubregion
    evidence: Annotated[list[MentolabialEvidence], Field(min_length=1, max_length=3)]


class MentolabialCandidateData(CandidateData):
    _subregions = MENTOLABIAL_SUBREGIONS
    photos: Annotated[list[MentolabialCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[MentolabialRegion, MentolabialRegionResult]
    observations: Annotated[list[MentolabialObservation], Field(max_length=24)]


class MentolabialVisionResponse(JawlineVisionResponse):
    _subregions = MENTOLABIAL_SUBREGIONS
    schema_version: Literal[mentolabial_region.SCHEMA_VERSION]
    dictionary_version: Literal[mentolabial_region.DICTIONARY_VERSION] = mentolabial_region.DICTIONARY_VERSION
    photos: Annotated[list[MentolabialPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[MentolabialRegion, MentolabialRegionResult]
    observations: Annotated[list[MentolabialObservation], Field(max_length=24)]


class MouthCornerAnalysisRequest(JawlineAnalysisRequest):
    _subregions = MOUTH_CORNER_SUBREGIONS
    schema_version: Literal[mouth_corner_region.SCHEMA_VERSION]
    dictionary_version: Literal[mouth_corner_region.DICTIONARY_VERSION] = mouth_corner_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[MouthCornerRegion], Field(min_length=21, max_length=21)]


class MouthCornerRetakeRequirement(RetakeRequirement):
    _subregions = MOUTH_CORNER_SUBREGIONS
    region_code: MouthCornerRegion
    subregion: MouthCornerSubregion | None


MouthCornerRetakes = Annotated[list[MouthCornerRetakeRequirement], Field(max_length=24)]
MouthCornerPhotoRetakes = Annotated[list[MouthCornerRetakeRequirement],
    Field(max_length=3 * len(MOUTH_CORNER_SUBREGIONS) + 1)]


class MouthCornerSupportedFeatures(SupportedFeatures):
    subregion: MouthCornerSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class MouthCornerRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[MouthCornerSubregion], Field(max_length=3)]
    supported_features: Annotated[list[MouthCornerSupportedFeatures], Field(max_length=3)]


class MouthCornerCandidatePhoto(CandidatePhoto):
    _subregions = MOUTH_CORNER_SUBREGIONS
    region_checks: dict[MouthCornerRegion, MouthCornerRegionCheck]
    retake_requirements: MouthCornerPhotoRetakes


class MouthCornerPhotoCheck(PhotoCheck):
    _subregions = MOUTH_CORNER_SUBREGIONS
    region_checks: dict[MouthCornerRegion, MouthCornerRegionCheck]
    retake_requirements: MouthCornerPhotoRetakes


class MouthCornerRegionResult(MidfaceRegionResult):
    retake_requirements: MouthCornerRetakes


class MouthCornerEvidence(Evidence):
    subregion: MouthCornerSubregion


class MouthCornerObservation(MidfaceObservation):
    _visible_contour_regions: ClassVar = frozenset({mouth_corner_region.REGION})
    _appearances = MidfaceObservation._appearances | {"contour": APPEARANCES["contour"] | {"visible"}}
    _subregions = MOUTH_CORNER_SUBREGIONS
    region_code: MouthCornerRegion
    subregion: MouthCornerSubregion
    evidence: Annotated[list[MouthCornerEvidence], Field(min_length=1, max_length=3)]


    def _check(self):
        super()._check()
        if self.feature == "contour" and self.appearance == "visible":
            require(self.region_code in self._visible_contour_regions)


class MouthCornerCandidateData(CandidateData):
    _subregions = MOUTH_CORNER_SUBREGIONS
    photos: Annotated[list[MouthCornerCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[MouthCornerRegion, MouthCornerRegionResult]
    observations: Annotated[list[MouthCornerObservation], Field(max_length=24)]


class MouthCornerVisionResponse(JawlineVisionResponse):
    _subregions = MOUTH_CORNER_SUBREGIONS
    schema_version: Literal[mouth_corner_region.SCHEMA_VERSION]
    dictionary_version: Literal[mouth_corner_region.DICTIONARY_VERSION] = mouth_corner_region.DICTIONARY_VERSION
    photos: Annotated[list[MouthCornerPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[MouthCornerRegion, MouthCornerRegionResult]
    observations: Annotated[list[MouthCornerObservation], Field(max_length=24)]


class PerioralLinesAnalysisRequest(JawlineAnalysisRequest):
    _subregions = PERIORAL_LINES_SUBREGIONS
    schema_version: Literal[perioral_lines_region.SCHEMA_VERSION]
    dictionary_version: Literal[perioral_lines_region.DICTIONARY_VERSION] = perioral_lines_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[PerioralLinesRegion], Field(min_length=22, max_length=22)]


class PerioralLinesRetakeRequirement(RetakeRequirement):
    _subregions = PERIORAL_LINES_SUBREGIONS
    region_code: PerioralLinesRegion
    subregion: PerioralLinesSubregion | None


PerioralLinesRetakes = Annotated[list[PerioralLinesRetakeRequirement], Field(max_length=24)]
PerioralLinesPhotoRetakes = Annotated[list[PerioralLinesRetakeRequirement],
    Field(max_length=3 * len(PERIORAL_LINES_SUBREGIONS) + 1)]


class PerioralLinesSupportedFeatures(SupportedFeatures):
    subregion: PerioralLinesSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class PerioralLinesRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[PerioralLinesSubregion], Field(max_length=3)]
    supported_features: Annotated[list[PerioralLinesSupportedFeatures], Field(max_length=3)]


class PerioralLinesCandidatePhoto(CandidatePhoto):
    _subregions = PERIORAL_LINES_SUBREGIONS
    region_checks: dict[PerioralLinesRegion, PerioralLinesRegionCheck]
    retake_requirements: PerioralLinesPhotoRetakes


class PerioralLinesPhotoCheck(PhotoCheck):
    _subregions = PERIORAL_LINES_SUBREGIONS
    region_checks: dict[PerioralLinesRegion, PerioralLinesRegionCheck]
    retake_requirements: PerioralLinesPhotoRetakes


class PerioralLinesRegionResult(MidfaceRegionResult):
    retake_requirements: PerioralLinesRetakes


class PerioralLinesEvidence(Evidence):
    subregion: PerioralLinesSubregion


class PerioralLinesObservation(MouthCornerObservation):
    _subregions = PERIORAL_LINES_SUBREGIONS
    region_code: PerioralLinesRegion
    subregion: PerioralLinesSubregion
    evidence: Annotated[list[PerioralLinesEvidence], Field(min_length=1, max_length=3)]


PerioralLinesObservations = Annotated[
    list[PerioralLinesObservation], Field(max_length=perioral_lines_region.MAX_OBSERVATIONS)]


class PerioralLinesCandidateData(CandidateData):
    _subregions = PERIORAL_LINES_SUBREGIONS
    photos: Annotated[list[PerioralLinesCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[PerioralLinesRegion, PerioralLinesRegionResult]
    observations: PerioralLinesObservations


class PerioralLinesVisionResponse(JawlineVisionResponse):
    _subregions = PERIORAL_LINES_SUBREGIONS
    schema_version: Literal[perioral_lines_region.SCHEMA_VERSION]
    dictionary_version: Literal[perioral_lines_region.DICTIONARY_VERSION] = perioral_lines_region.DICTIONARY_VERSION
    photos: Annotated[list[PerioralLinesPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[PerioralLinesRegion, PerioralLinesRegionResult]
    observations: PerioralLinesObservations


class MarionetteLinesAnalysisRequest(JawlineAnalysisRequest):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    schema_version: Literal[marionette_lines_region.SCHEMA_VERSION]
    dictionary_version: Literal[marionette_lines_region.DICTIONARY_VERSION] = marionette_lines_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[MarionetteLinesRegion], Field(min_length=23, max_length=23)]


class MarionetteLinesRetakeRequirement(RetakeRequirement):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    region_code: MarionetteLinesRegion
    subregion: MarionetteLinesSubregion | None


MarionetteLinesRetakes = Annotated[list[MarionetteLinesRetakeRequirement], Field(max_length=24)]
MarionetteLinesPhotoRetakes = Annotated[list[MarionetteLinesRetakeRequirement],
    Field(max_length=3 * len(MARIONETTE_LINES_SUBREGIONS) + 1)]


class MarionetteLinesSupportedFeatures(SupportedFeatures):
    subregion: MarionetteLinesSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class MarionetteLinesRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[MarionetteLinesSubregion], Field(max_length=3)]
    supported_features: Annotated[list[MarionetteLinesSupportedFeatures], Field(max_length=3)]


class MarionetteLinesCandidatePhoto(CandidatePhoto):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    region_checks: dict[MarionetteLinesRegion, MarionetteLinesRegionCheck]
    retake_requirements: MarionetteLinesPhotoRetakes


class MarionetteLinesPhotoCheck(PhotoCheck):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    region_checks: dict[MarionetteLinesRegion, MarionetteLinesRegionCheck]
    retake_requirements: MarionetteLinesPhotoRetakes


class MarionetteLinesRegionResult(MidfaceRegionResult):
    retake_requirements: MarionetteLinesRetakes


class MarionetteLinesEvidence(Evidence):
    subregion: MarionetteLinesSubregion


class MarionetteLinesObservation(MouthCornerObservation):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    region_code: MarionetteLinesRegion
    subregion: MarionetteLinesSubregion
    evidence: Annotated[list[MarionetteLinesEvidence], Field(min_length=1, max_length=3)]


MarionetteLinesObservations = Annotated[
    list[MarionetteLinesObservation], Field(max_length=marionette_lines_region.MAX_OBSERVATIONS)]


class MarionetteLinesCandidateData(CandidateData):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    photos: Annotated[list[MarionetteLinesCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[MarionetteLinesRegion, MarionetteLinesRegionResult]
    observations: MarionetteLinesObservations


class MarionetteLinesVisionResponse(JawlineVisionResponse):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    schema_version: Literal[marionette_lines_region.SCHEMA_VERSION]
    dictionary_version: Literal[marionette_lines_region.DICTIONARY_VERSION] = marionette_lines_region.DICTIONARY_VERSION
    photos: Annotated[list[MarionetteLinesPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[MarionetteLinesRegion, MarionetteLinesRegionResult]
    observations: MarionetteLinesObservations


class PericommissuralFullnessAnalysisRequest(JawlineAnalysisRequest):
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    schema_version: Literal[pericommissural_fullness_region.SCHEMA_VERSION]
    dictionary_version: Literal[pericommissural_fullness_region.DICTIONARY_VERSION] = pericommissural_fullness_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[PericommissuralFullnessRegion], Field(min_length=24, max_length=24)]


class PericommissuralFullnessRetakeRequirement(RetakeRequirement):
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    region_code: PericommissuralFullnessRegion
    subregion: PericommissuralFullnessSubregion | None


PericommissuralFullnessRetakes = Annotated[list[PericommissuralFullnessRetakeRequirement], Field(max_length=24)]
PericommissuralFullnessPhotoRetakes = Annotated[list[PericommissuralFullnessRetakeRequirement],
    Field(max_length=3 * len(PERICOMMISSURAL_FULLNESS_SUBREGIONS) + 1)]


class PericommissuralFullnessSupportedFeatures(SupportedFeatures):
    subregion: PericommissuralFullnessSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class PericommissuralFullnessRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[PericommissuralFullnessSubregion], Field(max_length=3)]
    supported_features: Annotated[list[PericommissuralFullnessSupportedFeatures], Field(max_length=3)]


class PericommissuralFullnessCandidatePhoto(CandidatePhoto):
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    region_checks: dict[PericommissuralFullnessRegion, PericommissuralFullnessRegionCheck]
    retake_requirements: PericommissuralFullnessPhotoRetakes


class PericommissuralFullnessPhotoCheck(PhotoCheck):
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    region_checks: dict[PericommissuralFullnessRegion, PericommissuralFullnessRegionCheck]
    retake_requirements: PericommissuralFullnessPhotoRetakes


class PericommissuralFullnessRegionResult(MidfaceRegionResult):
    retake_requirements: PericommissuralFullnessRetakes


class PericommissuralFullnessEvidence(Evidence):
    subregion: PericommissuralFullnessSubregion


class PericommissuralFullnessObservation(MouthCornerObservation):
    _visible_contour_regions = MouthCornerObservation._visible_contour_regions | {pericommissural_fullness_region.REGION}
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    region_code: PericommissuralFullnessRegion
    subregion: PericommissuralFullnessSubregion
    evidence: Annotated[list[PericommissuralFullnessEvidence], Field(min_length=1, max_length=3)]


PericommissuralFullnessObservations = Annotated[
    list[PericommissuralFullnessObservation], Field(max_length=pericommissural_fullness_region.MAX_OBSERVATIONS)]


class PericommissuralFullnessCandidateData(CandidateData):
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    photos: Annotated[list[PericommissuralFullnessCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[PericommissuralFullnessRegion, PericommissuralFullnessRegionResult]
    observations: PericommissuralFullnessObservations


class PericommissuralFullnessVisionResponse(JawlineVisionResponse):
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    schema_version: Literal[pericommissural_fullness_region.SCHEMA_VERSION]
    dictionary_version: Literal[pericommissural_fullness_region.DICTIONARY_VERSION] = pericommissural_fullness_region.DICTIONARY_VERSION
    photos: Annotated[list[PericommissuralFullnessPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[PericommissuralFullnessRegion, PericommissuralFullnessRegionResult]
    observations: PericommissuralFullnessObservations


class CheekHollowAnalysisRequest(JawlineAnalysisRequest):
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    schema_version: Literal[cheek_hollow_region.SCHEMA_VERSION]
    dictionary_version: Literal[cheek_hollow_region.DICTIONARY_VERSION] = cheek_hollow_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[CheekHollowRegion], Field(min_length=25, max_length=25)]


class CheekHollowRetakeRequirement(RetakeRequirement):
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    region_code: CheekHollowRegion
    subregion: CheekHollowSubregion | None


CheekHollowRetakes = Annotated[list[CheekHollowRetakeRequirement], Field(max_length=24)]
CheekHollowPhotoRetakes = Annotated[list[CheekHollowRetakeRequirement],
    Field(max_length=3 * len(CHEEK_HOLLOW_SUBREGIONS) + 1)]


class CheekHollowSupportedFeatures(SupportedFeatures):
    subregion: CheekHollowSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class CheekHollowRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[CheekHollowSubregion], Field(max_length=3)]
    supported_features: Annotated[list[CheekHollowSupportedFeatures], Field(max_length=3)]


class CheekHollowCandidatePhoto(CandidatePhoto):
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    region_checks: dict[CheekHollowRegion, CheekHollowRegionCheck]
    retake_requirements: CheekHollowPhotoRetakes


class CheekHollowPhotoCheck(PhotoCheck):
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    region_checks: dict[CheekHollowRegion, CheekHollowRegionCheck]
    retake_requirements: CheekHollowPhotoRetakes


class CheekHollowRegionResult(MidfaceRegionResult):
    retake_requirements: CheekHollowRetakes


class CheekHollowEvidence(Evidence):
    subregion: CheekHollowSubregion


class CheekHollowObservation(PericommissuralFullnessObservation):
    _appearances = PericommissuralFullnessObservation._appearances | {
        "contour": PericommissuralFullnessObservation._appearances["contour"] | {"inward"},
    }
    appearance: Literal[MidfaceAppearance, "inward"]
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    region_code: CheekHollowRegion
    subregion: CheekHollowSubregion
    evidence: Annotated[list[CheekHollowEvidence], Field(min_length=1, max_length=3)]

    def _check(self):
        super()._check()
        if self.appearance == "inward":
            require(self.region_code == cheek_hollow_region.REGION)


CheekHollowObservations = Annotated[
    list[CheekHollowObservation], Field(max_length=cheek_hollow_region.MAX_OBSERVATIONS)]


class CheekHollowCandidateData(CandidateData):
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    photos: Annotated[list[CheekHollowCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[CheekHollowRegion, CheekHollowRegionResult]
    observations: CheekHollowObservations


class CheekHollowVisionResponse(JawlineVisionResponse):
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    schema_version: Literal[cheek_hollow_region.SCHEMA_VERSION]
    dictionary_version: Literal[cheek_hollow_region.DICTIONARY_VERSION] = cheek_hollow_region.DICTIONARY_VERSION
    photos: Annotated[list[CheekHollowPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[CheekHollowRegion, CheekHollowRegionResult]
    observations: CheekHollowObservations


class MalarCreaseAnalysisRequest(JawlineAnalysisRequest):
    _subregions = MALAR_CREASE_SUBREGIONS
    schema_version: Literal[malar_crease_region.SCHEMA_VERSION]
    dictionary_version: Literal[malar_crease_region.DICTIONARY_VERSION] = malar_crease_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[MalarCreaseRegion], Field(min_length=26, max_length=26)]


class MalarCreaseRetakeRequirement(RetakeRequirement):
    _subregions = MALAR_CREASE_SUBREGIONS
    region_code: MalarCreaseRegion
    subregion: MalarCreaseSubregion | None


MalarCreaseRetakes = Annotated[list[MalarCreaseRetakeRequirement], Field(max_length=24)]
MalarCreasePhotoRetakes = Annotated[list[MalarCreaseRetakeRequirement],
    Field(max_length=3 * len(MALAR_CREASE_SUBREGIONS) + 1)]


class MalarCreaseSupportedFeatures(SupportedFeatures):
    subregion: MalarCreaseSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class MalarCreaseRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[MalarCreaseSubregion], Field(max_length=3)]
    supported_features: Annotated[list[MalarCreaseSupportedFeatures], Field(max_length=3)]


class MalarCreaseCandidatePhoto(CandidatePhoto):
    _subregions = MALAR_CREASE_SUBREGIONS
    region_checks: dict[MalarCreaseRegion, MalarCreaseRegionCheck]
    retake_requirements: MalarCreasePhotoRetakes


class MalarCreasePhotoCheck(PhotoCheck):
    _subregions = MALAR_CREASE_SUBREGIONS
    region_checks: dict[MalarCreaseRegion, MalarCreaseRegionCheck]
    retake_requirements: MalarCreasePhotoRetakes


class MalarCreaseRegionResult(MidfaceRegionResult):
    retake_requirements: MalarCreaseRetakes


class MalarCreaseEvidence(Evidence):
    subregion: MalarCreaseSubregion


class MalarCreaseObservation(CheekHollowObservation):
    _subregions = MALAR_CREASE_SUBREGIONS
    region_code: MalarCreaseRegion
    subregion: MalarCreaseSubregion
    evidence: Annotated[list[MalarCreaseEvidence], Field(min_length=1, max_length=3)]


MalarCreaseObservations = Annotated[
    list[MalarCreaseObservation], Field(max_length=malar_crease_region.MAX_OBSERVATIONS)]


class MalarCreaseCandidateData(CandidateData):
    _subregions = MALAR_CREASE_SUBREGIONS
    photos: Annotated[list[MalarCreaseCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[MalarCreaseRegion, MalarCreaseRegionResult]
    observations: MalarCreaseObservations


class MalarCreaseVisionResponse(JawlineVisionResponse):
    _subregions = MALAR_CREASE_SUBREGIONS
    schema_version: Literal[malar_crease_region.SCHEMA_VERSION]
    dictionary_version: Literal[malar_crease_region.DICTIONARY_VERSION] = malar_crease_region.DICTIONARY_VERSION
    photos: Annotated[list[MalarCreasePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[MalarCreaseRegion, MalarCreaseRegionResult]
    observations: MalarCreaseObservations


class MalarProfileAnalysisRequest(JawlineAnalysisRequest):
    _subregions = MALAR_PROFILE_SUBREGIONS
    schema_version: Literal[malar_profile_region.SCHEMA_VERSION]
    dictionary_version: Literal[malar_profile_region.DICTIONARY_VERSION] = malar_profile_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[MalarProfileRegion], Field(min_length=27, max_length=27)]


class MalarProfileRetakeRequirement(RetakeRequirement):
    _subregions = MALAR_PROFILE_SUBREGIONS
    region_code: MalarProfileRegion
    subregion: MalarProfileSubregion | None


MalarProfileRetakes = Annotated[list[MalarProfileRetakeRequirement], Field(max_length=24)]
MalarProfilePhotoRetakes = Annotated[list[MalarProfileRetakeRequirement],
    Field(max_length=3 * len(MALAR_PROFILE_SUBREGIONS) + 1)]


class MalarProfileSupportedFeatures(SupportedFeatures):
    subregion: MalarProfileSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class MalarProfileRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[MalarProfileSubregion], Field(max_length=3)]
    supported_features: Annotated[list[MalarProfileSupportedFeatures], Field(max_length=3)]


class MalarProfileCandidatePhoto(CandidatePhoto):
    _subregions = MALAR_PROFILE_SUBREGIONS
    region_checks: dict[MalarProfileRegion, MalarProfileRegionCheck]
    retake_requirements: MalarProfilePhotoRetakes


class MalarProfilePhotoCheck(PhotoCheck):
    _subregions = MALAR_PROFILE_SUBREGIONS
    region_checks: dict[MalarProfileRegion, MalarProfileRegionCheck]
    retake_requirements: MalarProfilePhotoRetakes


class MalarProfileRegionResult(MidfaceRegionResult):
    retake_requirements: MalarProfileRetakes


class MalarProfileEvidence(Evidence):
    subregion: MalarProfileSubregion


class MalarProfileObservation(MalarCreaseObservation):
    _visible_contour_regions = MalarCreaseObservation._visible_contour_regions | {malar_profile_region.REGION}
    _subregions = MALAR_PROFILE_SUBREGIONS
    region_code: MalarProfileRegion
    subregion: MalarProfileSubregion
    evidence: Annotated[list[MalarProfileEvidence], Field(min_length=1, max_length=3)]


MalarProfileObservations = Annotated[
    list[MalarProfileObservation], Field(max_length=malar_profile_region.MAX_OBSERVATIONS)]


class MalarProfileCandidateData(CandidateData):
    _subregions = MALAR_PROFILE_SUBREGIONS
    photos: Annotated[list[MalarProfileCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[MalarProfileRegion, MalarProfileRegionResult]
    observations: MalarProfileObservations


class MalarProfileVisionResponse(JawlineVisionResponse):
    _subregions = MALAR_PROFILE_SUBREGIONS
    schema_version: Literal[malar_profile_region.SCHEMA_VERSION]
    dictionary_version: Literal[malar_profile_region.DICTIONARY_VERSION] = malar_profile_region.DICTIONARY_VERSION
    photos: Annotated[list[MalarProfilePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[MalarProfileRegion, MalarProfileRegionResult]
    observations: MalarProfileObservations


class ForeheadProfileAnalysisRequest(JawlineAnalysisRequest):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    schema_version: Literal[forehead_profile_region.SCHEMA_VERSION]
    dictionary_version: Literal[forehead_profile_region.DICTIONARY_VERSION] = forehead_profile_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[ForeheadProfileRegion], Field(min_length=28, max_length=28)]


class ForeheadProfileRetakeRequirement(RetakeRequirement):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    region_code: ForeheadProfileRegion
    subregion: ForeheadProfileSubregion | None


ForeheadProfileRetakes = Annotated[list[ForeheadProfileRetakeRequirement], Field(max_length=24)]
ForeheadProfilePhotoRetakes = Annotated[list[ForeheadProfileRetakeRequirement],
    Field(max_length=3 * len(FOREHEAD_PROFILE_SUBREGIONS) + 1)]


class ForeheadProfileSupportedFeatures(SupportedFeatures):
    subregion: ForeheadProfileSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class ForeheadProfileRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[ForeheadProfileSubregion], Field(max_length=3)]
    supported_features: Annotated[list[ForeheadProfileSupportedFeatures], Field(max_length=3)]


class ForeheadProfileCandidatePhoto(CandidatePhoto):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    region_checks: dict[ForeheadProfileRegion, ForeheadProfileRegionCheck]
    retake_requirements: ForeheadProfilePhotoRetakes


class ForeheadProfilePhotoCheck(PhotoCheck):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    region_checks: dict[ForeheadProfileRegion, ForeheadProfileRegionCheck]
    retake_requirements: ForeheadProfilePhotoRetakes


class ForeheadProfileRegionResult(MidfaceRegionResult):
    retake_requirements: ForeheadProfileRetakes


class ForeheadProfileEvidence(Evidence):
    subregion: ForeheadProfileSubregion


class ForeheadProfileObservation(MalarProfileObservation):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    region_code: ForeheadProfileRegion
    subregion: ForeheadProfileSubregion
    evidence: Annotated[list[ForeheadProfileEvidence], Field(min_length=1, max_length=3)]


ForeheadProfileObservations = Annotated[
    list[ForeheadProfileObservation], Field(max_length=forehead_profile_region.MAX_OBSERVATIONS)]


class ForeheadProfileCandidateData(CandidateData):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    photos: Annotated[list[ForeheadProfileCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[ForeheadProfileRegion, ForeheadProfileRegionResult]
    observations: ForeheadProfileObservations


class ForeheadProfileVisionResponse(JawlineVisionResponse):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    schema_version: Literal[forehead_profile_region.SCHEMA_VERSION]
    dictionary_version: Literal[forehead_profile_region.DICTIONARY_VERSION] = forehead_profile_region.DICTIONARY_VERSION
    photos: Annotated[list[ForeheadProfilePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[ForeheadProfileRegion, ForeheadProfileRegionResult]
    observations: ForeheadProfileObservations


class BrowRidgeAnalysisRequest(JawlineAnalysisRequest):
    _subregions = BROW_RIDGE_SUBREGIONS
    schema_version: Literal[brow_ridge_region.SCHEMA_VERSION]
    dictionary_version: Literal[brow_ridge_region.DICTIONARY_VERSION] = brow_ridge_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[BrowRidgeRegion], Field(min_length=29, max_length=29)]


class BrowRidgeRetakeRequirement(RetakeRequirement):
    _subregions = BROW_RIDGE_SUBREGIONS
    region_code: BrowRidgeRegion
    subregion: BrowRidgeSubregion | None


BrowRidgeRetakes = Annotated[list[BrowRidgeRetakeRequirement], Field(max_length=24)]
BrowRidgePhotoRetakes = Annotated[list[BrowRidgeRetakeRequirement],
    Field(max_length=3 * len(BROW_RIDGE_SUBREGIONS) + 1)]


class BrowRidgeSupportedFeatures(SupportedFeatures):
    subregion: BrowRidgeSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class BrowRidgeRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[BrowRidgeSubregion], Field(max_length=3)]
    supported_features: Annotated[list[BrowRidgeSupportedFeatures], Field(max_length=3)]


class BrowRidgeCandidatePhoto(CandidatePhoto):
    _subregions = BROW_RIDGE_SUBREGIONS
    region_checks: dict[BrowRidgeRegion, BrowRidgeRegionCheck]
    retake_requirements: BrowRidgePhotoRetakes


class BrowRidgePhotoCheck(PhotoCheck):
    _subregions = BROW_RIDGE_SUBREGIONS
    region_checks: dict[BrowRidgeRegion, BrowRidgeRegionCheck]
    retake_requirements: BrowRidgePhotoRetakes


class BrowRidgeRegionResult(MidfaceRegionResult):
    retake_requirements: BrowRidgeRetakes


class BrowRidgeEvidence(Evidence):
    subregion: BrowRidgeSubregion


class BrowRidgeObservation(ForeheadProfileObservation):
    _visible_contour_regions = ForeheadProfileObservation._visible_contour_regions | {brow_ridge_region.REGION}
    _subregions = BROW_RIDGE_SUBREGIONS
    region_code: BrowRidgeRegion
    subregion: BrowRidgeSubregion
    evidence: Annotated[list[BrowRidgeEvidence], Field(min_length=1, max_length=3)]


BrowRidgeObservations = Annotated[
    list[BrowRidgeObservation], Field(max_length=brow_ridge_region.MAX_OBSERVATIONS)]


class BrowRidgeCandidateData(CandidateData):
    _subregions = BROW_RIDGE_SUBREGIONS
    photos: Annotated[list[BrowRidgeCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[BrowRidgeRegion, BrowRidgeRegionResult]
    observations: BrowRidgeObservations


class BrowRidgeVisionResponse(JawlineVisionResponse):
    _subregions = BROW_RIDGE_SUBREGIONS
    schema_version: Literal[brow_ridge_region.SCHEMA_VERSION]
    dictionary_version: Literal[brow_ridge_region.DICTIONARY_VERSION] = brow_ridge_region.DICTIONARY_VERSION
    photos: Annotated[list[BrowRidgePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[BrowRidgeRegion, BrowRidgeRegionResult]
    observations: BrowRidgeObservations


class MandibularAngleAnalysisRequest(JawlineAnalysisRequest):
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    schema_version: Literal[mandibular_angle_region.SCHEMA_VERSION]
    dictionary_version: Literal[mandibular_angle_region.DICTIONARY_VERSION] = mandibular_angle_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[MandibularAngleRegion], Field(min_length=30, max_length=30)]


class MandibularAngleRetakeRequirement(RetakeRequirement):
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    region_code: MandibularAngleRegion
    subregion: MandibularAngleSubregion | None


MandibularAngleRetakes = Annotated[list[MandibularAngleRetakeRequirement], Field(max_length=24)]
MandibularAnglePhotoRetakes = Annotated[list[MandibularAngleRetakeRequirement],
    Field(max_length=3 * len(MANDIBULAR_ANGLE_SUBREGIONS) + 1)]


class MandibularAngleSupportedFeatures(SupportedFeatures):
    subregion: MandibularAngleSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class MandibularAngleRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[MandibularAngleSubregion], Field(max_length=3)]
    supported_features: Annotated[list[MandibularAngleSupportedFeatures], Field(max_length=3)]


class MandibularAngleCandidatePhoto(CandidatePhoto):
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    region_checks: dict[MandibularAngleRegion, MandibularAngleRegionCheck]
    retake_requirements: MandibularAnglePhotoRetakes


class MandibularAnglePhotoCheck(PhotoCheck):
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    region_checks: dict[MandibularAngleRegion, MandibularAngleRegionCheck]
    retake_requirements: MandibularAnglePhotoRetakes


class MandibularAngleRegionResult(MidfaceRegionResult):
    retake_requirements: MandibularAngleRetakes


class MandibularAngleEvidence(Evidence):
    subregion: MandibularAngleSubregion


class MandibularAngleObservation(BrowRidgeObservation):
    _visible_contour_regions = BrowRidgeObservation._visible_contour_regions | {mandibular_angle_region.REGION}
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    region_code: MandibularAngleRegion
    subregion: MandibularAngleSubregion
    evidence: Annotated[list[MandibularAngleEvidence], Field(min_length=1, max_length=3)]


MandibularAngleObservations = Annotated[
    list[MandibularAngleObservation], Field(max_length=mandibular_angle_region.MAX_OBSERVATIONS)]


class MandibularAngleCandidateData(CandidateData):
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    photos: Annotated[list[MandibularAngleCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[MandibularAngleRegion, MandibularAngleRegionResult]
    observations: MandibularAngleObservations


class MandibularAngleVisionResponse(JawlineVisionResponse):
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    schema_version: Literal[mandibular_angle_region.SCHEMA_VERSION]
    dictionary_version: Literal[mandibular_angle_region.DICTIONARY_VERSION] = mandibular_angle_region.DICTIONARY_VERSION
    photos: Annotated[list[MandibularAnglePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[MandibularAngleRegion, MandibularAngleRegionResult]
    observations: MandibularAngleObservations


class PreauricularTransitionAnalysisRequest(JawlineAnalysisRequest):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    schema_version: Literal[preauricular_transition_region.SCHEMA_VERSION]
    dictionary_version: Literal[preauricular_transition_region.DICTIONARY_VERSION] = preauricular_transition_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[PreauricularTransitionRegion], Field(min_length=31, max_length=31)]


class PreauricularTransitionRetakeRequirement(RetakeRequirement):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    region_code: PreauricularTransitionRegion
    subregion: PreauricularTransitionSubregion | None


PreauricularTransitionRetakes = Annotated[list[PreauricularTransitionRetakeRequirement], Field(max_length=24)]
PreauricularTransitionPhotoRetakes = Annotated[list[PreauricularTransitionRetakeRequirement],
    Field(max_length=3 * len(PREAURICULAR_TRANSITION_SUBREGIONS) + 1)]


class PreauricularTransitionSupportedFeatures(SupportedFeatures):
    subregion: PreauricularTransitionSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class PreauricularTransitionRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[PreauricularTransitionSubregion], Field(max_length=3)]
    supported_features: Annotated[list[PreauricularTransitionSupportedFeatures], Field(max_length=3)]


class PreauricularTransitionCandidatePhoto(CandidatePhoto):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    region_checks: dict[PreauricularTransitionRegion, PreauricularTransitionRegionCheck]
    retake_requirements: PreauricularTransitionPhotoRetakes


class PreauricularTransitionPhotoCheck(PhotoCheck):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    region_checks: dict[PreauricularTransitionRegion, PreauricularTransitionRegionCheck]
    retake_requirements: PreauricularTransitionPhotoRetakes


class PreauricularTransitionRegionResult(MidfaceRegionResult):
    retake_requirements: PreauricularTransitionRetakes


class PreauricularTransitionEvidence(Evidence):
    subregion: PreauricularTransitionSubregion


class PreauricularTransitionObservation(MandibularAngleObservation):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    region_code: PreauricularTransitionRegion
    subregion: PreauricularTransitionSubregion
    evidence: Annotated[list[PreauricularTransitionEvidence], Field(min_length=1, max_length=3)]


PreauricularTransitionObservations = Annotated[
    list[PreauricularTransitionObservation], Field(max_length=preauricular_transition_region.MAX_OBSERVATIONS)]


class PreauricularTransitionCandidateData(CandidateData):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    photos: Annotated[list[PreauricularTransitionCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[PreauricularTransitionRegion, PreauricularTransitionRegionResult]
    observations: PreauricularTransitionObservations


class PreauricularTransitionVisionResponse(JawlineVisionResponse):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    schema_version: Literal[preauricular_transition_region.SCHEMA_VERSION]
    dictionary_version: Literal[preauricular_transition_region.DICTIONARY_VERSION] = preauricular_transition_region.DICTIONARY_VERSION
    photos: Annotated[list[PreauricularTransitionPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[PreauricularTransitionRegion, PreauricularTransitionRegionResult]
    observations: PreauricularTransitionObservations


class TempleContourAnalysisRequest(JawlineAnalysisRequest):
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    schema_version: Literal[temple_contour_region.SCHEMA_VERSION]
    dictionary_version: Literal[temple_contour_region.DICTIONARY_VERSION] = temple_contour_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[TempleContourRegion], Field(min_length=32, max_length=32)]


class TempleContourRetakeRequirement(RetakeRequirement):
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    region_code: TempleContourRegion
    subregion: TempleContourSubregion | None


TempleContourRetakes = Annotated[list[TempleContourRetakeRequirement], Field(max_length=24)]
TempleContourPhotoRetakes = Annotated[list[TempleContourRetakeRequirement],
    Field(max_length=3 * len(TEMPLE_CONTOUR_SUBREGIONS) + 1)]


class TempleContourSupportedFeatures(SupportedFeatures):
    subregion: TempleContourSubregion
    features: Annotated[list[MidfaceFeature], Field(min_length=1, max_length=5)]


class TempleContourRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[TempleContourSubregion], Field(max_length=3)]
    supported_features: Annotated[list[TempleContourSupportedFeatures], Field(max_length=3)]


class TempleContourCandidatePhoto(CandidatePhoto):
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    region_checks: dict[TempleContourRegion, TempleContourRegionCheck]
    retake_requirements: TempleContourPhotoRetakes


class TempleContourPhotoCheck(PhotoCheck):
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    region_checks: dict[TempleContourRegion, TempleContourRegionCheck]
    retake_requirements: TempleContourPhotoRetakes


class TempleContourRegionResult(MidfaceRegionResult):
    retake_requirements: TempleContourRetakes


class TempleContourEvidence(Evidence):
    subregion: TempleContourSubregion


class TempleContourObservation(PreauricularTransitionObservation):
    _visible_contour_regions = PreauricularTransitionObservation._visible_contour_regions | {temple_contour_region.REGION}
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    region_code: TempleContourRegion
    subregion: TempleContourSubregion
    evidence: Annotated[list[TempleContourEvidence], Field(min_length=1, max_length=3)]


TempleContourObservations = Annotated[
    list[TempleContourObservation], Field(max_length=temple_contour_region.MAX_OBSERVATIONS)]


class TempleContourCandidateData(CandidateData):
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    photos: Annotated[list[TempleContourCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[TempleContourRegion, TempleContourRegionResult]
    observations: TempleContourObservations


class TempleContourVisionResponse(JawlineVisionResponse):
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    schema_version: Literal[temple_contour_region.SCHEMA_VERSION]
    dictionary_version: Literal[temple_contour_region.DICTIONARY_VERSION] = temple_contour_region.DICTIONARY_VERSION
    photos: Annotated[list[TempleContourPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[TempleContourRegion, TempleContourRegionResult]
    observations: TempleContourObservations


class SkinTextureAnalysisRequest(JawlineAnalysisRequest):
    _subregions = SKIN_TEXTURE_SUBREGIONS
    schema_version: Literal[skin_texture_region.SCHEMA_VERSION]
    dictionary_version: Literal[skin_texture_region.DICTIONARY_VERSION] = skin_texture_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[SkinTextureRegion], Field(min_length=33, max_length=33)]


class SkinTextureRetakeRequirement(RetakeRequirement):
    _subregions = SKIN_TEXTURE_SUBREGIONS
    region_code: SkinTextureRegion
    subregion: SkinTextureSubregion | None


SkinTextureRetakes = Annotated[list[SkinTextureRetakeRequirement], Field(max_length=24)]
SkinTexturePhotoRetakes = Annotated[list[SkinTextureRetakeRequirement],
    Field(max_length=3 * len(SKIN_TEXTURE_SUBREGIONS) + 1)]


class SkinTextureSupportedFeatures(SupportedFeatures):
    subregion: SkinTextureSubregion
    features: Annotated[list[SkinTextureFeature], Field(min_length=1, max_length=5)]


class SkinTextureRegionCheck(RegionCheck):
    visible_subregions: Annotated[list[SkinTextureSubregion], Field(max_length=3)]
    supported_features: Annotated[list[SkinTextureSupportedFeatures], Field(max_length=3)]


class SkinTextureCandidatePhoto(CandidatePhoto):
    _subregions = SKIN_TEXTURE_SUBREGIONS
    region_checks: dict[SkinTextureRegion, SkinTextureRegionCheck]
    retake_requirements: SkinTexturePhotoRetakes


class SkinTexturePhotoCheck(PhotoCheck):
    _subregions = SKIN_TEXTURE_SUBREGIONS
    region_checks: dict[SkinTextureRegion, SkinTextureRegionCheck]
    retake_requirements: SkinTexturePhotoRetakes


class SkinTextureRegionResult(MidfaceRegionResult):
    retake_requirements: SkinTextureRetakes


class SkinTextureEvidence(Evidence):
    subregion: SkinTextureSubregion


class SkinTextureObservation(TempleContourObservation):
    _appearances = TempleContourObservation._appearances | {"texture": {"visible"}}
    feature: SkinTextureFeature
    _subregions = SKIN_TEXTURE_SUBREGIONS
    region_code: SkinTextureRegion
    subregion: SkinTextureSubregion
    evidence: Annotated[list[SkinTextureEvidence], Field(min_length=1, max_length=3)]


    def _check(self):
        super()._check()
        if self.region_code == skin_texture_region.REGION:
            require(self.feature == "texture" and self.side == "unknown"
                    and len(self.evidence) == 1 and self.evidence[0].view == "front")
        else:
            require(self.feature != "texture")


SkinTextureObservations = Annotated[
    list[SkinTextureObservation], Field(max_length=skin_texture_region.MAX_OBSERVATIONS)]


class SkinTextureCandidateData(CandidateData):
    _subregions = SKIN_TEXTURE_SUBREGIONS
    photos: Annotated[list[SkinTextureCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[SkinTextureRegion, SkinTextureRegionResult]
    observations: SkinTextureObservations


class SkinTextureVisionResponse(JawlineVisionResponse):
    _subregions = SKIN_TEXTURE_SUBREGIONS
    schema_version: Literal[skin_texture_region.SCHEMA_VERSION]
    dictionary_version: Literal[skin_texture_region.DICTIONARY_VERSION] = skin_texture_region.DICTIONARY_VERSION
    photos: Annotated[list[SkinTexturePhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[SkinTextureRegion, SkinTextureRegionResult]
    observations: SkinTextureObservations


class InnerCAnalysisRequest(JawlineAnalysisRequest):
    _subregions = INNER_C_SUBREGIONS
    schema_version: Literal[inner_c_region.SCHEMA_VERSION]
    dictionary_version: Literal[inner_c_region.DICTIONARY_VERSION] = inner_c_region.DICTIONARY_VERSION
    requested_regions: Annotated[list[InnerCRegion], Field(min_length=34, max_length=34)]


class InnerCRetakeRequirement(RetakeRequirement):
    _subregions = INNER_C_SUBREGIONS
    region_code: InnerCRegion
    subregion: InnerCSubregion | None


InnerCRetakes = Annotated[list[InnerCRetakeRequirement], Field(max_length=24)]
InnerCPhotoRetakes = Annotated[list[InnerCRetakeRequirement],
    Field(max_length=3 * len(INNER_C_SUBREGIONS) + 1)]


class InnerCSupportedFeatures(SupportedFeatures):
    subregion: InnerCSubregion
    features: Annotated[list[SkinTextureFeature], Field(min_length=1, max_length=5)]


class InnerCRegionCheck(RegionCheck):
    _allow_unknown_limitation_reason = True
    visible_subregions: Annotated[list[InnerCSubregion], Field(max_length=3)]
    supported_features: Annotated[list[InnerCSupportedFeatures], Field(max_length=3)]


class InnerCCandidatePhoto(CandidatePhoto):
    _subregions = INNER_C_SUBREGIONS
    region_checks: dict[InnerCRegion, InnerCRegionCheck]
    retake_requirements: InnerCPhotoRetakes


class InnerCPhotoCheck(PhotoCheck):
    _subregions = INNER_C_SUBREGIONS
    region_checks: dict[InnerCRegion, InnerCRegionCheck]
    retake_requirements: InnerCPhotoRetakes


class InnerCRegionResult(MidfaceRegionResult):
    retake_requirements: InnerCRetakes


class InnerCEvidence(Evidence):
    subregion: InnerCSubregion


class InnerCObservation(SkinTextureObservation):
    _subregions = INNER_C_SUBREGIONS
    region_code: InnerCRegion
    subregion: InnerCSubregion
    evidence: Annotated[list[InnerCEvidence], Field(min_length=1, max_length=3)]




InnerCObservations = Annotated[
    list[InnerCObservation], Field(max_length=inner_c_region.MAX_OBSERVATIONS)]


class InnerCCandidateData(CandidateData):
    _subregions = INNER_C_SUBREGIONS
    photos: Annotated[list[InnerCCandidatePhoto], Field(min_length=2, max_length=2)]
    regions: dict[InnerCRegion, InnerCRegionResult]
    observations: InnerCObservations


class InnerCVisionResponse(JawlineVisionResponse):
    _subregions = INNER_C_SUBREGIONS
    schema_version: Literal[inner_c_region.SCHEMA_VERSION]
    dictionary_version: Literal[inner_c_region.DICTIONARY_VERSION] = inner_c_region.DICTIONARY_VERSION
    photos: Annotated[list[InnerCPhotoCheck], Field(min_length=2, max_length=2)]
    regions: dict[InnerCRegion, InnerCRegionResult]
    observations: InnerCObservations


class VisionContract(NamedTuple):
    request: type[AnalysisRequest]
    candidate: type[CandidateData]
    photo: type[PhotoCheck]
    response: type[VisionResponse]
    subregions: dict


VISION_CONTRACTS = {
    "meijian.vision.v1": VisionContract(AnalysisRequest, CandidateData, PhotoCheck, VisionResponse, SUBREGIONS),
    SCHEMA_VERSION: VisionContract(OralAnalysisRequest, OralCandidateData, OralPhotoCheck, OralVisionResponse, ORAL_SUBREGIONS),
    jawline_region.SCHEMA_VERSION: VisionContract(
        JawlineAnalysisRequest, JawlineCandidateData, JawlinePhotoCheck, JawlineVisionResponse, JAWLINE_SUBREGIONS),
    midface_regions.SCHEMA_VERSION: VisionContract(
        MidfaceAnalysisRequest, MidfaceCandidateData, MidfacePhotoCheck, MidfaceVisionResponse, MIDFACE_SUBREGIONS),
    upper_lid_region.SCHEMA_VERSION: VisionContract(
        UpperLidAnalysisRequest, UpperLidCandidateData, UpperLidPhotoCheck, UpperLidVisionResponse, UPPER_LID_SUBREGIONS),
    brow_region.SCHEMA_VERSION: VisionContract(
        BrowAnalysisRequest, BrowCandidateData, BrowPhotoCheck, BrowVisionResponse, BROW_SUBREGIONS),
    forehead_region.SCHEMA_VERSION: VisionContract(
        ForeheadAnalysisRequest, ForeheadCandidateData, ForeheadPhotoCheck, ForeheadVisionResponse, FOREHEAD_SUBREGIONS),
    glabella_region.SCHEMA_VERSION: VisionContract(
        GlabellaAnalysisRequest, GlabellaCandidateData, GlabellaPhotoCheck, GlabellaVisionResponse, GLABELLA_SUBREGIONS),
    lateral_canthus_region.SCHEMA_VERSION: VisionContract(
        LateralCanthusAnalysisRequest, LateralCanthusCandidateData, LateralCanthusPhotoCheck,
        LateralCanthusVisionResponse, LATERAL_CANTHUS_SUBREGIONS),
    under_eye_region.SCHEMA_VERSION: VisionContract(
        UnderEyeAnalysisRequest, UnderEyeCandidateData, UnderEyePhotoCheck,
        UnderEyeVisionResponse, UNDER_EYE_SUBREGIONS),
    brow_tail_region.SCHEMA_VERSION: VisionContract(
        BrowTailAnalysisRequest, BrowTailCandidateData, BrowTailPhotoCheck,
        BrowTailVisionResponse, BROW_TAIL_SUBREGIONS),
    eye_shape_regions.SCHEMA_VERSION: VisionContract(
        EyeShapeAnalysisRequest, EyeShapeCandidateData, EyeShapePhotoCheck,
        EyeShapeVisionResponse, EYE_SHAPE_SUBREGIONS),
    tear_trough_region.SCHEMA_VERSION: VisionContract(
        TearTroughAnalysisRequest, TearTroughCandidateData, TearTroughPhotoCheck,
        TearTroughVisionResponse, TEAR_TROUGH_SUBREGIONS),
    mentolabial_region.SCHEMA_VERSION: VisionContract(
        MentolabialAnalysisRequest, MentolabialCandidateData, MentolabialPhotoCheck,
        MentolabialVisionResponse, MENTOLABIAL_SUBREGIONS),
    mouth_corner_region.SCHEMA_VERSION: VisionContract(
        MouthCornerAnalysisRequest, MouthCornerCandidateData, MouthCornerPhotoCheck,
        MouthCornerVisionResponse, MOUTH_CORNER_SUBREGIONS),
    perioral_lines_region.SCHEMA_VERSION: VisionContract(
        PerioralLinesAnalysisRequest, PerioralLinesCandidateData, PerioralLinesPhotoCheck,
        PerioralLinesVisionResponse, PERIORAL_LINES_SUBREGIONS),
    marionette_lines_region.SCHEMA_VERSION: VisionContract(
        MarionetteLinesAnalysisRequest, MarionetteLinesCandidateData, MarionetteLinesPhotoCheck,
        MarionetteLinesVisionResponse, MARIONETTE_LINES_SUBREGIONS),
    pericommissural_fullness_region.SCHEMA_VERSION: VisionContract(
        PericommissuralFullnessAnalysisRequest, PericommissuralFullnessCandidateData, PericommissuralFullnessPhotoCheck,
        PericommissuralFullnessVisionResponse, PERICOMMISSURAL_FULLNESS_SUBREGIONS),
    cheek_hollow_region.SCHEMA_VERSION: VisionContract(
        CheekHollowAnalysisRequest, CheekHollowCandidateData, CheekHollowPhotoCheck,
        CheekHollowVisionResponse, CHEEK_HOLLOW_SUBREGIONS),
    malar_crease_region.SCHEMA_VERSION: VisionContract(
        MalarCreaseAnalysisRequest, MalarCreaseCandidateData, MalarCreasePhotoCheck,
        MalarCreaseVisionResponse, MALAR_CREASE_SUBREGIONS),
    malar_profile_region.SCHEMA_VERSION: VisionContract(
        MalarProfileAnalysisRequest, MalarProfileCandidateData, MalarProfilePhotoCheck,
        MalarProfileVisionResponse, MALAR_PROFILE_SUBREGIONS),
    forehead_profile_region.SCHEMA_VERSION: VisionContract(
        ForeheadProfileAnalysisRequest, ForeheadProfileCandidateData, ForeheadProfilePhotoCheck,
        ForeheadProfileVisionResponse, FOREHEAD_PROFILE_SUBREGIONS),
    brow_ridge_region.SCHEMA_VERSION: VisionContract(
        BrowRidgeAnalysisRequest, BrowRidgeCandidateData, BrowRidgePhotoCheck,
        BrowRidgeVisionResponse, BROW_RIDGE_SUBREGIONS),
    mandibular_angle_region.SCHEMA_VERSION: VisionContract(
        MandibularAngleAnalysisRequest, MandibularAngleCandidateData, MandibularAnglePhotoCheck,
        MandibularAngleVisionResponse, MANDIBULAR_ANGLE_SUBREGIONS),
    preauricular_transition_region.SCHEMA_VERSION: VisionContract(
        PreauricularTransitionAnalysisRequest, PreauricularTransitionCandidateData, PreauricularTransitionPhotoCheck,
        PreauricularTransitionVisionResponse, PREAURICULAR_TRANSITION_SUBREGIONS),
    temple_contour_region.SCHEMA_VERSION: VisionContract(
        TempleContourAnalysisRequest, TempleContourCandidateData, TempleContourPhotoCheck,
        TempleContourVisionResponse, TEMPLE_CONTOUR_SUBREGIONS),
    skin_texture_region.SCHEMA_VERSION: VisionContract(
        SkinTextureAnalysisRequest, SkinTextureCandidateData, SkinTexturePhotoCheck,
        SkinTextureVisionResponse, SKIN_TEXTURE_SUBREGIONS),
    inner_c_region.SCHEMA_VERSION: VisionContract(
        InnerCAnalysisRequest, InnerCCandidateData, InnerCPhotoCheck,
        InnerCVisionResponse, INNER_C_SUBREGIONS),
}


class AuthorizationBinding(StrictModel):
    request_id: Identifier
    purpose: Literal["local_visual_experiment"]
    confirmed_at: AwareDatetime
    photo_set_id: Identifier
    provider_config_id: Identifier
    processing_approved: bool
    transfer_approved: bool


class BackendContext(StrictModel):
    """Trusted backend argument, never populated from a model/client payload.

    Plain contexts create fresh set/request IDs. media.create_context binds
    a live memory set instead; replaced bytes require a new set and approval.
    """
    request: Annotated[AnalysisRequest | OralAnalysisRequest | JawlineAnalysisRequest | MidfaceAnalysisRequest
                       | UpperLidAnalysisRequest | BrowAnalysisRequest | ForeheadAnalysisRequest | GlabellaAnalysisRequest
                       | LateralCanthusAnalysisRequest | UnderEyeAnalysisRequest | BrowTailAnalysisRequest
                       | EyeShapeAnalysisRequest | TearTroughAnalysisRequest | MentolabialAnalysisRequest | MouthCornerAnalysisRequest | PerioralLinesAnalysisRequest | MarionetteLinesAnalysisRequest | PericommissuralFullnessAnalysisRequest | CheekHollowAnalysisRequest | MalarCreaseAnalysisRequest | MalarProfileAnalysisRequest | ForeheadProfileAnalysisRequest | BrowRidgeAnalysisRequest | MandibularAngleAnalysisRequest | PreauricularTransitionAnalysisRequest | TempleContourAnalysisRequest | SkinTextureAnalysisRequest | InnerCAnalysisRequest,
                       Field(discriminator="schema_version")]
    photo_checks: Annotated[list[LocalPhotoCheck], Field(min_length=1, max_length=3)]
    provenance: Provenance
    origin: Literal["model_candidate", "synthetic_fixture"]
    remote_api_called: bool
    provider_config_id: Identifier
    authorization: AuthorizationBinding | None
    _photo_set_id: str = PrivateAttr(default_factory=lambda: uuid4().hex)
    _request_id: str = PrivateAttr(default_factory=lambda: uuid4().hex)
    _request_snapshot: dict = PrivateAttr(default_factory=dict)
    _media_set_ref: object | None = PrivateAttr(default=None)
    # Attached only by the provider's trusted context factory; never serialized.
    _approval_event: object | None = PrivateAttr(default=None)

    def model_post_init(self, context):
        self._request_snapshot = self.request.model_dump(mode="python", warnings=False)

    @property
    def photo_set_id(self):
        return self._photo_set_id

    @property
    def request_id(self):
        return self._request_id

    def _check(self):
        distinct([p.photo_id for p in self.photo_checks])
        require({p.photo_id for p in self.photo_checks} == {p.photo_id for p in self.request.photos})
        metadata = {p.photo_id: p for p in self.request.photos}
        for p in self.photo_checks:
            if p.orientation_status == "confirmed":
                declared = metadata[p.photo_id]
                require(declared.declared_view != "unknown" and declared.declared_mirror != "unknown")
        require(not (self.origin == "synthetic_fixture" and self.remote_api_called))
