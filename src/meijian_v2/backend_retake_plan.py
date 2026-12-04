"""Strict pair-only ingress, scoped evidence withdrawal and retakes."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

from pydantic import Field

from .candidate_diagnostics import capture_backend_plan_failure
from . import brow_region, brow_tail_region, eye_shape_regions, forehead_region, glabella_region, jawline_region, lateral_canthus_region, mentolabial_region, mouth_corner_region, marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region, perioral_lines_region, midface_regions, tear_trough_region, oral_regions, under_eye_region, upper_lid_region
from .oral_regions import RULES_VERSION
from .paired_retake_validation import _photo_reasons, _targets
from .vision_contract import (
    BROW_SUBREGIONS, BrowCandidatePhoto, BrowObservation, BrowRegion, BrowRegionCheck,
    CandidatePhoto, FOREHEAD_SUBREGIONS, ForeheadCandidatePhoto, ForeheadObservation, ForeheadRegion,
    ForeheadRegionCheck, GLABELLA_SUBREGIONS, GlabellaCandidatePhoto, GlabellaObservation, GlabellaRegion,
    GlabellaRegionCheck, Ids, Identifier, JawlineCandidatePhoto, JawlineObservation, JawlineRegion,
    LATERAL_CANTHUS_SUBREGIONS, LateralCanthusCandidatePhoto, LateralCanthusObservation,
    LateralCanthusRegion, LateralCanthusRegionCheck,
    UNDER_EYE_SUBREGIONS, UnderEyeCandidatePhoto, UnderEyeObservation, UnderEyeRegion, UnderEyeRegionCheck,
    BROW_TAIL_SUBREGIONS, BrowTailCandidatePhoto, BrowTailObservation, BrowTailRegion, BrowTailRegionCheck,
    EYE_SHAPE_SUBREGIONS, EyeShapeCandidatePhoto, EyeShapeObservation, EyeShapeRegion, EyeShapeRegionCheck,
    MENTOLABIAL_SUBREGIONS, MentolabialCandidatePhoto, MentolabialObservation, MentolabialRegion, MentolabialRegionCheck,
    MOUTH_CORNER_SUBREGIONS, MouthCornerCandidatePhoto, MouthCornerObservation, MouthCornerRegion, MouthCornerRegionCheck,
    PERIORAL_LINES_SUBREGIONS, PerioralLinesCandidatePhoto, PerioralLinesObservations, PerioralLinesRegion,
    PerioralLinesRegionCheck,
    TEAR_TROUGH_SUBREGIONS, TearTroughCandidatePhoto, TearTroughObservation, TearTroughRegion, TearTroughRegionCheck,
    JawlineRegionCheck, JAWLINE_SUBREGIONS, MIDFACE_SUBREGIONS, MidfaceCandidatePhoto, MidfaceObservation,
    MidfaceRegion, MidfaceRegionCheck, Observation, OralCandidatePhoto,
    OralObservation, OralPhotoCheck, OralRegion, OralRegionCheck, ORAL_SUBREGIONS,
    Reasons, Region, RegionCheck,
    RegionAssessment, RegionConclusion, StrictModel, SUBREGIONS, UPPER_LID_SUBREGIONS, UpperLidCandidatePhoto, UpperLidObservation,
    UpperLidRegion, UpperLidRegionCheck, VISION_CONTRACTS, View, distinct, require,
    MARIONETTE_LINES_SUBREGIONS, MarionetteLinesCandidatePhoto, MarionetteLinesObservations, MarionetteLinesRegion,
    MarionetteLinesRegionCheck,
    PERICOMMISSURAL_FULLNESS_SUBREGIONS, PericommissuralFullnessCandidatePhoto, PericommissuralFullnessObservations,
    PericommissuralFullnessRegion, PericommissuralFullnessRegionCheck,
    CHEEK_HOLLOW_SUBREGIONS, CheekHollowCandidatePhoto, CheekHollowObservations,
    CheekHollowRegion, CheekHollowRegionCheck,
    MALAR_CREASE_SUBREGIONS, MalarCreaseCandidatePhoto, MalarCreaseObservations,
    MalarCreaseRegion, MalarCreaseRegionCheck,
    MALAR_PROFILE_SUBREGIONS, MalarProfileCandidatePhoto, MalarProfileObservations,
    MalarProfileRegion, MalarProfileRegionCheck,
    FOREHEAD_PROFILE_SUBREGIONS, ForeheadProfileCandidatePhoto, ForeheadProfileObservations,
    ForeheadProfileRegion, ForeheadProfileRegionCheck,
    BROW_RIDGE_SUBREGIONS, BrowRidgeCandidatePhoto, BrowRidgeObservations,
    BrowRidgeRegion, BrowRidgeRegionCheck,
    MANDIBULAR_ANGLE_SUBREGIONS, MandibularAngleCandidatePhoto, MandibularAngleObservations,
    MandibularAngleRegion, MandibularAngleRegionCheck,
    PREAURICULAR_TRANSITION_SUBREGIONS, PreauricularTransitionCandidatePhoto, PreauricularTransitionObservations,
    TEMPLE_CONTOUR_SUBREGIONS, TempleContourCandidatePhoto, TempleContourObservations,
    PreauricularTransitionRegion, PreauricularTransitionRegionCheck,
    TempleContourRegion, TempleContourRegionCheck,
    SKIN_TEXTURE_SUBREGIONS, SkinTextureCandidatePhoto, SkinTextureObservations,
    SkinTextureRegion, SkinTextureRegionCheck,
    INNER_C_SUBREGIONS, InnerCCandidatePhoto, InnerCObservations, InnerCRegion, InnerCRegionCheck,
)
from .vision_validation import (
    _coverage_gap, allowed_views, check, coverage_complete, has_front_photo_conflict, incomplete_assessment_has_no_photo_gap,
    jawline_split_coverage, parse, permitted_view, supports, usable, validate_conflicts,
)

RETAKE_RULES_VERSION = 'meijian.retake.rules.v5'


class PairedPhotoCandidate(StrictModel):
    photo_id: Identifier
    face_count: Annotated[int, Field(ge=0, le=20)] | None
    face_assessability: Literal['single_face', 'no_face', 'multiple_faces', 'unknown']
    observed_view: View
    region_checks: dict[Region, RegionCheck]
    reason_codes: Reasons

    def _check(self):
        # Reuse canonical photo invariants without adding backend-owned fields
        # to this wire schema (extra fields remain forbidden).
        self._canonical_photo().model_validate(dict(self.model_dump(), retake_requirements=[]))

    def _canonical_photo(self):
        return CandidatePhoto


class PairedRegionCandidate(StrictModel):
    assessment: RegionAssessment
    conclusion: RegionConclusion
    observation_ids: Ids
    evidence_photo_ids: Ids


class PairedCandidate(StrictModel):
    _subregions: ClassVar = SUBREGIONS
    photos: Annotated[list[PairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[Region, PairedRegionCandidate]
    observations: Annotated[list[Observation], Field(max_length=24)]

    def _check(self):
        require(set(self.regions) == set(self._subregions))
        distinct([p.photo_id for p in self.photos])
        distinct([o.observation_id for o in self.observations])
        distinct([o.semantic_key() for o in self.observations])


class OralPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[OralRegion, OralRegionCheck]

    def _canonical_photo(self):
        return OralCandidatePhoto


class OralPairedCandidate(PairedCandidate):
    _subregions = ORAL_SUBREGIONS
    photos: Annotated[list[OralPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[OralRegion, PairedRegionCandidate]
    observations: Annotated[list[OralObservation], Field(max_length=24)]


class JawlinePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[JawlineRegion, JawlineRegionCheck]

    def _canonical_photo(self):
        return JawlineCandidatePhoto


class JawlinePairedCandidate(PairedCandidate):
    _subregions = JAWLINE_SUBREGIONS
    photos: Annotated[list[JawlinePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[JawlineRegion, PairedRegionCandidate]
    observations: Annotated[list[JawlineObservation], Field(max_length=24)]


class MidfacePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[MidfaceRegion, MidfaceRegionCheck]

    def _canonical_photo(self):
        return MidfaceCandidatePhoto


class MidfacePairedCandidate(PairedCandidate):
    _subregions = MIDFACE_SUBREGIONS
    photos: Annotated[list[MidfacePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[MidfaceRegion, PairedRegionCandidate]
    observations: Annotated[list[MidfaceObservation], Field(max_length=24)]


class UpperLidPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[UpperLidRegion, UpperLidRegionCheck]

    def _canonical_photo(self):
        return UpperLidCandidatePhoto


class UpperLidPairedCandidate(PairedCandidate):
    _subregions = UPPER_LID_SUBREGIONS
    photos: Annotated[list[UpperLidPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[UpperLidRegion, PairedRegionCandidate]
    observations: Annotated[list[UpperLidObservation], Field(max_length=24)]


class BrowPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[BrowRegion, BrowRegionCheck]

    def _canonical_photo(self):
        return BrowCandidatePhoto


class BrowPairedCandidate(PairedCandidate):
    _subregions = BROW_SUBREGIONS
    photos: Annotated[list[BrowPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[BrowRegion, PairedRegionCandidate]
    observations: Annotated[list[BrowObservation], Field(max_length=24)]


class ForeheadPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[ForeheadRegion, ForeheadRegionCheck]

    def _canonical_photo(self):
        return ForeheadCandidatePhoto


class ForeheadPairedCandidate(PairedCandidate):
    _subregions = FOREHEAD_SUBREGIONS
    photos: Annotated[list[ForeheadPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[ForeheadRegion, PairedRegionCandidate]
    observations: Annotated[list[ForeheadObservation], Field(max_length=24)]


class GlabellaPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[GlabellaRegion, GlabellaRegionCheck]

    def _canonical_photo(self):
        return GlabellaCandidatePhoto


class GlabellaPairedCandidate(PairedCandidate):
    _subregions = GLABELLA_SUBREGIONS
    photos: Annotated[list[GlabellaPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[GlabellaRegion, PairedRegionCandidate]
    observations: Annotated[list[GlabellaObservation], Field(max_length=24)]


class LateralCanthusPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[LateralCanthusRegion, LateralCanthusRegionCheck]

    def _canonical_photo(self):
        return LateralCanthusCandidatePhoto


class LateralCanthusPairedCandidate(PairedCandidate):
    _subregions = LATERAL_CANTHUS_SUBREGIONS
    photos: Annotated[list[LateralCanthusPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[LateralCanthusRegion, PairedRegionCandidate]
    observations: Annotated[list[LateralCanthusObservation], Field(max_length=24)]


class UnderEyePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[UnderEyeRegion, UnderEyeRegionCheck]

    def _canonical_photo(self):
        return UnderEyeCandidatePhoto


class UnderEyePairedCandidate(PairedCandidate):
    _subregions = UNDER_EYE_SUBREGIONS
    photos: Annotated[list[UnderEyePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[UnderEyeRegion, PairedRegionCandidate]
    observations: Annotated[list[UnderEyeObservation], Field(max_length=24)]


class BrowTailPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[BrowTailRegion, BrowTailRegionCheck]

    def _canonical_photo(self):
        return BrowTailCandidatePhoto


class BrowTailPairedCandidate(PairedCandidate):
    _subregions = BROW_TAIL_SUBREGIONS
    photos: Annotated[list[BrowTailPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[BrowTailRegion, PairedRegionCandidate]
    observations: Annotated[list[BrowTailObservation], Field(max_length=24)]


class EyeShapePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[EyeShapeRegion, EyeShapeRegionCheck]

    def _canonical_photo(self):
        return EyeShapeCandidatePhoto


class EyeShapePairedCandidate(PairedCandidate):
    _subregions = EYE_SHAPE_SUBREGIONS
    photos: Annotated[list[EyeShapePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[EyeShapeRegion, PairedRegionCandidate]
    observations: Annotated[list[EyeShapeObservation], Field(max_length=24)]


class TearTroughPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[TearTroughRegion, TearTroughRegionCheck]

    def _canonical_photo(self):
        return TearTroughCandidatePhoto


class TearTroughPairedCandidate(PairedCandidate):
    _subregions = TEAR_TROUGH_SUBREGIONS
    photos: Annotated[list[TearTroughPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[TearTroughRegion, PairedRegionCandidate]
    observations: Annotated[list[TearTroughObservation], Field(max_length=24)]


class MentolabialPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[MentolabialRegion, MentolabialRegionCheck]

    def _canonical_photo(self):
        return MentolabialCandidatePhoto


class MentolabialPairedCandidate(PairedCandidate):
    _subregions = MENTOLABIAL_SUBREGIONS
    photos: Annotated[list[MentolabialPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[MentolabialRegion, PairedRegionCandidate]
    observations: Annotated[list[MentolabialObservation], Field(max_length=24)]


class MouthCornerPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[MouthCornerRegion, MouthCornerRegionCheck]

    def _canonical_photo(self):
        return MouthCornerCandidatePhoto


class MouthCornerPairedCandidate(PairedCandidate):
    _subregions = MOUTH_CORNER_SUBREGIONS
    photos: Annotated[list[MouthCornerPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[MouthCornerRegion, PairedRegionCandidate]
    observations: Annotated[list[MouthCornerObservation], Field(max_length=24)]


class PerioralLinesPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[PerioralLinesRegion, PerioralLinesRegionCheck]

    def _canonical_photo(self):
        return PerioralLinesCandidatePhoto


class PerioralLinesPairedCandidate(PairedCandidate):
    _subregions = PERIORAL_LINES_SUBREGIONS
    photos: Annotated[list[PerioralLinesPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[PerioralLinesRegion, PairedRegionCandidate]
    observations: PerioralLinesObservations


class MarionetteLinesPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[MarionetteLinesRegion, MarionetteLinesRegionCheck]

    def _canonical_photo(self):
        return MarionetteLinesCandidatePhoto


class MarionetteLinesPairedCandidate(PairedCandidate):
    _subregions = MARIONETTE_LINES_SUBREGIONS
    photos: Annotated[list[MarionetteLinesPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[MarionetteLinesRegion, PairedRegionCandidate]
    observations: MarionetteLinesObservations


class PericommissuralFullnessPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[PericommissuralFullnessRegion, PericommissuralFullnessRegionCheck]

    def _canonical_photo(self):
        return PericommissuralFullnessCandidatePhoto


class PericommissuralFullnessPairedCandidate(PairedCandidate):
    _subregions = PERICOMMISSURAL_FULLNESS_SUBREGIONS
    photos: Annotated[list[PericommissuralFullnessPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[PericommissuralFullnessRegion, PairedRegionCandidate]
    observations: PericommissuralFullnessObservations


class CheekHollowPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[CheekHollowRegion, CheekHollowRegionCheck]

    def _canonical_photo(self):
        return CheekHollowCandidatePhoto


class CheekHollowPairedCandidate(PairedCandidate):
    _subregions = CHEEK_HOLLOW_SUBREGIONS
    photos: Annotated[list[CheekHollowPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[CheekHollowRegion, PairedRegionCandidate]
    observations: CheekHollowObservations


class MalarCreasePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[MalarCreaseRegion, MalarCreaseRegionCheck]

    def _canonical_photo(self):
        return MalarCreaseCandidatePhoto


class MalarCreasePairedCandidate(PairedCandidate):
    _subregions = MALAR_CREASE_SUBREGIONS
    photos: Annotated[list[MalarCreasePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[MalarCreaseRegion, PairedRegionCandidate]
    observations: MalarCreaseObservations


class MalarProfilePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[MalarProfileRegion, MalarProfileRegionCheck]

    def _canonical_photo(self):
        return MalarProfileCandidatePhoto


class MalarProfilePairedCandidate(PairedCandidate):
    _subregions = MALAR_PROFILE_SUBREGIONS
    photos: Annotated[list[MalarProfilePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[MalarProfileRegion, PairedRegionCandidate]
    observations: MalarProfileObservations


class ForeheadProfilePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[ForeheadProfileRegion, ForeheadProfileRegionCheck]

    def _canonical_photo(self):
        return ForeheadProfileCandidatePhoto


class ForeheadProfilePairedCandidate(PairedCandidate):
    _subregions = FOREHEAD_PROFILE_SUBREGIONS
    photos: Annotated[list[ForeheadProfilePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[ForeheadProfileRegion, PairedRegionCandidate]
    observations: ForeheadProfileObservations


class BrowRidgePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[BrowRidgeRegion, BrowRidgeRegionCheck]

    def _canonical_photo(self):
        return BrowRidgeCandidatePhoto


class BrowRidgePairedCandidate(PairedCandidate):
    _subregions = BROW_RIDGE_SUBREGIONS
    photos: Annotated[list[BrowRidgePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[BrowRidgeRegion, PairedRegionCandidate]
    observations: BrowRidgeObservations


class MandibularAnglePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[MandibularAngleRegion, MandibularAngleRegionCheck]

    def _canonical_photo(self):
        return MandibularAngleCandidatePhoto


class MandibularAnglePairedCandidate(PairedCandidate):
    _subregions = MANDIBULAR_ANGLE_SUBREGIONS
    photos: Annotated[list[MandibularAnglePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[MandibularAngleRegion, PairedRegionCandidate]
    observations: MandibularAngleObservations


class PreauricularTransitionPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[PreauricularTransitionRegion, PreauricularTransitionRegionCheck]

    def _canonical_photo(self):
        return PreauricularTransitionCandidatePhoto


class PreauricularTransitionPairedCandidate(PairedCandidate):
    _subregions = PREAURICULAR_TRANSITION_SUBREGIONS
    photos: Annotated[list[PreauricularTransitionPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[PreauricularTransitionRegion, PairedRegionCandidate]
    observations: PreauricularTransitionObservations


class TempleContourPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[TempleContourRegion, TempleContourRegionCheck]

    def _canonical_photo(self):
        return TempleContourCandidatePhoto


class TempleContourPairedCandidate(PairedCandidate):
    _subregions = TEMPLE_CONTOUR_SUBREGIONS
    photos: Annotated[list[TempleContourPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[TempleContourRegion, PairedRegionCandidate]
    observations: TempleContourObservations


class SkinTexturePairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[SkinTextureRegion, SkinTextureRegionCheck]

    def _canonical_photo(self):
        return SkinTextureCandidatePhoto


class SkinTexturePairedCandidate(PairedCandidate):
    _subregions = SKIN_TEXTURE_SUBREGIONS
    photos: Annotated[list[SkinTexturePairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[SkinTextureRegion, PairedRegionCandidate]
    observations: SkinTextureObservations


class InnerCPairedPhotoCandidate(PairedPhotoCandidate):
    region_checks: dict[InnerCRegion, InnerCRegionCheck]

    def _canonical_photo(self):
        return InnerCCandidatePhoto


class InnerCPairedCandidate(PairedCandidate):
    _subregions = INNER_C_SUBREGIONS
    photos: Annotated[list[InnerCPairedPhotoCandidate], Field(min_length=2, max_length=2)]
    regions: dict[InnerCRegion, PairedRegionCandidate]
    observations: InnerCObservations


PAIRED_CONTRACTS = {
    "meijian.vision.v1": (PairedCandidate, RETAKE_RULES_VERSION),
    oral_regions.SCHEMA_VERSION: (OralPairedCandidate, RULES_VERSION),
    jawline_region.SCHEMA_VERSION: (JawlinePairedCandidate, jawline_region.RULES_VERSION),
    midface_regions.SCHEMA_VERSION: (MidfacePairedCandidate, midface_regions.RULES_VERSION),
    upper_lid_region.SCHEMA_VERSION: (UpperLidPairedCandidate, upper_lid_region.RULES_VERSION),
    brow_region.SCHEMA_VERSION: (BrowPairedCandidate, brow_region.RULES_VERSION),
    forehead_region.SCHEMA_VERSION: (ForeheadPairedCandidate, forehead_region.RULES_VERSION),
    glabella_region.SCHEMA_VERSION: (GlabellaPairedCandidate, glabella_region.RULES_VERSION),
    lateral_canthus_region.SCHEMA_VERSION: (LateralCanthusPairedCandidate, lateral_canthus_region.RULES_VERSION),
    under_eye_region.SCHEMA_VERSION: (UnderEyePairedCandidate, under_eye_region.RULES_VERSION),
    brow_tail_region.SCHEMA_VERSION: (BrowTailPairedCandidate, brow_tail_region.RULES_VERSION),
    eye_shape_regions.SCHEMA_VERSION: (EyeShapePairedCandidate, eye_shape_regions.RULES_VERSION),
    tear_trough_region.SCHEMA_VERSION: (TearTroughPairedCandidate, tear_trough_region.RULES_VERSION),
    mentolabial_region.SCHEMA_VERSION: (MentolabialPairedCandidate, mentolabial_region.RULES_VERSION),
    mouth_corner_region.SCHEMA_VERSION: (MouthCornerPairedCandidate, mouth_corner_region.RULES_VERSION),
    perioral_lines_region.SCHEMA_VERSION: (PerioralLinesPairedCandidate, perioral_lines_region.RULES_VERSION),
    marionette_lines_region.SCHEMA_VERSION: (MarionetteLinesPairedCandidate, marionette_lines_region.RULES_VERSION),
    pericommissural_fullness_region.SCHEMA_VERSION: (PericommissuralFullnessPairedCandidate, pericommissural_fullness_region.RULES_VERSION),
    cheek_hollow_region.SCHEMA_VERSION: (CheekHollowPairedCandidate, cheek_hollow_region.RULES_VERSION),
    malar_crease_region.SCHEMA_VERSION: (MalarCreasePairedCandidate, malar_crease_region.RULES_VERSION),
    malar_profile_region.SCHEMA_VERSION: (MalarProfilePairedCandidate, malar_profile_region.RULES_VERSION),
    forehead_profile_region.SCHEMA_VERSION: (ForeheadProfilePairedCandidate, forehead_profile_region.RULES_VERSION),
    brow_ridge_region.SCHEMA_VERSION: (BrowRidgePairedCandidate, brow_ridge_region.RULES_VERSION),
    mandibular_angle_region.SCHEMA_VERSION: (MandibularAnglePairedCandidate, mandibular_angle_region.RULES_VERSION),
    preauricular_transition_region.SCHEMA_VERSION: (PreauricularTransitionPairedCandidate, preauricular_transition_region.RULES_VERSION),
    temple_contour_region.SCHEMA_VERSION: (TempleContourPairedCandidate, temple_contour_region.RULES_VERSION),
    skin_texture_region.SCHEMA_VERSION: (SkinTexturePairedCandidate, skin_texture_region.RULES_VERSION),
    inner_c_region.SCHEMA_VERSION: (InnerCPairedCandidate, inner_c_region.RULES_VERSION),
}


@dataclass(frozen=True, slots=True)
class PlannedRetake:
    region_code: str
    subregion: str | None
    required_view: str
    action_code: str
    reason: str
    source: str
    photo_id: str | None
    obligations: tuple[tuple[str, str], ...]
    allowed_views: tuple[str, ...]

    def requirement(self):
        return dict(region_code=self.region_code, subregion=self.subregion,
                    required_view=self.required_view, action_code=self.action_code)


@dataclass(frozen=True, slots=True)
class RetakePlan:
    version: str
    items: tuple[PlannedRetake, ...]
    incomplete_regions: tuple[str, ...] = ()
    conflicting_regions: tuple[str, ...] = ()

    def candidate(self, wire):
        data = deepcopy(wire)
        findings = {o['observation_id']: o for o in data['observations']}
        photo_ids = {p['photo_id'] for p in data['photos']}
        for region, result in data['regions'].items():
            if result['conclusion'] == 'candidate_observed':
                # Only the redundant summary is derived. Original observation
                # references and every evidence entry still face the graph gate.
                check(all(pid in photo_ids for pid in result['evidence_photo_ids']), 'evidence_photo')
                check(all(oid in findings and findings[oid]['region_code'] == region
                    for oid in result['observation_ids']), 'observation_reference')
                result['evidence_photo_ids'] = sorted({e['photo_id'] for oid in result['observation_ids']
                    for e in findings[oid]['evidence']})
            items = [i for i in self.items if i.region_code == region]
            result['limitations'] = (['assessment_incomplete'] if region in self.incomplete_regions
                else ['conflicting_views'] if region in self.conflicting_regions
                else sorted({i.reason for i in items}))
            result['retake_requirements'] = _requirements(items)
        for photo in data['photos']:
            photo['retake_requirements'] = _requirements(i for i in self.items if i.photo_id == photo['photo_id'])
        return data


def _requirements(items):
    result = []
    for item in items:
        value = item.requirement()
        if value not in result:
            result.append(value)
    return result


def _withdraw_blocked_single_target(clean, draft, region, blocked_views, usable_ids, metadata):
    alternate_support = any(
        p.photo_id in usable_ids and p.region_checks[region].supported_features
        for p in draft.photos
    )
    if region in {mouth_corner_region.REGION, perioral_lines_region.REGION, marionette_lines_region.REGION, pericommissural_fullness_region.REGION, cheek_hollow_region.REGION, malar_crease_region.REGION, malar_profile_region.REGION, forehead_profile_region.REGION, brow_ridge_region.REGION, mandibular_angle_region.REGION, preauricular_transition_region.REGION, temple_contour_region.REGION} and alternate_support and any(
            p.photo_id in blocked_views and p.photo_id in usable_ids
            and "conflicting_views" in p.region_checks[region].reason_codes for p in draft.photos):
        # A competing usable view is not independent evidence of the same target.
        return None

    result = draft.regions[region]
    observations = [obs for obs in draft.observations if obs.region_code == region]
    evidence_ids = set(result.evidence_photo_ids)
    if result.conclusion == "candidate_observed" and len(observations) == 1:
        observation = observations[0]
        evidence = observation.evidence[0]
        if (result.assessment not in {"assessable", "partial"}
                or result.observation_ids != [observation.observation_id]
                or evidence_ids not in (set(), {evidence.photo_id})
                or evidence.photo_id not in metadata):
            return None
        if evidence.photo_id not in blocked_views:
            return clean
        if evidence.photo_id not in usable_ids or evidence.view != blocked_views[evidence.photo_id] or any(
                observation.observation_id in other.observation_ids
                for code, other in draft.regions.items() if code != region):
            return None
    elif (region == mentolabial_region.REGION and result.conclusion == "no_candidate_returned"
            and result.assessment == "assessable"):
        if observations or result.observation_ids or len(evidence_ids) != 1 or not evidence_ids <= metadata.keys():
            return None
        if evidence_ids.isdisjoint(blocked_views):
            return clean
        if not evidence_ids <= usable_ids:
            return None
    elif not (result.conclusion == "undetermined" and result.assessment in {"partial", "unassessable"}
            and not (observations or result.observation_ids or evidence_ids)):
        return None

    return dict(clean, regions={**clean["regions"], region: dict(
        assessment="partial" if alternate_support else "unassessable", conclusion="undetermined",
        observation_ids=[], evidence_photo_ids=[])},
        observations=[o for o in clean["observations"] if o["region_code"] != region])


def withdraw_blocked_single_targets(data, context):
    """Remove scoped contradictory claims while keeping the remaining wire subject to strict validation."""
    targets = {mentolabial_region.REGION: (mentolabial_region.TARGET, mentolabial_region.VIEWS)}
    front_targets = inner_c_region.FRONT_TARGETS_BY_VERSION.get(context.request.schema_version, {})
    targets.update({region: (target, ("front",)) for region, target in front_targets.items()
                    if region in {mouth_corner_region.REGION, perioral_lines_region.REGION,
                                  marionette_lines_region.REGION, pericommissural_fullness_region.REGION, cheek_hollow_region.REGION, malar_crease_region.REGION}})
    if context.request.schema_version in {malar_profile_region.SCHEMA_VERSION, forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
        targets[malar_profile_region.REGION] = (malar_profile_region.TARGET, malar_profile_region.VIEWS)
    if context.request.schema_version in {forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
        targets[forehead_profile_region.REGION] = (forehead_profile_region.TARGET, forehead_profile_region.VIEWS)
    if context.request.schema_version in {brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
        targets[brow_ridge_region.REGION] = (brow_ridge_region.TARGET, brow_ridge_region.VIEWS)
    if context.request.schema_version in {mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
        targets[mandibular_angle_region.REGION] = (mandibular_angle_region.TARGET, mandibular_angle_region.VIEWS)
    if context.request.schema_version in {preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
        targets[preauricular_transition_region.REGION] = (preauricular_transition_region.TARGET, preauricular_transition_region.VIEWS)
    if context.request.schema_version == inner_c_region.SCHEMA_VERSION:
        targets[temple_contour_region.REGION] = (temple_contour_region.TARGET, temple_contour_region.VIEWS)
        targets[inner_c_region.REGION] = (inner_c_region.TARGET, inner_c_region.VIEWS)
    metadata = {photo.photo_id: photo for photo in context.request.photos}
    blocked_by_region = {}
    photos = []
    for photo in data["photos"]:
        photo_id, view = photo.get("photo_id"), photo.get("observed_view")
        checks = dict(photo["region_checks"])
        for region, (target, views) in targets.items():
            part = checks.get(region)
            if not isinstance(part, dict):
                return data
            reasons = part.get("reason_codes")
            expected = [{"subregion": target.subregion, "features": [target.feature]}]
            if (region == inner_c_region.REGION and part.get('supported_features')
                    and (view not in views or part['supported_features'] != expected)):
                # Parse the original part before withdrawing a known local mismatch.
                # Unknown fields/enums and wrong subregions must remain failures.
                checked = parse(InnerCRegionCheck, part)
                if (len(checked.supported_features) != 1
                        or checked.supported_features[0].subregion != target.subregion
                        or checked.visible_subregions != [target.subregion]):
                    return data
                blocked_by_region.setdefault(region, {})[photo_id] = view
                checks[region] = dict(part, supported_features=[])
                continue
            # An off-view E04 capability is withdrawable only with an explicit
            # missing-view limitation. Any observation with wrong evidence
            # still fails the withdrawal preconditions or the final graph gate.
            missing_temple_view = (region == temple_contour_region.REGION
                and view in ("front", *inner_c_region.VIEWS, "unknown")
                and isinstance(reasons, list) and "missing_view" in reasons)
            if (region != inner_c_region.REGION
                    and (view in views or missing_temple_view) and part.get("supported_features") == expected
                    and part.get("visible_subregions") == [target.subregion]
                    and part.get("visibility") in ("complete", "partial") and isinstance(reasons, list)
                    and any(isinstance(code, str) and code in mentolabial_region.CAPABILITY_BLOCKERS
                            for code in reasons)):
                blocked_by_region.setdefault(region, {})[photo_id] = view
                checks[region] = dict(part, supported_features=[])
        photos.append(dict(photo, region_checks=checks))
    clean = dict(data, photos=photos) if blocked_by_region else data
    if context.request.schema_version in {skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
        clean = withdraw_ambiguous_skin_texture(clean, context)
    if not blocked_by_region:
        return clean

    # Validate the whole wire shape before dropping observations or references.
    draft = parse(PAIRED_CONTRACTS[context.request.schema_version][0], clean)
    local = {photo.photo_id: photo for photo in context.photo_checks}
    usable_ids = {p.photo_id for p in draft.photos
        if p.photo_id in local and p.face_count == 1
        and local[p.photo_id].technical_quality != "rejected" and local[p.photo_id].orientation_status != "conflict"
        and metadata[p.photo_id].declared_view in {"unknown", p.observed_view}}
    for region, blocked_views in blocked_by_region.items():
        clean = _withdraw_blocked_single_target(clean, draft, region, blocked_views, usable_ids, metadata)
        if clean is None:
            return data
    return clean


def _bind_photos(draft, context):
    version = context.request.schema_version
    local = {p.photo_id: p for p in context.photo_checks}
    metadata = {p.photo_id: p for p in context.request.photos}
    check({p.photo_id for p in draft.photos} == set(local), 'photo_binding')
    return [parse(VISION_CONTRACTS[version].photo, dict(p.model_dump(), retake_requirements=[],
        **local[p.photo_id].model_dump(exclude={'photo_id'}),
        **metadata[p.photo_id].model_dump(exclude={'photo_id'}))) for p in draft.photos]


def limit_b07_profile_only_assessment(draft, context):
    """Keep valid B07 observations when their referenced profiles lack a front overview."""
    region = "B07"
    result = draft.regions[region]
    if (result.assessment, result.conclusion) != ("assessable", "candidate_observed"):
        return draft
    observations = [o for o in draft.observations if o.region_code == region]
    if not observations or set(result.observation_ids) != {o.observation_id for o in observations}:
        return draft
    bound = {photo.photo_id: photo for photo in _bind_photos(draft, context)}
    evidence_ids = {e.photo_id for o in observations for e in o.evidence}
    if not evidence_ids <= bound.keys() or set(result.evidence_photo_ids) not in (set(), evidence_ids):
        return draft
    if not all(e.view in jawline_region.VIEWS and e.view == bound[e.photo_id].observed_view
               and permitted_view(region, e.subregion, o.feature, e.view)
               and supports(bound[e.photo_id], region, e.subregion, o.feature)
               for o in observations for e in o.evidence):
        return draft
    if _coverage_gap(region, [bound[pid] for pid in evidence_ids]) != ("front_view", None, None):
        return draft
    return draft.model_copy(update={"regions": {
        **draft.regions, region: result.model_copy(update={"assessment": "partial"}),
    }})


def withdraw_ambiguous_skin_texture(data, context):
    """Withdraw D04 evidence when a local blocker cannot be assigned to a side."""
    if not isinstance(data, dict) or not isinstance(data.get("photos"), list) or len(data["photos"]) != 2:
        return data
    region = skin_texture_region.REGION
    photos = []
    blocked_ids = []
    for photo in data["photos"]:
        if not isinstance(photo, dict) or not isinstance(photo.get("region_checks"), dict):
            return data
        checks = photo["region_checks"]
        raw = checks.get(region)
        if not isinstance(raw, dict):
            return data
        if (photo.get("observed_view") != "front" or not raw.get("reason_codes")
                or not isinstance(raw.get("supported_features"), list) or len(raw["supported_features"]) != 2):
            photos.append(photo)
            continue
        part = parse(SkinTextureRegionCheck, raw)
        blockers = set(part.reason_codes) - {"orientation_unknown"}
        if (blockers and blockers <= {"low_detail", "occluded", "quality_limited"}
                and {item.subregion for item in part.supported_features} == skin_texture_region.SUBREGIONS.keys()
                and all(item.features == ["texture"] for item in part.supported_features)):
            if (not isinstance(photo.get("reason_codes"), list)
                    or any(reason in ("low_detail", "occluded", "quality_limited") for reason in photo["reason_codes"])):
                return data
            blocked_ids.append(photo.get("photo_id"))
            photo = dict(photo, region_checks={**checks, region: dict(raw, supported_features=[])})
        photos.append(photo)
    if not blocked_ids:
        return data

    clean = dict(data, photos=photos)
    draft = parse(PAIRED_CONTRACTS[context.request.schema_version][0], clean)
    if any(p.face_count is not None and p.face_count > 1 for p in draft.photos):
        return data
    bound = {p.photo_id: p for p in _bind_photos(draft, context)}
    if not all(pid in bound and usable(bound[pid]) for pid in blocked_ids):
        return data
    result = draft.regions[region]
    associated = [o for o in draft.observations if o.region_code == region]
    ids = {o.observation_id for o in associated}
    evidence = {o.evidence[0].photo_id for o in associated}
    if (ids != set(result.observation_ids)
            or result.evidence_photo_ids and set(result.evidence_photo_ids) != evidence
            or any(ids.intersection(r.observation_ids) for code, r in draft.regions.items() if code != region)
            or len({o.subregion for o in associated}) != len(associated)):
        return data
    if associated:
        if (result.conclusion != "candidate_observed" or result.assessment not in {"partial", "assessable"}
                or result.assessment == "assessable" and len(associated) != 2):
            return data
        if evidence.isdisjoint(blocked_ids):
            return clean
        if len(evidence) != 1:
            return data
    elif result.conclusion != "undetermined" or result.assessment != "partial":
        return data

    alternate = any(usable(p) and p.region_checks[region].supported_features for p in bound.values())
    return dict(clean, regions={**clean["regions"], region: dict(
        assessment="partial" if alternate else "unassessable", conclusion="undetermined",
        observation_ids=[], evidence_photo_ids=[])},
        observations=[o for o in data["observations"] if o["region_code"] != region])


def prepare_mentolabial_candidate(data, context):
    """Withdraw illegal VERMILION capabilities and only the evidence that depends on them."""
    if not isinstance(data, dict) or not isinstance(data.get("photos"), list) or len(data["photos"]) != 2:
        return data
    # Multi-face scope is decided for the original pair. Keep the original
    # claims for strict validation instead of making the pair nonreportable
    # by removing its last observation or explicit empty result.
    if any(isinstance(photo, dict) and type(photo.get("face_count")) is int and photo["face_count"] > 1
           for photo in data["photos"]):
        return data
    region = "VERMILION"
    metadata = {p.photo_id for p in context.request.photos}
    removed = {}
    photos = []
    for photo in data["photos"]:
        if not isinstance(photo, dict) or not isinstance(photo.get("region_checks"), dict):
            return data
        photo_id, view = photo.get("photo_id"), photo.get("observed_view")
        if not isinstance(photo_id, str) or photo_id not in metadata:
            return data
        checks = photo["region_checks"]
        raw_part = checks.get(region)
        raw_capabilities = raw_part.get("supported_features") if isinstance(raw_part, dict) else None
        if not isinstance(raw_capabilities, list) or not any(
                isinstance(capability, dict) and (view != "front" or capability.get("features") != ["contour"])
                for capability in raw_capabilities):
            photos.append(photo)
            continue
        check_type = (InnerCRegionCheck if context.request.schema_version == inner_c_region.SCHEMA_VERSION
                      else MentolabialRegionCheck)
        part = parse(check_type, raw_part)
        kept = []
        for capability in part.supported_features:
            if view == "front" and capability.features == ["contour"]:
                kept.append(capability.model_dump())
            elif capability.subregion in ORAL_SUBREGIONS[region]:
                removed[photo_id, capability.subregion] = capability.features
            else:
                return data
        photos.append(dict(photo, region_checks={**checks, region: dict(raw_part, supported_features=kept)}))
    if not removed:
        return withdraw_blocked_single_targets(data, context)

    clean = withdraw_blocked_single_targets(dict(data, photos=photos), context)
    draft = parse(PAIRED_CONTRACTS[context.request.schema_version][0], clean)
    bound = {p.photo_id: p for p in _bind_photos(draft, context)}
    result = draft.regions[region]
    associated = [o for o in draft.observations if o.region_code == region]
    ids = set(result.observation_ids)
    evidence_ids = set(result.evidence_photo_ids)
    if ids != {o.observation_id for o in associated} or not evidence_ids <= bound.keys():
        return data
    if any(ids.intersection(other.observation_ids) for code, other in draft.regions.items() if code != region):
        return data

    if result.conclusion == "candidate_observed" and result.assessment in {"assessable", "partial"} and associated:
        validate_conflicts(associated)
        changed = False
        observations = []
        remaining_ids = set()
        remaining_photos = set()
        for observation in draft.observations:
            if observation.region_code != region:
                observations.append(observation.model_dump())
                continue
            evidence = []
            for item in observation.evidence:
                if (item.photo_id, item.subregion) in removed:
                    if (observation.feature not in removed[item.photo_id, item.subregion]
                            or item.view != bound[item.photo_id].observed_view or not usable(bound[item.photo_id])):
                        return data
                    changed = True
                else:
                    evidence.append(item.model_dump())
                    remaining_photos.add(item.photo_id)
            if evidence:
                observations.append(dict(observation.model_dump(), evidence=evidence))
                remaining_ids.add(observation.observation_id)
        if not changed:
            return clean
        if not remaining_photos <= bound.keys():
            return data
        if remaining_ids:
            complete = coverage_complete(region, [bound[pid] for pid in remaining_photos])
            return dict(clean, observations=observations, regions={**clean["regions"], region: dict(
                assessment=result.assessment if complete else "partial", conclusion="candidate_observed",
                observation_ids=[oid for oid in result.observation_ids if oid in remaining_ids],
                evidence_photo_ids=[])})
        clean = dict(clean, observations=observations)
    elif result.conclusion == "no_candidate_returned" and result.assessment == "assessable" and not associated:
        if not evidence_ids or not all(usable(bound[pid]) for pid in evidence_ids):
            return data
        removed_photos = {pid for (pid, _), features in removed.items() if "contour" in features}
        kept_ids = [pid for pid in result.evidence_photo_ids if bound[pid].region_checks[region].supported_features]
        if not evidence_ids <= removed_photos.union(kept_ids):
            return data
        if evidence_ids.isdisjoint(removed_photos):
            return clean
        if coverage_complete(region, [bound[pid] for pid in kept_ids]):
            return dict(clean, regions={**clean["regions"], region: dict(
                result.model_dump(), evidence_photo_ids=kept_ids)})
    else:
        return clean

    visible = any(usable(p) and p.observed_view == "front" and p.region_checks[region].visible_subregions
                  for p in bound.values())
    return dict(clean, regions={**clean["regions"], region: dict(
        assessment="partial" if visible else "unassessable", conclusion="undetermined",
        observation_ids=[], evidence_photo_ids=[])})


def generate_retake_plan(candidate, context):
    """Use capability gaps and scoped causes, never absence of observations."""
    version = context.request.schema_version
    candidate_type, rules_version = PAIRED_CONTRACTS[version]
    draft = parse(candidate_type, candidate)
    photos = _bind_photos(draft, context)
    items = []
    incomplete_regions = []
    conflicting_regions = []

    def add(region, sub, view, action, reason, source, photo=None, obligation=(), allowed=()):
        item = PlannedRetake(region, sub, view, action, reason, source,
            photo.photo_id if photo is not None else None, tuple(obligation), tuple(allowed))
        if item not in items:
            items.append(item)

    for region, result in draft.regions.items():
        if result.assessment not in {'partial', 'unassessable'}:
            continue
        start = len(items)
        # Scope and orientation are not shape claims. The original graph gate
        # still decides whether the requested state/observations are legal.
        if any(p.face_count is not None and p.face_count > 1 for p in photos) or not any(p.face_count == 1 for p in photos):
            reason = ('multiple_faces' if any(p.face_count is not None and p.face_count > 1 for p in photos)
                      else 'no_face' if all(p.face_count == 0 for p in photos) else 'face_unknown')
            add(region, None, 'unknown', 'single_person', reason, 'face_scope')
            continue
        if ((result.assessment, result.conclusion) == ('partial', 'undetermined')
                and has_front_photo_conflict(region, photos, schema_version=version)):
            conflicting_regions.append(region)
            continue
        if (region == inner_c_region.REGION and result.conclusion == "undetermined"
                and incomplete_assessment_has_no_photo_gap(region, result, photos, schema_version=version)):
            incomplete_regions.append(region)
            continue
        targets = list(_targets(region, None, version))
        evidence_photo = None
        if region in {skin_texture_region.REGION, inner_c_region.REGION}:
            evidence_photo = next((p for p in photos
                if any(supports(p, region, sub, feature) for sub, feature in targets)), None)
        if region == jawline_region.REGION and jawline_split_coverage(photos):
            add(region, None, 'unknown', 'add_view', 'missing_view', 'capability_gap',
                obligation=targets, allowed=jawline_region.VIEWS)
        # Keep independently justified improvements, including front detail
        # when a separate side capability is also missing.
        for p in photos:
            if p.face_count != 1 or evidence_photo is not None and p is not evidence_photo:
                continue
            reasons = _photo_reasons(p, region)
            applicable = [(s, f) for s, f in targets if p.observed_view in allowed_views(region, s, f)]
            applicable.extend((o.subregion, o.feature) for o in draft.observations
                if o.region_code == region and any(e.photo_id == p.photo_id for e in o.evidence))
            if p.observed_view == 'unknown':
                applicable = targets
            if region == skin_texture_region.REGION:
                applicable = [(sub, feature) for sub, feature in targets
                    if p.observed_view in {"front", "unknown"} and not supports(p, region, sub, feature)]
            front_overview = region in {'B07', 'C08'} and p.observed_view == 'front'
            if not applicable and not front_overview:
                continue
            # Front overview direction is independent of quality and profile capabilities.
            if region == 'B07' and front_overview and (p.orientation_status == 'conflict'
                    or p.declared_view not in {'unknown', p.observed_view}):
                add(region, None, 'unknown', 'confirm_orientation', 'view_conflict',
                    'orientation', p, allowed=('front',))
            for reason, action in [('occluded', 'remove_occlusion'), ('low_detail', 'increase_detail'),
                                   ('quality_limited', 'increase_detail')]:
                if reason in reasons:
                    if reason == 'quality_limited' and 'exposure' in p.quality_reasons:
                        action = 'even_lighting'
                    source = 'local_quality' if (reason == 'low_detail' and set(p.quality_reasons) & {'blur', 'low_resolution'}
                        or reason == 'quality_limited' and 'exposure' in p.quality_reasons) else 'model_quality'
                    local_sub = applicable[0][0] if region == skin_texture_region.REGION and len(applicable) == 1 else None
                    add(region, local_sub, p.observed_view, action, reason, source, p,
                        applicable, (p.observed_view,))
        for sub, feature in targets:
            allowed = tuple(allowed_views(region, sub, feature))
            capable = [p for p in photos if supports(p, region, sub, feature) and p.observed_view in allowed]
            if any(feature != 'asymmetry' or p.orientation_status == 'confirmed' for p in capable):
                continue
            if feature == 'asymmetry' and capable:
                add(region, sub, 'front', 'confirm_orientation', 'orientation_unknown',
                    'orientation', obligation=((sub, feature),), allowed=allowed)
                continue
            # Conflicts/unknown direction cannot be repaired by guessing another
            # view. Preserve them as orientation work, without changing evidence.
            conflicting = [p for p in photos if p.observed_view in allowed and (p.orientation_status == 'conflict'
                or p.declared_view not in {'unknown', p.observed_view})]
            if conflicting:
                add(region, sub, 'unknown', 'confirm_orientation', 'view_conflict', 'orientation',
                    obligation=((sub, feature),), allowed=allowed)
                continue
            if any(i.region_code == region and i.source in {'local_quality', 'model_quality'}
                   and i.required_view in allowed for i in items[start:]):
                continue
            view = allowed[0] if len(allowed) == 1 and not any(p.observed_view == allowed[0] for p in photos) else 'unknown'
            add(region, sub, view, 'add_view', 'missing_view', 'capability_gap',
                obligation=((sub, feature),), allowed=allowed)
        if region in {'B07', 'C08'} and not any(usable(p) and p.observed_view == 'front'
                and set(p.region_checks[region].visible_subregions) == SUBREGIONS[region] for p in photos):
            if not any(i.region_code == region and i.required_view == 'front' for i in items[start:]):
                view = 'unknown' if any(p.observed_view == 'front' for p in photos) else 'front'
                add(region, None, view, 'add_view', 'missing_view', 'front_overview', allowed=('front',))
        if len(items) == start:
            if incomplete_assessment_has_no_photo_gap(region, result, photos, schema_version=version):
                incomplete_regions.append(region)
                continue
            reasons = {code for photo in photos
                       for code in (*photo.reason_codes, *photo.region_checks[region].reason_codes)}
            capture_backend_plan_failure('limited_state_without_basis', region_code=region,
                                         assessment=result.assessment, conclusion=result.conclusion,
                                         reason_codes=tuple(sorted(reasons)))
        check(len(items) > start, 'backend_retake_plan')
    return RetakePlan(rules_version, tuple(sorted(items, key=lambda i: (
        i.region_code, i.subregion or '', i.required_view, i.action_code, i.photo_id or '', i.reason, i.obligations))),
        tuple(sorted(incomplete_regions)), tuple(sorted(conflicting_regions)))
