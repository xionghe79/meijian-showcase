"""Whitelist-only metadata from canonical validation, never a second validator."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import get_args


@dataclass(frozen=True, slots=True)
class PermittedViewDiagnostic:
    photo_id: str
    region_code: str
    subregion: str
    feature: str
    observed_view: str
    allowed_views: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RegionEvidenceDiagnostic:
    region_code: str
    summary_photo_ids: tuple[str, ...]
    observation_photo_ids: tuple[str, ...]
    missing_photo_ids: tuple[str, ...]
    extra_photo_ids: tuple[str, ...]
    unknown_photo_count: int


@dataclass(frozen=True, slots=True)
class EvidenceSupportDiagnostic:
    photo_id: str
    region_code: str
    subregion: str
    feature: str
    reason: str


@dataclass(frozen=True, slots=True)
class RegionCheckDiagnostic:
    rule: str
    photo_id: str | None = None
    region_code: str | None = None
    observed_view: str | None = None
    supported_features: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class RetakeDiagnostic:
    region_code: str
    subregion: str | None
    required_view: str | None
    action_code: str
    scope: str
    photo_id: str | None
    missing_targets: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ExpandedRetakeDiagnostic(RetakeDiagnostic):
    validation_rule: str | None = None


@dataclass(frozen=True, slots=True)
class BackendPlanDiagnostic:
    rule: str
    region_code: str
    assessment: str
    conclusion: str | None = None
    reason_codes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ObservationLimitDiagnostic:
    actual_count: int
    max_count: int


@dataclass(frozen=True, slots=True)
class CoverageDiagnostic:
    region_code: str
    photo_ids: tuple[str, ...]
    reason: str
    subregion: str | None
    feature: str | None


@dataclass(frozen=True, slots=True)
class CandidateDiagnostic:
    category: str
    location: str | None
    view_context: PermittedViewDiagnostic | None = None
    evidence_context: RegionEvidenceDiagnostic | None = None
    region_check_context: RegionCheckDiagnostic | None = None
    retake_context: RetakeDiagnostic | None = None
    backend_plan_context: BackendPlanDiagnostic | None = None
    support_context: EvidenceSupportDiagnostic | None = None
    observation_limit: ObservationLimitDiagnostic | None = None
    coverage_context: CoverageDiagnostic | None = None


@dataclass(slots=True)
class _Collection:
    detail: CandidateDiagnostic | None = None
    duplicate: bool = False
    photo_ids: tuple[str, ...] = field(default=(), repr=False)
    region_check_pending: bool = False
    schema_version: str = "meijian.vision.v1"


_ACTIVE = ContextVar("meijian_candidate_diagnostic", default=None)
_CANDIDATE_PHOTO_MODELS = frozenset({
    "CandidatePhoto", "PairedPhotoCandidate", "LateralCanthusCandidatePhoto", "LateralCanthusPairedPhotoCandidate",
    "UnderEyeCandidatePhoto", "UnderEyePairedPhotoCandidate",
    "BrowTailCandidatePhoto", "BrowTailPairedPhotoCandidate",
    "EyeShapeCandidatePhoto", "EyeShapePairedPhotoCandidate",
    "TearTroughCandidatePhoto", "TearTroughPairedPhotoCandidate",
    "MentolabialCandidatePhoto", "MentolabialPairedPhotoCandidate",
    "MouthCornerCandidatePhoto", "MouthCornerPairedPhotoCandidate",
    "PerioralLinesCandidatePhoto", "PerioralLinesPairedPhotoCandidate",
    "MarionetteLinesCandidatePhoto", "MarionetteLinesPairedPhotoCandidate",
    "PericommissuralFullnessCandidatePhoto", "PericommissuralFullnessPairedPhotoCandidate",
    "CheekHollowCandidatePhoto", "CheekHollowPairedPhotoCandidate",
    "MalarCreaseCandidatePhoto", "MalarCreasePairedPhotoCandidate",
    "MalarProfileCandidatePhoto", "MalarProfilePairedPhotoCandidate",
    "ForeheadProfileCandidatePhoto", "ForeheadProfilePairedPhotoCandidate",
    "BrowRidgeCandidatePhoto", "BrowRidgePairedPhotoCandidate",
    "MandibularAngleCandidatePhoto", "MandibularAnglePairedPhotoCandidate",
    "PreauricularTransitionCandidatePhoto", "PreauricularTransitionPairedPhotoCandidate",
    "TempleContourCandidatePhoto", "TempleContourPairedPhotoCandidate",
    "SkinTextureCandidatePhoto", "SkinTexturePairedPhotoCandidate",
    "InnerCCandidatePhoto", "InnerCPairedPhotoCandidate",
})
_MODELS = _CANDIDATE_PHOTO_MODELS | {
    "PairedCandidate", "PairedRegionCandidate", "CandidateData", "RegionResult", "Observation",
    "Evidence", "RegionCheck", "SupportedFeatures", "RetakeRequirement", "PhotoCheck", "VisionResponse",
    "LateralCanthusPairedCandidate", "LateralCanthusObservation", "LateralCanthusEvidence",
    "LateralCanthusRegionCheck", "LateralCanthusSupportedFeatures",
    "UnderEyePairedCandidate", "UnderEyeObservation", "UnderEyeEvidence",
    "UnderEyeRegionCheck", "UnderEyeSupportedFeatures",
    "BrowTailPairedCandidate", "BrowTailObservation", "BrowTailEvidence",
    "BrowTailRegionCheck", "BrowTailSupportedFeatures",
    "EyeShapePairedCandidate", "EyeShapeObservation", "EyeShapeEvidence",
    "EyeShapeRegionCheck", "EyeShapeSupportedFeatures",
    "TearTroughPairedCandidate", "TearTroughObservation", "TearTroughEvidence",
    "TearTroughRegionCheck", "TearTroughSupportedFeatures",
    "MentolabialPairedCandidate", "MentolabialObservation", "MentolabialEvidence",
    "MentolabialRegionCheck", "MentolabialSupportedFeatures",
    "MouthCornerPairedCandidate", "MouthCornerObservation", "MouthCornerEvidence",
    "MouthCornerRegionCheck", "MouthCornerSupportedFeatures",
    "PerioralLinesPairedCandidate", "PerioralLinesObservation", "PerioralLinesEvidence",
    "MarionetteLinesPairedCandidate", "MarionetteLinesObservation", "MarionetteLinesEvidence",
    "PericommissuralFullnessPairedCandidate", "PericommissuralFullnessObservation", "PericommissuralFullnessEvidence",
    "CheekHollowPairedCandidate", "CheekHollowObservation", "CheekHollowEvidence",
    "MalarCreasePairedCandidate", "MalarCreaseObservation", "MalarCreaseEvidence",
    "MalarProfilePairedCandidate", "MalarProfileObservation", "MalarProfileEvidence",
    "ForeheadProfilePairedCandidate", "ForeheadProfileObservation", "ForeheadProfileEvidence",
    "BrowRidgePairedCandidate", "BrowRidgeObservation", "BrowRidgeEvidence",
    "MandibularAnglePairedCandidate", "MandibularAngleObservation", "MandibularAngleEvidence",
    "PreauricularTransitionPairedCandidate", "PreauricularTransitionObservation", "PreauricularTransitionEvidence",
    "TempleContourPairedCandidate", "TempleContourObservation", "TempleContourEvidence",
    "SkinTexturePairedCandidate", "SkinTextureObservation", "SkinTextureEvidence",
    "InnerCPairedCandidate", "InnerCObservation", "InnerCEvidence",
    "PerioralLinesRegionCheck", "PerioralLinesSupportedFeatures",
    "MarionetteLinesRegionCheck", "MarionetteLinesSupportedFeatures",
    "PericommissuralFullnessRegionCheck", "PericommissuralFullnessSupportedFeatures",
    "CheekHollowRegionCheck", "CheekHollowSupportedFeatures",
    "MalarCreaseRegionCheck", "MalarCreaseSupportedFeatures",
    "MalarProfileRegionCheck", "MalarProfileSupportedFeatures",
    "ForeheadProfileRegionCheck", "ForeheadProfileSupportedFeatures",
    "BrowRidgeRegionCheck", "BrowRidgeSupportedFeatures",
    "MandibularAngleRegionCheck", "MandibularAngleSupportedFeatures",
    "PreauricularTransitionRegionCheck", "PreauricularTransitionSupportedFeatures",
    "TempleContourRegionCheck", "TempleContourSupportedFeatures",
    "SkinTextureRegionCheck", "SkinTextureSupportedFeatures",
    "InnerCRegionCheck", "InnerCSupportedFeatures",
}
REGION_CHECK_RULES = {
    "supported_subregion_visible": "supported_features 中的子区域必须出现在 visible_subregions 中",
    "hidden_region_empty": "visibility 为 none/unknown 时，visible_subregions 和 supported_features 必须都为空",
    "visible_region_nonempty": "visibility 为 complete/partial 时，visible_subregions 必须非空",
    "limited_region_reason": "visibility 不是 complete 时，reason_codes 必须非空",
    "photo_face_assessability": "人脸数量与逐图可评估状态不一致",
    "photo_region_keys": "该照片的 region_checks 必须包含契约要求的全部 20 个部位",
    "photo_mouth_corner_region_keys": "该照片的 region_checks 必须包含契约要求的全部 21 个部位",
    "photo_marionette_lines_region_keys": "该照片的 region_checks 必须包含契约要求的全部 23 个部位",
    "photo_pericommissural_fullness_region_keys": "该照片的 region_checks 必须包含契约要求的全部 24 个部位",
    "photo_cheek_hollow_region_keys": "该照片的 region_checks 必须包含契约要求的全部 25 个部位",
    "photo_malar_crease_region_keys": "该照片的 region_checks 必须包含契约要求的全部 26 个部位",
    "photo_malar_profile_region_keys": "该照片的 region_checks 必须包含契约要求的全部 27 个部位",
    "photo_forehead_profile_region_keys": "该照片的 region_checks 必须包含契约要求的全部 28 个部位",
    "photo_brow_ridge_region_keys": "该照片的 region_checks 必须包含契约要求的全部 29 个部位",
    "photo_mandibular_angle_region_keys": "该照片的 region_checks 必须包含契约要求的全部 30 个部位",
    "photo_preauricular_transition_region_keys": "该照片的 region_checks 必须包含契约要求的全部 31 个部位",
    "photo_temple_contour_region_keys": "该照片的 region_checks 必须包含契约要求的全部 32 个部位",
    "photo_perioral_lines_region_keys": "该照片的 region_checks 必须包含契约要求的全部 22 个部位",
    "photo_subregion_membership": "逐图可见子区不属于对应部位",
    "photo_complete_subregions": "visibility 为 complete 时必须列齐该部位的全部规定子区",
    "photo_capability_blocked": "C07 同时声明了折线能力和阻止判读该折线的局部限制",
    "photo_mouth_corner_capability_blocked": "C05 同时声明了交会轮廓能力和阻止判读该轮廓的局部限制",
    "photo_marionette_lines_capability_blocked": "C04 的折线能力与局部限制矛盾",
    "photo_pericommissural_fullness_capability_blocked": "C06 的局部轮廓能力与局部限制矛盾",
    "photo_cheek_hollow_capability_blocked": "B05 的局部内收轮廓能力与局部限制矛盾",
    "photo_malar_crease_capability_blocked": "B03 的局部折线能力与局部限制矛盾",
    "photo_malar_profile_capability_blocked": "B06 的侧面轮廓能力与局部限制矛盾",
    "photo_forehead_profile_capability_blocked": "A01 的侧面轮廓能力与局部限制矛盾",
    "photo_brow_ridge_capability_blocked": "A02 的侧面轮廓能力与局部限制矛盾",
    "photo_mandibular_angle_capability_blocked": "C10 的侧面轮廓能力与局部限制矛盾",
    "photo_preauricular_transition_capability_blocked": "D01 的耳前衔接能力与局部限制矛盾",
    "photo_temple_contour_capability_blocked": "E04 的颞侧轮廓能力与局部限制矛盾",
    "photo_perioral_lines_capability_blocked": "C03 同时声明了短折线能力和阻止判读该折线的局部限制",
    "photo_capability_view_or_feature": "逐图支持属性与所属部位、子区或观察视角不匹配",
    "photo_skin_texture_view": "D04 仅允许观察视角为正面的照片声明纹理能力",
    "photo_skin_texture_feature": "D04 每个受支持面颊子区的属性列表只能包含 texture",
    "photo_skin_texture_photo_limit": "D04 纹理能力与照片级低细节、遮挡或质量受限声明冲突",
    "photo_skin_texture_both_sides_limited": "D04 声明两侧均支持纹理，同时记录了部位级限制",
    "photo_skin_texture_unsupported_local_limit": "D04 仅一侧声明支持纹理，部位级限制含不适用的编码",
    "photo_single_face_visibility": "只有单人照片可把部位标为 complete 或 partial",
}
BACKEND_PLAN_RULES = {
    "limited_state_without_basis": "受限状态未匹配到可用的能力缺口或局部补拍依据；不编造补拍，也不自动升级状态",
}
GRAPH_RULES = {
    "assessment_incomplete": "评估未完成的例外缺少完整照片能力依据，或存在真实补拍原因，不能用该标记代替补拍或证据校验",
    "backend_retake_plan": "后端补拍方案无法与能力缺口及固定规则一致，报告未发布",
    "photo_binding": "返回的照片集合与本次输入不一致",
    "declared_metadata": "返回的视角或镜像声明与本次输入不一致",
    "provider_failure_reserved": "模型使用了仅供后端服务失败使用的限制码",
    "retake_required": "无法完整评估时缺少补拍要求",
    "missing_view_retake": "声明缺少视角但未提供增加视角的补拍要求",
    "requested_regions": "部位评估范围与本次请求不一致",
    "retake_region": "补拍要求引用了其他部位",
    "retake_view": "补拍视角不适用于对应部位、子区域的观察属性",
    "retake_existing_view": "本次集合已有可用同角度照片，应说明需改善的细节或遮挡，不能标为缺少该角度",
    "retake_target_covered": "指定补拍视角不能补足对应目标当前缺少的可见能力",
    "retake_action_reason": "补拍动作缺少对应受限原因或同角度照片的局部依据",
    "observation_reference": "部位引用的观察不存在或属于其他部位",
    "evidence_photo": "证据引用了本次集合之外的照片",
    "region_evidence": "部位证据照片与所引用观察的证据并集不一致",
    "no_candidate_evidence": "无候选结论缺少可用且支持观察的照片证据",
    "mouth_corner_explicit_empty": "当前口角形态实验不支持显式空候选结论",
    "marionette_lines_explicit_empty": "当前木偶纹实验不支持显式空候选结论",
    "pericommissural_fullness_explicit_empty": "当前口角囊袋实验不支持显式空候选结论",
    "cheek_hollow_explicit_empty": "当前颊凹实验不支持显式空候选结论",
    "malar_crease_explicit_empty": "当前颧颊斜向折线实验不支持显式空候选结论",
    "malar_profile_explicit_empty": "当前颧颊侧面轮廓实验不支持显式空候选结论",
    "forehead_profile_explicit_empty": "当前额部侧面轮廓实验不支持显式空候选结论",
    "brow_ridge_explicit_empty": "当前眉上局部轮廓实验不支持显式空候选结论",
    "mandibular_angle_explicit_empty": "当前下颌后部局部转折实验不支持显式空候选结论",
    "preauricular_transition_explicit_empty": "当前耳前侧颊衔接实验不支持显式空候选结论",
    "inner_c_explicit_empty": "内 C 单段实验不支持显式空候选",
    "photo_inner_c_capability_blocked": "内 C 的斜侧轮廓能力与局部限制矛盾",
    "skin_texture_explicit_empty": "面颊粗略纹理不支持显式空候选",
    "skin_texture_single_front": "面颊纹理须来自同一张正面图",
    "skin_texture_complete": "两处面颊均有观察才可声明完整覆盖",
    "temple_contour_explicit_empty": "当前太阳穴轮廓实验不支持显式空候选结论",
    "perioral_lines_explicit_empty": "当前口周纹实验不支持显式空候选结论",
    "complete_coverage": "完整可评估声明缺少必需的视角、子区域、属性或方向证据",
    "partial_evidence": "局部可评估声明缺少可用的可见子区域",
    "midface_conflict": "面中部位的候选状态与可用正面图上的冲突记录不一致",
    "upper_lid_conflict": "上睑候选状态与可用正面图上的冲突记录不一致",
    "brow_conflict": "眉部候选状态与可用正面图上的冲突记录不一致",
    "forehead_conflict": "额部候选状态与可用正面图上的冲突记录不一致",
    "tear_trough_conflict": "眼下内侧折线候选状态与可用正面图上的冲突记录不一致",
    "eye_shape_conflict": "眼裂上缘或下睑邻缘的候选状态与正面图上的冲突记录不一致",
    "brow_tail_conflict": "眉尾候选状态与可用正面图上的冲突记录不一致",
    "under_eye_conflict": "眼下明暗候选状态与可用正面图上的冲突记录不一致",
    "lateral_canthus_conflict": "外眼角候选状态与可用正面图上的冲突记录不一致",
    "glabella_conflict": "眉间候选状态与可用正面图上的冲突记录不一致",
    "observation_ownership": "观察未被部位引用或被重复引用",
    "evidence_support": "对应照片不可用或未声明支持该子区域及观察属性",
    "evidence_view": "证据视角与对应照片的观察视角不一致",
    "permitted_view": "该部位及观察属性不允许使用此视角",
    "orientation_required": "方向尚未核验却输出了左、右或双侧观察",
    "asymmetry_front": "不对称观察缺少正面证据",
    "comparable_conflict": "可比视角下同侧、同参照及同属性维度存在互斥观察",
    "perspective_uncertainty": "不可比视角的不同外观缺少双方的透视不确定标记",
    "status_consistency": "报告状态与后端推导状态不一致",
    "nonreportable_state": "无可发布结果的状态仍含观察、结论或不合规的补拍要求",
}
_CATEGORIES = {
    "missing": "missing_field", "extra_forbidden": "extra_field",
    "literal_error": "invalid_enum", "value_error": "internal_relation",
    "too_short": "collection_constraint", "too_long": "collection_constraint",
    **{name: "type_error" for name in (
        "int_type", "string_type", "list_type", "dict_type", "model_type",
        "bool_type", "float_type", "model_attributes_type", "none_required")},
    **{name: "value_constraint" for name in (
        "greater_than_equal", "less_than_equal", "greater_than", "less_than",
        "string_pattern_mismatch", "string_too_short", "string_too_long")},
}


@contextmanager
def collect_candidate_diagnostic(*, photo_ids=(), schema_version="meijian.vision.v1"):
    """Keep only the first sanitized failure; restore context on every exit."""
    collection = _Collection(photo_ids=photo_ids if type(photo_ids) is tuple and len(photo_ids) <= 3
        and all(type(pid) is str for pid in photo_ids) and len(set(photo_ids)) == len(photo_ids) else (),
        schema_version=schema_version)
    token = _ACTIVE.set(collection)
    try:
        yield collection
    finally:
        _ACTIVE.reset(token)


def note_duplicate_failure():
    collection = _ACTIVE.get()
    if collection is not None and collection.detail is None:
        collection.duplicate = True


def capture_region_check_failure(rule):
    """Record the failed canonical invariant, without retaining the candidate."""
    collection = _ACTIVE.get()
    if (collection is not None and collection.detail is None
            and type(rule) is str and rule in REGION_CHECK_RULES):
        collection.detail = CandidateDiagnostic("internal_relation", "RegionCheck",
            region_check_context=RegionCheckDiagnostic(rule))
        collection.region_check_pending = True


def capture_paired_photo_failure(rule, *, photo_id, region_code, observed_view=None, supported_features=None):
    from . import mentolabial_region, mouth_corner_region, marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region, perioral_lines_region

    collection = _ACTIVE.get()
    if collection is None or collection.detail is not None or rule not in REGION_CHECK_RULES:
        return
    location = {
        mentolabial_region.SCHEMA_VERSION: "MentolabialCandidatePhoto",
        mouth_corner_region.SCHEMA_VERSION: "MouthCornerCandidatePhoto",
        perioral_lines_region.SCHEMA_VERSION: "PerioralLinesCandidatePhoto",
        marionette_lines_region.SCHEMA_VERSION: "MarionetteLinesCandidatePhoto",
        pericommissural_fullness_region.SCHEMA_VERSION: "PericommissuralFullnessCandidatePhoto",
        cheek_hollow_region.SCHEMA_VERSION: "CheekHollowCandidatePhoto",
        malar_crease_region.SCHEMA_VERSION: "MalarCreaseCandidatePhoto",
        malar_profile_region.SCHEMA_VERSION: "MalarProfileCandidatePhoto",
        forehead_profile_region.SCHEMA_VERSION: "ForeheadProfileCandidatePhoto",
        brow_ridge_region.SCHEMA_VERSION: "BrowRidgeCandidatePhoto",
        mandibular_angle_region.SCHEMA_VERSION: "MandibularAngleCandidatePhoto",
        preauricular_transition_region.SCHEMA_VERSION: "PreauricularTransitionCandidatePhoto",
        temple_contour_region.SCHEMA_VERSION: "TempleContourCandidatePhoto",
        skin_texture_region.SCHEMA_VERSION: "SkinTextureCandidatePhoto",
        inner_c_region.SCHEMA_VERSION: "InnerCCandidatePhoto",
    }.get(collection.schema_version)
    if location is None:
        return
    if collection.schema_version == mouth_corner_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_mouth_corner_region_keys"
    if collection.schema_version == perioral_lines_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_perioral_lines_region_keys"
    if collection.schema_version == marionette_lines_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_marionette_lines_region_keys"
    if collection.schema_version == pericommissural_fullness_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_pericommissural_fullness_region_keys"
    if collection.schema_version == cheek_hollow_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_cheek_hollow_region_keys"
    if collection.schema_version == malar_crease_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_malar_crease_region_keys"
    if collection.schema_version == malar_profile_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_malar_profile_region_keys"
    if collection.schema_version == forehead_profile_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_forehead_profile_region_keys"
    if collection.schema_version == brow_ridge_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_brow_ridge_region_keys"
    if collection.schema_version == mandibular_angle_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_mandibular_angle_region_keys"
    if collection.schema_version == preauricular_transition_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_preauricular_transition_region_keys"
    if collection.schema_version == temple_contour_region.SCHEMA_VERSION and rule == "photo_region_keys":
        rule = "photo_temple_contour_region_keys"
    label = (("P01", "P02", "P03")[collection.photo_ids.index(photo_id)]
             if photo_id in collection.photo_ids else None)
    region = region_code if region_code in _diagnostic_subregions(collection) else None
    view, features = None, None
    if rule == 'photo_capability_view_or_feature' and label is not None and region is not None:
        from .vision_contract import View, Feature
        if type(observed_view) is str and observed_view in get_args(View):
            view = observed_view
        allowed = set(get_args(Feature)) | {'crease', 'texture'}
        if (type(supported_features) in {tuple, list} and len(supported_features) <= len(allowed)
                and all(type(item) is str and item in allowed for item in supported_features)):
            features = tuple(supported_features)
    collection.detail = CandidateDiagnostic("internal_relation", location,
        region_check_context=RegionCheckDiagnostic(rule, label, region, view, features))


def _bind_region_check_context(collection, error, data):
    # Only the enclosing CandidatePhoto may enrich the first nested failure once.
    collection.region_check_pending = False
    locations = [e["loc"] for e in error.errors(include_input=False, include_context=False, include_url=False)
        if e["type"] == "value_error" and len(e["loc"]) == 2 and e["loc"][0] == "region_checks"]
    # Field type errors can precede the captured invariant. Multiple redacted
    # nested failures cannot be uniquely attributed, so retain unknown context.
    if len(locations) != 1:
        return
    loc = locations[0]
    regions = _diagnostic_subregions(collection)
    if not (len(loc) == 2 and loc[0] == "region_checks" and type(loc[1]) is str
            and loc[1] in regions):
        return
    pid = data.get("photo_id") if type(data) is dict else None
    label = (("P01", "P02", "P03")[collection.photo_ids.index(pid)]
        if type(pid) is str and pid in collection.photo_ids else None)
    context = replace(collection.detail.region_check_context, photo_id=label, region_code=loc[1])
    collection.detail = replace(collection.detail, region_check_context=context)


def capture_graph_failure(rule):
    """Only backend-owned rule names escape; no IDs, candidate values or errors."""
    collection = _ACTIVE.get()
    if (collection is not None and collection.detail is None
            and type(rule) is str and rule in GRAPH_RULES):
        collection.detail = CandidateDiagnostic("graph_rule", rule)


def _diagnostic_subregions(collection, *, include_jawline=False):
    from . import jawline_region, inner_c_region, skin_texture_region
    from .vision_contract import JAWLINE_SUBREGIONS, SUBREGIONS, VISION_CONTRACTS
    if collection.schema_version in inner_c_region.FRONT_TARGETS_BY_VERSION:
        return VISION_CONTRACTS[collection.schema_version].subregions
    if include_jawline and collection.schema_version == jawline_region.SCHEMA_VERSION:
        return JAWLINE_SUBREGIONS
    return SUBREGIONS


def capture_backend_plan_failure(rule, *, region_code, assessment, conclusion=None, reason_codes=()):
    collection = _ACTIVE.get()
    if collection is None or collection.detail is not None:
        return
    from .vision_contract import Reason, RegionConclusion

    regions = _diagnostic_subregions(collection, include_jawline=True)
    allowed_reasons = get_args(Reason)
    if (type(rule) is str and rule in BACKEND_PLAN_RULES
            and type(region_code) is str and region_code in regions
            and type(assessment) is str and assessment in {"partial", "unassessable"}
            and (conclusion is None or type(conclusion) is str and conclusion in get_args(RegionConclusion))
            and type(reason_codes) is tuple and len(reason_codes) <= len(allowed_reasons)
            and all(type(code) is str and code in allowed_reasons for code in reason_codes)):
        collection.detail = CandidateDiagnostic("graph_rule", "backend_retake_plan",
            backend_plan_context=BackendPlanDiagnostic(rule, region_code, assessment, conclusion,
                                                      tuple(sorted(set(reason_codes)))))


_RETAKE_VALIDATION_RULES = frozenset({
    "retake_view", "retake_existing_view", "retake_target_covered", "retake_action_reason",
})


def capture_retake_failure(rule, *, region_code, subregion, required_view,
                           action_code, scope, photo_id, missing_targets, validation_rule=None):
    """Only fixed enum codes and input-mapped labels survive a retake failure."""
    collection = _ACTIVE.get()
    if collection is None or collection.detail is not None:
        return
    from . import jawline_region, inner_c_region, skin_texture_region
    from .vision_contract import Feature, RetakeRequirement, View
    expanded = collection.schema_version in {jawline_region.SCHEMA_VERSION, *inner_c_region.FRONT_TARGETS_BY_VERSION}
    regions = _diagnostic_subregions(collection, include_jawline=True)
    target = inner_c_region.SINGLE_TARGETS.get(region_code) if type(region_code) is str else None
    features = (target.feature,) if target is not None else ("texture",) if region_code == skin_texture_region.REGION else get_args(Feature)
    if not (type(rule) is str and rule in _RETAKE_VALIDATION_RULES | {"backend_retake_plan"}
            and (validation_rule is None or expanded and rule == "backend_retake_plan"
                 and type(validation_rule) is str and validation_rule in _RETAKE_VALIDATION_RULES)
            and type(region_code) is str and region_code in regions
            and (subregion is None or type(subregion) is str and subregion in regions[region_code])
            and (required_view is None or type(required_view) is str and required_view in get_args(View))
            and type(action_code) is str and action_code in get_args(RetakeRequirement.model_fields["action_code"].annotation)
            and type(scope) is str and scope in {"region", "photo"}
            and type(missing_targets) is tuple and len(missing_targets) <= 9
            and all(type(pair) is tuple and len(pair) == 2
                and type(pair[0]) is str and pair[0] in regions[region_code]
                and type(pair[1]) is str and pair[1] in features for pair in missing_targets)):
        return
    label = (("P01", "P02", "P03")[collection.photo_ids.index(photo_id)]
        if scope == "photo" and type(photo_id) is str and photo_id in collection.photo_ids else None)
    if expanded and rule in _RETAKE_VALIDATION_RULES:
        validation_rule = rule
    fields = (region_code, subregion, required_view, action_code, scope, label, missing_targets)
    detail = (ExpandedRetakeDiagnostic(*fields, validation_rule=validation_rule) if expanded
              else RetakeDiagnostic(*fields))
    collection.detail = CandidateDiagnostic("graph_rule", rule, retake_context=detail)


def capture_permitted_view_failure(*, photo_index, region_code, subregion, feature,
                                   observed_view, allowed_views):
    """Keep canonical enum codes only; photo labels come from backend input order."""
    collection = _ACTIVE.get()
    if collection is None or collection.detail is not None:
        return
    # Runtime import avoids the contract's existing diagnostic-import cycle.
    from . import inner_c_region, skin_texture_region
    from .vision_contract import Feature, View
    regions = _diagnostic_subregions(collection)
    target = inner_c_region.SINGLE_TARGETS.get(region_code) if type(region_code) is str else None
    features = (target.feature,) if target is not None else ("texture",) if region_code == skin_texture_region.REGION else get_args(Feature)
    views = get_args(View)
    if not (type(photo_index) is int and 0 <= photo_index < 3
            and type(region_code) is str and region_code in regions
            and type(subregion) is str and subregion in regions[region_code]
            and type(feature) is str and feature in features
            and type(observed_view) is str and observed_view in views
            and type(allowed_views) is tuple and len(allowed_views) <= len(views)
            and all(type(v) is str and v in views for v in allowed_views)):
        return
    detail = PermittedViewDiagnostic(("P01", "P02", "P03")[photo_index], region_code,
        subregion, feature, observed_view, allowed_views)
    collection.detail = CandidateDiagnostic("graph_rule", "permitted_view", detail)


EVIDENCE_SUPPORT_REASONS = {
    "technical_rejected": "照片未通过本地技术质量检查",
    "single_face_required": "模型未确认照片中有一张可评估的脸",
    "orientation_conflict": "方向状态存在冲突",
    "view_conflict": "用户声明视角与模型观察视角冲突",
    "region_not_visible": "逐图检查未将部位标记为可见",
    "subregion_not_visible": "逐图检查未将该子区域标记为可见",
    "feature_not_supported": "逐图检查未声明支持该观察属性",
}


def capture_evidence_support_failure(*, photo_index, region_code, subregion, feature, reason):
    collection = _ACTIVE.get()
    if collection is None or collection.detail is not None:
        return
    from . import inner_c_region, skin_texture_region
    from .vision_contract import Feature, VISION_CONTRACTS

    contract = VISION_CONTRACTS.get(collection.schema_version)
    if contract is None:
        return
    regions = contract.subregions
    target = inner_c_region.SINGLE_TARGETS.get(region_code) if type(region_code) is str else None
    features = (target.feature,) if target is not None else ("texture",) if region_code == skin_texture_region.REGION else get_args(Feature)
    if not (type(photo_index) is int and 0 <= photo_index < len(collection.photo_ids)
            and photo_index < 3 and type(region_code) is str and region_code in regions
            and type(subregion) is str and subregion in regions[region_code]
            and type(feature) is str and feature in features
            and type(reason) is str and reason in EVIDENCE_SUPPORT_REASONS):
        return
    context = EvidenceSupportDiagnostic(("P01", "P02", "P03")[photo_index], region_code,
                                        subregion, feature, reason)
    collection.detail = CandidateDiagnostic("graph_rule", "evidence_support", support_context=context)


def capture_region_evidence_failure(*, region_code, summary_photo_ids,
                                    observation_photo_ids, unknown_photo_count=0):
    """Only backend-mapped labels and a bounded count survive a set mismatch."""
    collection = _ACTIVE.get()
    if collection is None or collection.detail is not None:
        return
    regions = _diagnostic_subregions(collection)
    labels = ("P01", "P02", "P03")
    if not (type(region_code) is str and region_code in regions
            and type(unknown_photo_count) is int and 0 <= unknown_photo_count <= 24 * 3
            and all(type(ids) is tuple and len(ids) <= 3
                and all(type(pid) is str and pid in labels for pid in ids)
                and len(ids) == len(set(ids)) for ids in (summary_photo_ids, observation_photo_ids))):
        return
    summary = tuple(pid for pid in labels if pid in summary_photo_ids)
    observed = tuple(pid for pid in labels if pid in observation_photo_ids)
    detail = RegionEvidenceDiagnostic(region_code, summary, observed,
        tuple(pid for pid in observed if pid not in summary),
        tuple(pid for pid in summary if pid not in observed), unknown_photo_count)
    collection.detail = CandidateDiagnostic("graph_rule", "region_evidence", evidence_context=detail)


COVERAGE_REASONS = {
    "no_evidence": "未引用证据照片",
    "required_view": "缺少允许视角的可用照片",
    "target_support": "缺少目标子区或属性支持",
    "confirmed_orientation": "缺少已确认的正面方向",
    "front_view": "缺少可用正面图",
    "front_subregions": "正面图未覆盖全部必需子区",
    "profile_view": "缺少可用侧面图",
    "same_profile": "没有一张侧面图支持全部目标",
}


def capture_coverage_failure(*, region_code, photo_indices, reason, subregion, feature):
    from .vision_contract import VISION_CONTRACTS

    collection = _ACTIVE.get()
    if collection is None or collection.detail is not None:
        return
    contract = VISION_CONTRACTS.get(collection.schema_version)
    labels = ("P01", "P02", "P03")
    if not (contract is not None and type(region_code) is str and region_code in contract.subregions
            and type(reason) is str and reason in COVERAGE_REASONS
            and type(photo_indices) is tuple and len(photo_indices) <= len(labels)
            and all(type(i) is int and 0 <= i < len(labels) for i in photo_indices)):
        return
    if (subregion is not None or feature is not None) and not (
            type(subregion) is str and subregion in contract.subregions[region_code]
            and type(feature) is str and feature in {"contour", "transition", "asymmetry", "relative_projection", "crease", "shadow"}):
        return
    context = CoverageDiagnostic(region_code, tuple(labels[i] for i in sorted(set(photo_indices))),
                                 reason, subregion, feature)
    collection.detail = CandidateDiagnostic("graph_rule", "complete_coverage", coverage_context=context)


def capture_validation_error(model, error, data=None):
    """Inspect validation metadata before StrictModel redacts it; retain only whitelisted fields.

    Locations are model names and at most one canonical model field. No generated
    dict keys, list indices, values, error messages or arbitrary class names escape.
    """
    collection = _ACTIVE.get()
    if collection is None:
        return
    if collection.detail is not None:
        if collection.region_check_pending and model.__name__ in _CANDIDATE_PHOTO_MODELS:
            try:
                _bind_region_check_context(collection, error, data)
            except Exception:
                pass  # Diagnostics must never replace the redacted canonical rejection.
        return
    detail = CandidateDiagnostic("contract_invalid", None)
    try:
        if model.__name__ in _MODELS:
            location = model.__name__
            observation_limit = None
            if collection.duplicate:
                category = "collection_constraint"
            else:
                first = error.errors(include_input=False, include_context=True,
                                     include_url=False)[0]
                category = _CATEGORIES.get(first["type"], "contract_invalid")
                loc = first["loc"]
                if (category != "extra_field" and loc and type(loc[0]) is str
                        and loc[0] in model.model_fields):
                    location += "." + loc[0]
                if ((collection.schema_version, model.__name__) in {
                            ("meijian.vision.v18", "PericommissuralFullnessPairedCandidate"),
                            ("meijian.vision.v19", "CheekHollowPairedCandidate"),
                            ("meijian.vision.v20", "MalarCreasePairedCandidate"),
                            ("meijian.vision.v21", "MalarProfilePairedCandidate"),
                            ("meijian.vision.v22", "ForeheadProfilePairedCandidate"),
                            ("meijian.vision.v23", "BrowRidgePairedCandidate"),
                            ("meijian.vision.v24", "MandibularAnglePairedCandidate"),
                            ("meijian.vision.v25", "PreauricularTransitionPairedCandidate"),
                            ("meijian.vision.v26", "TempleContourPairedCandidate"),
                            ("meijian.vision.v27", "SkinTexturePairedCandidate"),
                            ("meijian.vision.v28", "InnerCPairedCandidate"),
                        }
                        and loc == ("observations",) and first["type"] == "too_long"):
                    context = first.get("ctx", {})
                    actual, maximum = context.get("actual_length"), context.get("max_length")
                    if type(actual) is int and type(maximum) is int and actual > maximum > 0:
                        observation_limit = ObservationLimitDiagnostic(actual, maximum)
            detail = CandidateDiagnostic(category, location, observation_limit=observation_limit)
    except Exception:
        # Diagnostic extraction cannot replace the canonical redacted rejection.
        pass
    collection.detail = detail
