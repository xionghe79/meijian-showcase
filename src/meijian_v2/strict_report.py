"""Deterministic Chinese projection. No IO, model prose or new visual claims."""

from . import brow_region, brow_tail_region, eye_shape_regions, forehead_region, glabella_region, jawline_region, lateral_canthus_region, mentolabial_region, mouth_corner_region, marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region, perioral_lines_region, midface_regions, tear_trough_region, oral_regions, under_eye_region, upper_lid_region
from .oral_regions import ORAL_REGIONS
from .vision_contract import VISION_CONTRACTS
from .vision_validation import check, validate_response

REGIONS = {"B04": "鼻基底", "B07": "鼻根/鼻梁/鼻背", "B08": "鼻头鼻翼（含鼻小柱）", "C08": "下巴/颏部"}
SUBREGIONS = {"alar_base": "鼻翼根部", "nasolabial_junction": "鼻与上唇连接处",
    "nasal_root": "鼻根", "nasal_bridge": "鼻梁", "nasal_dorsum": "鼻背",
    "nasal_tip": "鼻尖", "nasal_ala": "鼻翼", "columella": "鼻小柱", "chin": "下巴/颏部"}
ORAL_REGION_LABELS = REGIONS | {region: label for region, (label, _) in ORAL_REGIONS.items()}
SUBREGIONS.update({sub: label for _, entries in ORAL_REGIONS.values() for sub, label, _ in entries})
SUBREGIONS.update({sub: label for sub, (label, _, _) in jawline_region.TARGETS.items()})
SUBREGIONS.update({target.subregion: target.subregion_label for target in midface_regions.TARGETS.values()})
JAWLINE_REGION_LABELS = ORAL_REGION_LABELS | {jawline_region.REGION: jawline_region.TITLE}
MIDFACE_REGION_LABELS = JAWLINE_REGION_LABELS | {region: target.region_label for region, target in midface_regions.TARGETS.items()}
UPPER_LID_REGION_LABELS = MIDFACE_REGION_LABELS | {upper_lid_region.REGION: upper_lid_region.TARGET.region_label}
BROW_REGION_LABELS = UPPER_LID_REGION_LABELS | {brow_region.REGION: brow_region.TARGET.region_label}
FOREHEAD_REGION_LABELS = BROW_REGION_LABELS | {forehead_region.REGION: forehead_region.TARGET.region_label}
REGION_LABELS = FOREHEAD_REGION_LABELS | {glabella_region.REGION: glabella_region.TARGET.region_label}
LATERAL_CANTHUS_REGION_LABELS = REGION_LABELS | {
    lateral_canthus_region.REGION: lateral_canthus_region.TARGET.region_label,
}
UNDER_EYE_REGION_LABELS = LATERAL_CANTHUS_REGION_LABELS | {
    under_eye_region.REGION: under_eye_region.TARGET.region_label,
}
BROW_TAIL_REGION_LABELS = UNDER_EYE_REGION_LABELS | {
    brow_tail_region.REGION: brow_tail_region.TARGET.region_label,
}
EYE_SHAPE_REGION_LABELS = BROW_TAIL_REGION_LABELS | {
    region: target.region_label for region, target in eye_shape_regions.TARGETS.items()
}
TEAR_TROUGH_REGION_LABELS = EYE_SHAPE_REGION_LABELS | {
    tear_trough_region.REGION: tear_trough_region.TARGET.region_label,
}
SUBREGIONS[upper_lid_region.TARGET.subregion] = upper_lid_region.TARGET.subregion_label
SUBREGIONS[brow_region.TARGET.subregion] = brow_region.TARGET.subregion_label
SUBREGIONS[forehead_region.TARGET.subregion] = forehead_region.TARGET.subregion_label
SUBREGIONS[glabella_region.TARGET.subregion] = glabella_region.TARGET.subregion_label
SUBREGIONS[lateral_canthus_region.TARGET.subregion] = lateral_canthus_region.TARGET.subregion_label
SUBREGIONS[under_eye_region.TARGET.subregion] = under_eye_region.TARGET.subregion_label
SUBREGIONS[brow_tail_region.TARGET.subregion] = brow_tail_region.TARGET.subregion_label
SUBREGIONS.update({target.subregion: target.subregion_label for target in eye_shape_regions.TARGETS.values()})
SUBREGIONS[tear_trough_region.TARGET.subregion] = tear_trough_region.TARGET.subregion_label
MENTOLABIAL_REGION_LABELS = TEAR_TROUGH_REGION_LABELS | {
    mentolabial_region.REGION: mentolabial_region.TARGET.region_label,
}
SUBREGIONS[mentolabial_region.TARGET.subregion] = mentolabial_region.TARGET.subregion_label
MOUTH_CORNER_REGION_LABELS = MENTOLABIAL_REGION_LABELS | {
    mouth_corner_region.REGION: mouth_corner_region.TARGET.region_label,
}
SUBREGIONS[mouth_corner_region.TARGET.subregion] = mouth_corner_region.TARGET.subregion_label
PERIORAL_LINES_REGION_LABELS = MOUTH_CORNER_REGION_LABELS | {
    perioral_lines_region.REGION: perioral_lines_region.TARGET.region_label,
}
SUBREGIONS[perioral_lines_region.TARGET.subregion] = perioral_lines_region.TARGET.subregion_label
MARIONETTE_LINES_REGION_LABELS = PERIORAL_LINES_REGION_LABELS | {
    marionette_lines_region.REGION: marionette_lines_region.TARGET.region_label,
}
SUBREGIONS[marionette_lines_region.TARGET.subregion] = marionette_lines_region.TARGET.subregion_label
PERICOMMISSURAL_FULLNESS_REGION_LABELS = MARIONETTE_LINES_REGION_LABELS | {
    pericommissural_fullness_region.REGION: pericommissural_fullness_region.TARGET.region_label,
}
SUBREGIONS[pericommissural_fullness_region.TARGET.subregion] = pericommissural_fullness_region.TARGET.subregion_label
CHEEK_HOLLOW_REGION_LABELS = PERICOMMISSURAL_FULLNESS_REGION_LABELS | {
    cheek_hollow_region.REGION: cheek_hollow_region.TARGET.region_label,
}
SUBREGIONS[cheek_hollow_region.TARGET.subregion] = cheek_hollow_region.TARGET.subregion_label
MALAR_CREASE_REGION_LABELS = CHEEK_HOLLOW_REGION_LABELS | {
    malar_crease_region.REGION: malar_crease_region.TARGET.region_label,
}
SUBREGIONS[malar_crease_region.TARGET.subregion] = malar_crease_region.TARGET.subregion_label
MALAR_PROFILE_REGION_LABELS = MALAR_CREASE_REGION_LABELS | {
    malar_profile_region.REGION: malar_profile_region.TARGET.region_label,
}
SUBREGIONS[malar_profile_region.TARGET.subregion] = malar_profile_region.TARGET.subregion_label
FOREHEAD_PROFILE_REGION_LABELS = MALAR_PROFILE_REGION_LABELS | {
    forehead_profile_region.REGION: forehead_profile_region.TARGET.region_label,
}
SUBREGIONS[forehead_profile_region.TARGET.subregion] = forehead_profile_region.TARGET.subregion_label
BROW_RIDGE_REGION_LABELS = FOREHEAD_PROFILE_REGION_LABELS | {
    brow_ridge_region.REGION: brow_ridge_region.TARGET.region_label,
}
SUBREGIONS[brow_ridge_region.TARGET.subregion] = brow_ridge_region.TARGET.subregion_label
MANDIBULAR_ANGLE_REGION_LABELS = BROW_RIDGE_REGION_LABELS | {
    mandibular_angle_region.REGION: mandibular_angle_region.TARGET.region_label,
}
SUBREGIONS[mandibular_angle_region.TARGET.subregion] = mandibular_angle_region.TARGET.subregion_label
PREAURICULAR_TRANSITION_REGION_LABELS = MANDIBULAR_ANGLE_REGION_LABELS | {
    preauricular_transition_region.REGION: preauricular_transition_region.TARGET.region_label,
}
SUBREGIONS[preauricular_transition_region.TARGET.subregion] = preauricular_transition_region.TARGET.subregion_label
TEMPLE_CONTOUR_REGION_LABELS = PREAURICULAR_TRANSITION_REGION_LABELS | {
    temple_contour_region.REGION: temple_contour_region.TARGET.region_label,
}
SUBREGIONS[temple_contour_region.TARGET.subregion] = temple_contour_region.TARGET.subregion_label
SKIN_TEXTURE_REGION_LABELS = TEMPLE_CONTOUR_REGION_LABELS | {skin_texture_region.REGION: skin_texture_region.TITLE}
SUBREGIONS.update(skin_texture_region.SUBREGIONS)
INNER_C_REGION_LABELS = SKIN_TEXTURE_REGION_LABELS | {inner_c_region.REGION: inner_c_region.TARGET.region_label}
SUBREGIONS[inner_c_region.TARGET.subregion] = inner_c_region.TARGET.subregion_label
LABELS_BY_VERSION = {
    'meijian.vision.v1': REGIONS,
    oral_regions.SCHEMA_VERSION: ORAL_REGION_LABELS,
    jawline_region.SCHEMA_VERSION: JAWLINE_REGION_LABELS,
    midface_regions.SCHEMA_VERSION: MIDFACE_REGION_LABELS,
    upper_lid_region.SCHEMA_VERSION: UPPER_LID_REGION_LABELS,
    brow_region.SCHEMA_VERSION: BROW_REGION_LABELS,
    forehead_region.SCHEMA_VERSION: FOREHEAD_REGION_LABELS,
    glabella_region.SCHEMA_VERSION: REGION_LABELS,
    lateral_canthus_region.SCHEMA_VERSION: LATERAL_CANTHUS_REGION_LABELS,
    under_eye_region.SCHEMA_VERSION: UNDER_EYE_REGION_LABELS,
    brow_tail_region.SCHEMA_VERSION: BROW_TAIL_REGION_LABELS,
    eye_shape_regions.SCHEMA_VERSION: EYE_SHAPE_REGION_LABELS,
    tear_trough_region.SCHEMA_VERSION: TEAR_TROUGH_REGION_LABELS,
    mentolabial_region.SCHEMA_VERSION: MENTOLABIAL_REGION_LABELS,
    mouth_corner_region.SCHEMA_VERSION: MOUTH_CORNER_REGION_LABELS,
    perioral_lines_region.SCHEMA_VERSION: PERIORAL_LINES_REGION_LABELS,
    marionette_lines_region.SCHEMA_VERSION: MARIONETTE_LINES_REGION_LABELS,
    pericommissural_fullness_region.SCHEMA_VERSION: PERICOMMISSURAL_FULLNESS_REGION_LABELS,
    cheek_hollow_region.SCHEMA_VERSION: CHEEK_HOLLOW_REGION_LABELS,
    malar_crease_region.SCHEMA_VERSION: MALAR_CREASE_REGION_LABELS,
    malar_profile_region.SCHEMA_VERSION: MALAR_PROFILE_REGION_LABELS,
    forehead_profile_region.SCHEMA_VERSION: FOREHEAD_PROFILE_REGION_LABELS,
    brow_ridge_region.SCHEMA_VERSION: BROW_RIDGE_REGION_LABELS,
    mandibular_angle_region.SCHEMA_VERSION: MANDIBULAR_ANGLE_REGION_LABELS,
    preauricular_transition_region.SCHEMA_VERSION: PREAURICULAR_TRANSITION_REGION_LABELS,
    temple_contour_region.SCHEMA_VERSION: TEMPLE_CONTOUR_REGION_LABELS,
    skin_texture_region.SCHEMA_VERSION: SKIN_TEXTURE_REGION_LABELS,
    inner_c_region.SCHEMA_VERSION: INNER_C_REGION_LABELS,
}
VIEWS = {"front": "正面", "left_oblique": "左斜侧面", "right_oblique": "右斜侧面",
    "left_profile": "左侧面", "right_profile": "右侧面", "unknown": "未知"}
SIDES = {"left": "被拍者左侧", "right": "被拍者右侧", "bilateral": "被拍者双侧",
    "midline": "中线", "unknown": "左右未知"}
REASONS = {"missing_view": "缺少所需视角", "occluded": "局部受到遮挡", "low_detail": "局部细节不足",
    "quality_limited": "照片技术质量受限", "orientation_unknown": "方向尚未确认",
    "view_conflict": "声明视角与观察视角冲突", "conflicting_views": "不同照片的观察存在冲突",
    "face_unknown": "无法确定人脸情况", "no_face": "未检测到人脸（模型候选）",
    "multiple_faces": "存在多个人脸（模型候选）", "provider_failure": "模型服务或处理失败",
    "assessment_incomplete": "本次候选评估未完成，未据此要求补拍（不代表正常）"}
QUALITY_REASONS = {"low_resolution": "分辨率偏低", "blur": "照片模糊", "exposure": "曝光受限",
    "decode_failed": "图片解码失败", "oversize": "图片字节数超限", "pixel_limit": "图片像素数超限"}
UNCERTAINTY = {"light_sensitive": "观察受光线影响", "perspective_sensitive": "观察受视角影响",
    "occluded": "局部受到遮挡", "low_detail": "局部细节不足", "mirror_unknown": "是否镜像尚不明确",
    "candidate_only": "仅为候选观察", "conflicting_views": "不同照片的观察存在冲突"}
ACTIONS = {"even_lighting": "使用均匀光线", "remove_occlusion": "移除遮挡",
    "increase_detail": "提高照片细节清晰度", "add_view": "补充拍摄",
    "confirm_orientation": "确认拍摄方向及是否镜像", "single_person": "拍摄时仅一人入镜"}
APPEARANCES = {
    "contour": {"concave": "轮廓呈凹形", "convex": "轮廓呈凸形", "flat": "轮廓较平",
        "rounded": "轮廓较圆润", "angular": "轮廓有棱角", "irregular": "轮廓不规则"},
    "shadow": {"darker": "可见较暗光影（不用于推断内部状态）"},
    "asymmetry": {"different": "两侧可见外观存在差异"},
    "transition": {"continuous": "可见衔接连续", "interrupted": "可见衔接不连续"},
    "relative_projection": {"anterior": "相对下唇的可见位置偏前", "posterior": "相对下唇的可见位置偏后"},
}
STATUS = {"completed": "本次观察流程完整（不表示正常或视觉准确性已验证）",
    "partial": "本次仅获得部分结果", "needs_input": "当前信息不足，无法形成可报告结论",
    "failed": "执行失败，未生成分析结果", "out_of_scope": "当前照片不符合本次单人面部分析范围"}
ASSESSMENT = {"assessable": "可评估", "partial": "仅部分可评估", "unassessable": "无法评估",
    "not_requested": "未请求"}
CONCLUSION = {"candidate_observed": "有候选观察", "no_candidate_returned": "本次未返回候选观察",
    "undetermined": "无法确定结论", "not_requested": "未请求"}
DISCLAIMER = "无观察不等于正常；无法评估不等于未见问题。仅描述可见候选，不作医学诊断或治疗建议。"


def appearance_text(observation):
    if observation.region_code == skin_texture_region.REGION:
        return "可辨认局部点状表面纹理"
    if observation.region_code in inner_c_region.SINGLE_TARGETS:
        return inner_c_region.SINGLE_TARGETS[observation.region_code].display_text
    if observation.region_code == jawline_region.REGION:
        return jawline_region.TARGETS[observation.subregion][2][observation.appearance]
    return APPEARANCES[observation.feature][observation.appearance]


def region_reason_labels(region, schema_version=None):
    if schema_version in {tear_trough_region.SCHEMA_VERSION, mentolabial_region.SCHEMA_VERSION, mouth_corner_region.SCHEMA_VERSION, perioral_lines_region.SCHEMA_VERSION, marionette_lines_region.SCHEMA_VERSION, pericommissural_fullness_region.SCHEMA_VERSION, cheek_hollow_region.SCHEMA_VERSION, malar_crease_region.SCHEMA_VERSION, malar_profile_region.SCHEMA_VERSION, forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
        if region in {"B04", "B08"}:
            return REASONS | {"missing_view": "缺少目标部位或属性的可用支持记录"}
        if region in {"B07", "C08"}:
            return REASONS | {"assessment_incomplete":
                              "照片能力记录已覆盖要求，但本次候选评估未完成，未据此要求补拍"}
    if region == jawline_region.REGION:
        return REASONS | {"missing_view": "缺少可用的同一张侧面照片支持记录"}
    if region == lateral_canthus_region.REGION:
        return REASONS | {"missing_view": "缺少可用的正面外眼角细线支持记录"}
    if region == under_eye_region.REGION:
        return REASONS | {"missing_view": "缺少可用的正面眼下明暗支持记录"}
    if region == brow_tail_region.REGION:
        return REASONS | {"missing_view": "缺少可用的正面眉尾支持记录"}
    if region in eye_shape_regions.TARGETS:
        return REASONS | {"missing_view": "缺少该部位可用的正面轮廓支持记录"}
    if region == tear_trough_region.REGION:
        return REASONS | {"missing_view": "缺少可用的正面眼下内侧折线支持记录"}
    if region == mentolabial_region.REGION:
        return REASONS | {"missing_view": "缺少可用的近90°侧面唇下折线支持记录"}
    return REASONS


MISSING_REGION_REASON_TEXT = "模型未提供受限原因"


def _labels(values, labels):
    return "、".join(f"{labels[value]}（{value}）" for value in values) or "未记录（不代表不存在限制）"


def region_direction_note(code, assessment, photos, schema_version):
    if (schema_version in {tear_trough_region.SCHEMA_VERSION, mentolabial_region.SCHEMA_VERSION, mouth_corner_region.SCHEMA_VERSION, perioral_lines_region.SCHEMA_VERSION, marionette_lines_region.SCHEMA_VERSION, pericommissural_fullness_region.SCHEMA_VERSION, cheek_hollow_region.SCHEMA_VERSION, malar_crease_region.SCHEMA_VERSION, malar_profile_region.SCHEMA_VERSION, forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}
            and code in {"B04", "B08"}
            and assessment == "partial" and all(p.orientation_status == "unknown" for p in photos)):
        return "本次方向尚未确认，完整评估所需的双侧比较未开放。"
    return ""


def _retake(item, schema_version=None):
    target = INNER_C_REGION_LABELS[item["region_code"]]
    if item["subregion"] is not None:
        target += " / " + SUBREGIONS[item["subregion"]]
    view = item["required_view"]
    if (schema_version in {tear_trough_region.SCHEMA_VERSION, mentolabial_region.SCHEMA_VERSION, mouth_corner_region.SCHEMA_VERSION, perioral_lines_region.SCHEMA_VERSION, marionette_lines_region.SCHEMA_VERSION, pericommissural_fullness_region.SCHEMA_VERSION, cheek_hollow_region.SCHEMA_VERSION, malar_crease_region.SCHEMA_VERSION, malar_profile_region.SCHEMA_VERSION, forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}
            and item["region_code"] in {"B04", "B08"}
            and item["action_code"] == "add_view" and view in {None, "unknown"}):
        return f"照片核对：{target}；请先核对现有照片能否支持目标部位和属性。"
    if item["region_code"] == lateral_canthus_region.REGION and item["action_code"] == "add_view" and view == "unknown":
        return f"照片核对：{target}；请核对现有正面照片能否清楚辨认目标局部。"
    if item["region_code"] == under_eye_region.REGION and item["action_code"] == "add_view" and view == "unknown":
        return f"照片核对：{target}；请核对现有正面照片中眼下和邻近皮肤是否清楚可比较。"
    if item["region_code"] == brow_tail_region.REGION and item["action_code"] == "add_view" and view == "unknown":
        return f"照片核对：{target}；请核对现有正面照片能否辨认相邻眉身和眉尾末端。"
    if item["region_code"] in eye_shape_regions.TARGETS and item["action_code"] == "add_view" and view == "unknown":
        return f"照片核对：{target}；请核对现有正面照片能否辨认目标边界。"
    if item["region_code"] == tear_trough_region.REGION and item["action_code"] == "add_view" and view == "unknown":
        return f"照片核对：{target}；请核对现有正面照片中内眼角和下睑至上颊的边界。"
    if item["region_code"] == mentolabial_region.REGION and item["action_code"] == "add_view" and view == "unknown":
        return f"照片核对：{target}；请核对近90°侧面能否清楚辨认下唇红缘、唇下皮肤和颏部起始轮廓。"
    view_text = VIEWS[view] + f"（{view}）" if view not in {None, "unknown"} else "无法确定，需进一步确认"
    return f"补拍：{target}；{ACTIONS[item['action_code']]}；所需视角：{view_text}；动作码：{item['action_code']}"


def format_photos(photos, schema_version=None):
    """Internal: dictionaries from a revalidated response or checked local failure."""
    quality = {"accepted": "通过已实现的技术检查", "limited": "技术质量受限", "rejected": "技术检查未通过"}
    face = {"single_face": "单人脸", "no_face": "无人脸", "multiple_faces": "多人脸", "unknown": "未知"}
    mirror = {"mirrored": "已镜像", "not_mirrored": "未镜像", "unknown": "未知"}
    orientation = {"confirmed": "按声明确认（非独立核验）", "unknown": "未知", "conflict": "方向冲突"}
    visibility = {"complete": "全部目标亚单位可见", "partial": "部分可见", "none": "不可见", "unknown": "未知"}
    lines = []
    for photo in photos:
        count = str(photo["face_count"]) if photo["face_count"] is not None else "未知（unknown）"
        lines.append(f"匿名照片：{photo['photo_id']}；声明视角：{VIEWS[photo['declared_view']]}（{photo['declared_view']}）；"
            f"观察视角：{VIEWS[photo['observed_view']]}（{photo['observed_view']}）；"
            f"技术质量：{quality[photo['technical_quality']]}（{photo['technical_quality']}）；"
            "质量限制：" + _labels(photo["quality_reasons"], QUALITY_REASONS) +
            f"；人脸数：{count}；人脸可评估状态：{face[photo['face_assessability']]}（{photo['face_assessability']}，模型候选）；"
            f"声明镜像：{mirror[photo['declared_mirror']]}（{photo['declared_mirror']}）；"
            f"方向状态：{orientation[photo['orientation_status']]}（{photo['orientation_status']}）；"
            "逐图限制：" + _labels(photo["reason_codes"], REASONS))
        for code in INNER_C_REGION_LABELS:
            if code not in photo["region_checks"]:
                continue
            part = photo["region_checks"][code]
            reason = (MISSING_REGION_REASON_TEXT if part["visibility"] != "complete" and not part["reason_codes"]
                      else _labels(part["reason_codes"], region_reason_labels(code, schema_version)))
            lines.append(f"  逐图部位 {code}：{visibility[part['visibility']]}；无法判断原因：{reason}")
        lines.extend("  逐图" + _retake(item, schema_version) for item in photo["retake_requirements"])
    lines.append("技术质量不等于人脸或部位可评估性；人脸情况与观察视角来自模型候选，不是独立核验。")
    return lines


def format_response(response, request):
    """Accept only strict backend artifacts; recheck the graph, never upgrade a draft."""
    check(any(type(response) is contract.response for contract in VISION_CONTRACTS.values()))
    response = validate_response(response, request)
    failed = response.status == "failed"
    photos = [p.model_dump() for p in response.photos]
    if failed:
        for photo in photos:
            photo["retake_requirements"] = []
    lines = ["状态：" + STATUS[response.status] + f"（{response.status}）", DISCLAIMER,
             *format_photos(photos, response.schema_version)]
    if failed:
        lines.append("稳定错误码：" + response.error.code + "；请先处理错误，重新执行须另行确认；不自动重试。")
    observations = {o.observation_id: o for o in response.observations}
    for code, name in LABELS_BY_VERSION[response.schema_version].items():
        if code not in response.regions:
            continue
        region = response.regions[code]
        if region.assessment == "not_requested":
            lines.append(f"{code} {name}：未请求。")
            continue
        if failed:
            lines.append(f"{code} {name}：执行失败，未生成分析结果。")
            continue
        lines.append(f"{code} {name}：{ASSESSMENT[region.assessment]}；{CONCLUSION[region.conclusion]}。")
        lines.append("  证据：" + ("、".join(region.evidence_photo_ids) or "无可用结论证据"))
        for identifier in region.observation_ids:
            obs = observations[identifier]
            evidence = "、".join(f"{e.photo_id}（{VIEWS[e.view]} / {SUBREGIONS[e.subregion]}）" for e in obs.evidence)
            lines.append(f"  候选观察：{SUBREGIONS[obs.subregion]}，{appearance_text(obs)}；"
                f"方向：{SIDES[obs.side]}；参照：{'下唇' if obs.reference == 'lower_lip' else '未使用参照'}；证据：{evidence}；"
                "不确定因素：" + _labels(obs.uncertainty_codes, UNCERTAINTY))
        lines.append("  无法判断原因：" + _labels(region.limitations, region_reason_labels(code, response.schema_version)))
        direction_note = region_direction_note(code, region.assessment, response.photos, response.schema_version)
        if direction_note:
            lines.append("  " + direction_note)
        lines.extend("  " + _retake(item.model_dump(), response.schema_version) for item in region.retake_requirements)
        if not region.retake_requirements and 'assessment_incomplete' not in region.limitations:
            lines.append("  本次契约未提供补拍要求，不代表无需补拍。")
    p = response.provenance
    lines.extend([f"请求编号：{response.request_id}；契约版本：{response.schema_version}",
        f"模型请求标识：{p.requested_model}；实际模型版本：{p.resolved_model_revision or '未知'}；"
        f"提示词版本：{p.prompt_version}；预处理版本：{p.preprocess_version}；校验器版本：{p.validator_version}"])
    if response.schema_version != 'meijian.vision.v1':
        lines.append(f"字典版本：{response.dictionary_version}")
    return "\n".join(lines)
