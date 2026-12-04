"""Immutable, deterministic report views. Rule checks do not verify image truth."""

from dataclasses import dataclass

from . import preauricular_transition_region, strict_report as labels, temple_contour_region, skin_texture_region, inner_c_region
from .vision_contract import VISION_CONTRACTS
from .vision_validation import validate_response
from .jawline_region import VIEWS as PROFILE_VIEWS

NOTICE = ("结构与证据规则校验通过仅说明数据符合契约；照片事实与视觉准确性未独立验证。"
          "观察仍为模型候选；无候选不等于正常，无法评估不等于未见问题；不作医学诊断或治疗建议。")
_FULLNESS_SOURCES = (
    ("CHEEK", "upper_cheek", "contour", "rounded", "上颊", "上颊局部轮廓较圆缓。圆缓本身不支持饱满程度判断。"),
    ("CHEEK_HOLLOW", "cheek_hollow_area", "contour", "inward", "颊凹", "一处颊部可见局部内收轮廓。"),
    ("PERICOMMISSURAL_FULLNESS", "lower_outer_mouth_corner", "contour", "visible", "口角外下方",
     "一处口角外下方可见局部凸起轮廓。"),
)
_CONTOUR_SOURCES = (
    ("FOREHEAD_PROFILE", "forehead_profile_segment", "contour", "rounded", "额部", "额部可见段轮廓较圆缓。"),
    ("MALAR_PROFILE", "lateral_malar_contour", "contour", "visible", "面中", "颧颊外侧上段有可辨轮廓。"),
    ("JAWLINE", "jawline_chin_transition", "transition", "continuous", "下脸", "可见下颌缘与下巴外缘衔接连续。"),
)


class StructuredReportError(ValueError):
    def __init__(self):
        super().__init__("STRUCTURED_REPORT_INVALID")


@dataclass(frozen=True, slots=True)
class ReportEvidence:
    photo_id: str
    view: str
    subregion: str


@dataclass(frozen=True, slots=True)
class ReportObservation:
    observation_id: str
    region_code: str
    subregion: str
    side: str
    feature: str
    appearance: str
    reference: str | None
    evidence: tuple[ReportEvidence, ...]
    uncertainty_codes: tuple[str, ...]
    text: str


@dataclass(frozen=True, slots=True)
class ReportRetake:
    region_code: str
    subregion: str | None
    required_view: str | None
    action_code: str


@dataclass(frozen=True, slots=True)
class ReportPhotoRegion:
    code: str
    visibility: str
    visible_subregions: tuple[str, ...]
    supported_features: tuple[tuple[str, tuple[str, ...]], ...]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReportPhoto:
    photo_id: str
    technical_quality: str
    quality_reasons: tuple[str, ...]
    declared_view: str
    observed_view: str
    declared_mirror: str
    orientation_status: str
    face_count: int | None
    face_assessability: str
    reason_codes: tuple[str, ...]
    region_checks: tuple[ReportPhotoRegion, ...]
    retake_requirements: tuple[ReportRetake, ...]


@dataclass(frozen=True, slots=True)
class ReportRegion:
    code: str
    title: str
    assessment: str
    conclusion: str
    text: str
    observations: tuple[ReportObservation, ...] = ()
    evidence_photo_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    retake_requirements: tuple[ReportRetake, ...] = ()


@dataclass(frozen=True, slots=True)
class ReportSummaryItem:
    region_code: str
    observation_id: str
    photo_id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class ReportSummaryGroup:
    photo_id: str
    items: tuple[ReportSummaryItem, ...]

    @property
    def has_distribution(self) -> bool:
        return len({item.region_code for item in self.items}) >= 2


@dataclass(frozen=True, slots=True)
class StructuredReport:
    status: str
    overview: str
    regions: tuple[ReportRegion, ...]
    full_text: str
    request_id: str
    error_code: str | None
    remote_api_called: bool
    notice: str = NOTICE
    photos: tuple[ReportPhoto, ...] = ()
    display_version: str = "meijian.report.view.v1"
    fullness_summary: tuple[ReportSummaryGroup, ...] | None = None
    contour_overview: tuple[ReportSummaryGroup, ...] | None = None


def _retakes(items):
    return tuple(ReportRetake(t.region_code, t.subregion, t.required_view, t.action_code) for t in items)


def _observation(obs, photo_order):
    evidence = tuple(ReportEvidence(e.photo_id, e.view, e.subregion)
                     for pid in photo_order for e in obs.evidence if e.photo_id == pid)
    text = (f"可见候选：{labels.SUBREGIONS[obs.subregion]}，{labels.appearance_text(obs)}；"
            f"方向：{labels.SIDES[obs.side]}；参照：{'下唇' if obs.reference == 'lower_lip' else '未使用参照'}。"
            "不确定性：" + "、".join(labels.UNCERTAINTY[c] for c in obs.uncertainty_codes))
    return ReportObservation(obs.observation_id, obs.region_code, obs.subregion, obs.side, obs.feature,
        obs.appearance, obs.reference, evidence, tuple(obs.uncertainty_codes), text)


def _photo(photo, failed, region_names):
    parts = tuple(ReportPhotoRegion(code, part.visibility, tuple(part.visible_subregions),
        tuple((s.subregion, tuple(s.features)) for s in part.supported_features), tuple(part.reason_codes))
        for code in region_names if code in photo.region_checks for part in [photo.region_checks[code]])
    return ReportPhoto(photo.photo_id, photo.technical_quality, tuple(photo.quality_reasons),
        photo.declared_view, photo.observed_view, photo.declared_mirror, photo.orientation_status,
        photo.face_count, photo.face_assessability, tuple(photo.reason_codes), parts,
        () if failed else _retakes(photo.retake_requirements))


def skin_texture_status(subregions):
    present = set(subregions)
    return tuple(f"{title}：本次无法评估粗略纹理"
                 for sub, title in skin_texture_region.SUBREGIONS.items() if sub not in present)


def _region(response, code, name, photo_order):
    region = response.regions[code]
    if response.status == "failed":
        text = "执行失败，未生成分析结果；请先处理服务或协议错误，重新发送须另行确认。"
    elif region.assessment == "not_requested":
        text = "本次未请求该部位。"
    else:
        lines = [f"{labels.ASSESSMENT[region.assessment]}；{labels.CONCLUSION[region.conclusion]}。",
                 "结论引用图号：" + ("、".join(region.evidence_photo_ids) or "无可用结论证据")]
        for obs in response.observations:
            if obs.region_code != code:
                continue
            evidence = "、".join(f"{e.photo_id} / {labels.VIEWS[e.view]} / {labels.SUBREGIONS[e.subregion]}"
                                for e in obs.evidence)
            lines.extend([f"可见候选：{labels.SUBREGIONS[obs.subregion]}，{labels.appearance_text(obs)}；"
                f"方向：{labels.SIDES[obs.side]}；参照：{'下唇' if obs.reference == 'lower_lip' else '未使用参照'}。",
                "图号 / 视角 / 子部位依据：" + evidence,
                "不确定性：" + labels._labels(obs.uncertainty_codes, labels.UNCERTAINTY)])
        if code == skin_texture_region.REGION:
            lines.extend(skin_texture_status(obs.subregion for obs in response.observations if obs.region_code == code))
        lines.append("无法判断原因：" + labels._labels(region.limitations,
                                                    labels.region_reason_labels(code, response.schema_version)))
        direction_note = labels.region_direction_note(code, region.assessment, response.photos, response.schema_version)
        if direction_note:
            lines.append(direction_note)
        lines.extend(labels._retake(item.model_dump(), response.schema_version) for item in region.retake_requirements)
        if not region.retake_requirements and 'assessment_incomplete' not in region.limitations:
            lines.append("本次契约未提供补拍要求，不代表无需补拍。")
        text = "\n\n".join(lines)
    findings = {o.observation_id: o for o in response.observations}
    observations = tuple(_observation(findings[oid], photo_order) for oid in region.observation_ids)
    return ReportRegion(code, name, region.assessment, region.conclusion, text, observations,
        tuple(pid for pid in photo_order if pid in region.evidence_photo_ids), tuple(region.limitations),
        () if response.status == "failed" else _retakes(region.retake_requirements))


def _short_region(region, failed, schema_version):
    if failed:
        return f"{region.title}：执行失败，未生成观察。"
    line = f"{region.title}：{labels.ASSESSMENT[region.assessment]}；{labels.CONCLUSION[region.conclusion]}。"
    if region.observations:
        line += region.observations[0].text
        line += "依据：" + "、".join(e.photo_id for e in region.observations[0].evidence) + "。"
        if len(region.observations) > 1:
            line += f"另有{len(region.observations) - 1}条，请到部位页查看。"
    elif region.conclusion == "no_candidate_returned":
        line += "不代表正常；可查看部位评估依据。"
    if region.limitations:
        reasons = labels.region_reason_labels(region.code, schema_version)
        line += "局限：" + "、".join(reasons[c] for c in region.limitations) + "。"
    return line


def _summary_groups(regions, photo_order, sources, views):
    by_code = {region.code: region for region in regions}
    by_photo = {pid: [] for pid in photo_order}
    for code, subregion, feature, appearance, title, text in sources:
        region = by_code.get(code)
        if region is None or region.conclusion != "candidate_observed":
            continue
        description = text
        if region.assessment == "partial":
            description += "来源部位仅部分可评估。"
        if region.limitations:
            reasons = labels.region_reason_labels(code, preauricular_transition_region.SCHEMA_VERSION)
            description += "局限：" + "、".join(reasons[reason] for reason in region.limitations) + "。"
        for obs in region.observations:
            if (obs.region_code, obs.subregion, obs.feature, obs.appearance) != (code, subregion, feature, appearance):
                continue
            uncertainty = "、".join(labels.UNCERTAINTY[reason] for reason in obs.uncertainty_codes)
            observation_text = description + ("不确定性：" + uncertainty + "。" if uncertainty else "")
            for evidence in obs.evidence:
                if evidence.view in views and evidence.subregion == subregion and evidence.photo_id in by_photo:
                    by_photo[evidence.photo_id].append(
                        ReportSummaryItem(code, obs.observation_id, evidence.photo_id, title, observation_text))
    return tuple(ReportSummaryGroup(pid, tuple(items)) for pid, items in by_photo.items() if items)


def _fullness_summary(regions, photo_order):
    return _summary_groups(regions, photo_order, _FULLNESS_SOURCES, ("front",))


def _contour_overview(regions, photo_order):
    return _summary_groups(regions, photo_order, _CONTOUR_SOURCES, PROFILE_VIEWS)


def _contour_text(groups):
    lines = ["侧面轮廓概览"]
    if not groups:
        lines.append("当前缺少可引用的侧面轮廓观察。")
    for group in groups:
        present = {item.region_code for item in group.items}
        missing = [title for code, _, _, _, title, _ in _CONTOUR_SOURCES if code not in present]
        coverage = "、".join(missing) + "缺少合格观察" if missing else "同图可见三段轮廓"
        lines.append(f"{group.photo_id}（侧面） · {coverage}")
        lines.extend(f"• {item.text}" for item in group.items)
    return "\n".join(lines)


def _fullness_text(groups):
    lines = ["局部轮廓分布"]
    if not groups:
        lines.append("当前缺少支持轮廓分布的局部观察。")
    for group in groups:
        coverage = "同图可见分布" if group.has_distribution else "同图覆盖不足，仅列出局部观察"
        lines.append(f"{group.photo_id}（正面） · {coverage}")
        lines.extend(f"• {item.text}" for item in group.items)
    return "\n".join(lines)


def build_structured_report(response, request):
    """Project backend VisionResponse only; callers must retain its actual source.

    This pure validator is not an authorization or call-history authenticator.
    External/client data must not be granted provenance by invoking it.
    """
    try:
        if not any(type(response) is contract.response and type(request) is contract.request
                   for contract in VISION_CONTRACTS.values()):
            raise StructuredReportError()
        response = validate_response(response, request)
        photo_order = tuple(p.photo_id for p in request.photos)
        region_names = labels.LABELS_BY_VERSION[response.schema_version]
        regions = tuple(_region(response, code, name, photo_order)
                        for code, name in region_names.items() if code in response.regions)
        counts = {name: sum(r.conclusion == name for r in regions) for name in
                  ("candidate_observed", "no_candidate_returned", "undetermined", "not_requested")}
        overview = (labels.STATUS[response.status] + "。\n" +
            f"{counts['candidate_observed']}个部位有候选观察；"
            f"{counts['no_candidate_returned']}个部位本次未返回候选；"
            f"{counts['undetermined']}个部位无法确定；{counts['not_requested']}个部位未请求。")
        display_version = "meijian.report.view.v1"
        fullness = contour = None
        photos = {p.photo_id: p for p in response.photos}
        if response.schema_version in {preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION} and response.status in {
            "completed", "partial", "needs_input",
        }:
            fullness = _fullness_summary(regions, photo_order)
            overview += "\n\n" + _fullness_text(fullness)
            profile_ids = tuple(pid for pid in photo_order if photos[pid].observed_view in PROFILE_VIEWS
                                and photos[pid].orientation_status != "conflict")
            contour = _contour_overview(regions, profile_ids)
            overview += "\n\n" + _contour_text(contour)
            display_version = "meijian.report.view.v3"
        overview += "\n\n" + "\n\n".join(
            _short_region(r, response.status == "failed", response.schema_version) for r in regions)
        return StructuredReport(response.status, overview, regions,
            NOTICE + "\n\n" + labels.format_response(response, request), response.request_id,
            response.error.code if response.error else None, response.remote_api_called,
            photos=tuple(_photo(photos[pid], response.status == "failed", region_names) for pid in photo_order),
            display_version=display_version, fullness_summary=fullness, contour_overview=contour)
    except Exception:
        pass
    raise StructuredReportError()
