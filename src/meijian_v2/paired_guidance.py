"""Pair-only immutable explanations of bound retake rules; no IO or new claims."""

from dataclasses import dataclass, astuple
from typing import get_args

from .backend_retake_plan import PAIRED_CONTRACTS, PlannedRetake, RetakePlan
from .structured_report import StructuredReport, StructuredReportError
from . import strict_report as labels
from . import brow_tail_region, eye_shape_regions, jawline_region, lateral_canthus_region, mentolabial_region, mouth_corner_region, marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region, perioral_lines_region, tear_trough_region, under_eye_region
from .vision_contract import Feature, VISION_CONTRACTS, View

DISPLAY_VERSION = 'meijian.paired.guidance.v1'
NOTICE = ('指导依据含模型候选，未经独立视觉核验；无候选及评估未完成不代表正常。'
    '当前每次恰好两张，建议不是最少拍摄计划，不保证所有目标同时完成。'
    '补拍后由你选择替换照片；换图或修改声明会清除旧报告与确认，须重新准备并核对整组、用途、服务、次数和费用。'
    '无法确认同一人同次拍摄时不能沿用旧声明；不自动发送或重试。')
FEATURES = {"texture": "粗略纹理", 'contour': '轮廓', 'transition': '衔接', 'asymmetry': '双侧比较', 'crease': '折线',
    'relative_projection': '相对下唇位置', 'shadow': '光影'}
SOURCES = {'local_quality': '本地技术检查', 'model_quality': '模型候选记录，未独立核验',
    'capability_gap': '后端按模型能力记录与既有视角规则推导',
    'front_overview': '后端按模型能力记录与既有正面总览规则推导',
    'orientation': '后端按方向状态、用户声明和模型观察视角推导',
    'face_scope': '模型候选人脸范围记录，未独立核验'}


@dataclass(frozen=True, slots=True)
class GuidanceItem:
    basis: PlannedRetake
    kind: str
    why_text: str
    action_text: str
    view_text: str
    limitation_text: str


@dataclass(frozen=True, slots=True)
class PairedGuidance:
    display_version: str
    rules_version: str | None
    request_id: str
    status: str
    items: tuple[GuidanceItem, ...]
    incomplete_regions: tuple[str, ...]
    notice_text: str


def _require(condition):
    if not condition:
        raise StructuredReportError()


def _key(item):
    return item.region_code, item.subregion, item.required_view, item.action_code


def _validate(report, plan, schema_version):
    regions = {r.code: r for r in report.regions}
    version = schema_version or next((key for key, contract in VISION_CONTRACTS.items()
                    if regions.keys() == contract.subregions.keys()), 'meijian.vision.v1')
    expected = PAIRED_CONTRACTS[version][1]
    subregions = VISION_CONTRACTS[version].subregions
    front_targets = inner_c_region.FRONT_TARGETS_BY_VERSION.get(version, {})
    single_targets = (inner_c_region.SINGLE_TARGETS if version == inner_c_region.SCHEMA_VERSION
                      else temple_contour_region.SINGLE_TARGETS if version in {temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION}
                      else preauricular_transition_region.SINGLE_TARGETS if version == preauricular_transition_region.SCHEMA_VERSION
                      else mandibular_angle_region.SINGLE_TARGETS if version == mandibular_angle_region.SCHEMA_VERSION
                      else brow_ridge_region.SINGLE_TARGETS if version == brow_ridge_region.SCHEMA_VERSION
                      else forehead_profile_region.SINGLE_TARGETS if version == forehead_profile_region.SCHEMA_VERSION
                      else malar_profile_region.SINGLE_TARGETS if version == malar_profile_region.SCHEMA_VERSION
                      else malar_crease_region.SINGLE_TARGETS if version == malar_crease_region.SCHEMA_VERSION
                      else cheek_hollow_region.SINGLE_TARGETS if version == cheek_hollow_region.SCHEMA_VERSION
                      else pericommissural_fullness_region.SINGLE_TARGETS if version == pericommissural_fullness_region.SCHEMA_VERSION
                      else marionette_lines_region.SINGLE_TARGETS if version == marionette_lines_region.SCHEMA_VERSION
                      else perioral_lines_region.SINGLE_TARGETS if version == perioral_lines_region.SCHEMA_VERSION
                      else mouth_corner_region.SINGLE_TARGETS if version == mouth_corner_region.SCHEMA_VERSION
                      else mentolabial_region.SINGLE_TARGETS if version == mentolabial_region.SCHEMA_VERSION
                      else front_targets)
    if front_targets:
        _require(regions.keys() == subregions.keys())
    _require(type(plan) is RetakePlan and plan.version == expected
        and type(plan.items) is tuple and type(plan.incomplete_regions) is tuple
        and type(plan.conflicting_regions) is tuple)
    photos = {p.photo_id: p for p in report.photos}
    _require(set(regions) <= subregions.keys() and len(regions) == len(report.regions)
        and len(photos) == len(report.photos))
    for item in plan.items:
        _require(type(item) is PlannedRetake and item.region_code in regions
            and item.subregion in subregions[item.region_code] | {None}
            and item.action_code in labels.ACTIONS and item.reason in labels.REASONS
            and item.source in SOURCES and item.photo_id in set(photos) | {None}
            and item.required_view in {*get_args(View), None}
            and type(item.allowed_views) is tuple and all(v in get_args(View) for v in item.allowed_views)
            and type(item.obligations) is tuple)
        _require(all(type(t) is tuple and len(t) == 2 and t[0] in subregions[item.region_code]
            and (t[1] == single_targets[item.region_code].feature
                 if item.region_code in single_targets else t[1] == "texture" if item.region_code == skin_texture_region.REGION
                 else t[1] in get_args(Feature))
            for t in item.obligations))
    _require(len(set(plan.incomplete_regions)) == len(plan.incomplete_regions)
        and set(plan.incomplete_regions) == {r.code for r in report.regions if r.limitations == ('assessment_incomplete',)})
    _require(len(set(plan.conflicting_regions)) == len(plan.conflicting_regions)
        and set(plan.conflicting_regions) == {r.code for r in report.regions if r.limitations == ('conflicting_views',)}
        and set(plan.conflicting_regions) <= front_targets.keys())
    for region in report.regions:
        items = [i for i in plan.items if i.region_code == region.code]
        _require({_key(i) for i in items} == {_key(i) for i in region.retake_requirements})
        reasons = {i.reason for i in items}
        if region.code in plan.incomplete_regions:
            reasons.add('assessment_incomplete')
        if region.code in plan.conflicting_regions:
            reasons.add('conflicting_views')
        _require(set(region.limitations) == reasons)
        if region.assessment == 'not_requested':
            _require(not items)
    for photo in report.photos:
        _require({_key(i) for i in plan.items if i.photo_id == photo.photo_id}
            == {_key(i) for i in photo.retake_requirements})


def _view_text(item):
    if item.required_view not in {None, 'unknown'}:
        return labels.VIEWS[item.required_view] + '（拍摄目标，实际可评估性仍待分析）'
    views = set(item.allowed_views) - {'unknown'}
    if not views:
        return '当前不能确定拍摄角度。'
    if views == {'front'}:
        return '规则目标为正面；已有同类视角时仍缺目标的可用支持记录，具体原因尚未确认。'
    # Keep the exact alternatives: never narrow a mixed or one-sided set.
    groups = []
    remaining = set(views)
    for pair, title in [({'left_oblique', 'right_oblique'}, '斜侧面（未指定左右）'),
                        ({'left_profile', 'right_profile'}, '近90°侧面（未指定左右）')]:
        if pair <= remaining:
            groups.append(title)
            remaining -= pair
    groups.extend(labels.VIEWS[v] for v in get_args(View) if v in remaining)
    return '允许选择：' + '或'.join(groups) + '；不是要求拍齐所有角度。'


def _item(item, photos, schema_version):
    target = '；'.join(dict.fromkeys(labels.SUBREGIONS[s] + '/' + FEATURES[f] for s, f in item.obligations))
    photo = f'拟改善对象 {item.photo_id}' if item.photo_id is not None else '针对本次整组，未定位单张'
    source = SOURCES[item.source]
    reason = labels.REASONS[item.reason]
    if item.source in {'capability_gap', 'front_overview'}:
        reason = '本次缺少该目标的可用支持记录，不能据此断言物理上缺少照片或照片模糊'
        if (item.region_code == jawline_region.REGION and item.subregion is None
                and item.obligations):
            reason = '本次缺少同一张侧面照片对两项目标的完整支持记录'
    elif item.source == 'model_quality' and item.reason == 'quality_limited':
        reason = '该部位质量受限，具体原因未确认'
    elif item.source == 'local_quality':
        local = photos[item.photo_id].quality_reasons if item.photo_id is not None else ()
        _require(bool(local))
        reason = '、'.join(labels.QUALITY_REASONS[r] for r in local)
    why = f'{source}；{photo}；{reason}。' + (f'目标能力：{target}。' if target else '')
    kind = 'capture'
    action = {'add_view': '建议核对目标的可见性，并按允许角度选择能提供该目标支持的照片。',
        'increase_detail': '建议选择保留更多原始细节的照片，并核对目标区域是否清晰可见。',
        'remove_occlusion': '建议使目标区域无遮挡，保留所需面部范围。',
        'even_lighting': '建议使用均匀光线，避免目标区域强烈明暗变化。',
        'confirm_orientation': '请核对被拍者自身左右、实际拍摄视角及照片是否镜像。',
        'single_person': '请核对输入为明确的单人面部照片，面部完整入镜。'}[item.action_code]
    limitation = '建议不能保证补拍后可评估，也不表示该部位存在问题。'
    if (schema_version in {tear_trough_region.SCHEMA_VERSION, mentolabial_region.SCHEMA_VERSION, mouth_corner_region.SCHEMA_VERSION, perioral_lines_region.SCHEMA_VERSION, marionette_lines_region.SCHEMA_VERSION, pericommissural_fullness_region.SCHEMA_VERSION, cheek_hollow_region.SCHEMA_VERSION, malar_crease_region.SCHEMA_VERSION, malar_profile_region.SCHEMA_VERSION, forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}
            and item.region_code in {'B04', 'B08'}
            and item.action_code == 'add_view' and item.required_view in {None, 'unknown'}):
        action = '请先核对现有照片能否支持该部位和属性。'
    if (item.region_code == lateral_canthus_region.REGION and item.action_code == 'add_view'
            and item.required_view == 'unknown'):
        action = '请先核对现有正面照片能否清楚辨认外眼角外侧皮肤。'
    if (item.region_code == under_eye_region.REGION and item.action_code == 'add_view'
            and item.required_view == 'unknown'):
        action = '请先核对现有正面照片中眼下和邻近皮肤是否都清楚可见、光照是否可比较。'
    if (item.region_code == brow_tail_region.REGION and item.action_code == 'add_view'
            and item.required_view == 'unknown'):
        action = '请先核对现有正面照片中相邻眉身、眉尾末段及端点是否清楚可见。'
    if (item.region_code in eye_shape_regions.TARGETS and item.action_code == 'add_view'
            and item.required_view == 'unknown'):
        action = '请先核对现有正面照片的目标边界是否清楚，留意眼妆、睫毛和反光遮挡。'
    if (item.region_code == tear_trough_region.REGION and item.action_code == 'add_view'
            and item.required_view == 'unknown'):
        action = '请先核对现有正面照片能否清楚辨认内眼角、下睑和上颊过渡。'
    if (item.region_code == mentolabial_region.REGION and item.action_code == 'add_view'
            and item.required_view == 'unknown'):
        action = '请核对近90°侧面能否清楚辨认下唇红缘、唇下皮肤和颏部起始轮廓。'
    if item.source == 'model_quality' and item.reason == 'quality_limited':
        action = '建议核对清晰度、光照与局部遮挡；这些是检查建议，具体原因尚未确认。'
    if item.source in {'local_quality', 'model_quality'}:
        limitation += '目标能力不表示这些属性全部缺失；部位级原因不能定位到具体亚单位缺陷。'
    if item.action_code == 'confirm_orientation':
        kind = 'metadata_check'
        limitation = ('当前入口方向仍为 unknown，填写声明不能建立方向认证或解除双侧比较限制；'
            '不能保证重新拍摄解决此限制，不会自动重发。')
    elif item.action_code == 'single_person':
        kind = 'scope_check'
        limitation = '人脸范围来自模型候选，不证明同一人或身份已核验。'
    # Copy even frozen basis values: the view does not expose the session's plan objects.
    return GuidanceItem(PlannedRetake(*astuple(item)), kind, why, action, _view_text(item), limitation)


def build_paired_guidance(report: StructuredReport, plan: RetakePlan | None, *, schema_version=None) -> PairedGuidance:
    """Internal pure projection; only the owning session can prove actual-result binding."""
    try:
        _require(type(report) is StructuredReport)
        if report.status == 'failed':
            _require(plan is None)
            return PairedGuidance(DISPLAY_VERSION, None, report.request_id, report.status, (), (),
                '执行、协议或处理失败，不是照片不足；请先处理固定错误，重新发送须另行确认，不自动重试。')
        _require(report.status in {'completed', 'partial', 'needs_input', 'out_of_scope'})
        _validate(report, plan, schema_version)
        photos = {p.photo_id: p for p in report.photos}
        return PairedGuidance(DISPLAY_VERSION, plan.version, report.request_id, report.status,
            tuple(_item(i, photos, schema_version) for i in plan.items), plan.incomplete_regions, NOTICE)
    except Exception:
        pass
    raise StructuredReportError() from None
