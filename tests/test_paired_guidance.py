"""Explainable guidance from real rules and synthetic metadata, without IO."""

from copy import deepcopy
from dataclasses import replace, FrozenInstanceError
from importlib import import_module, util

import pytest

from meijian_v2.backend_retake_plan import generate_retake_plan
from meijian_v2.paired_retake_validation import validate_paired_retakes
from meijian_v2.structured_report import build_structured_report, StructuredReportError
from meijian_v2.vision_validation import validate_candidate
from test_backend_retake_plan import wire, context
from test_assessment_incomplete import incomplete_case
from test_vision_validation import all_regions_case


def api():
    assert util.find_spec('meijian_v2.paired_guidance') is not None, 'complete retake guidance missing'
    return import_module('meijian_v2.paired_guidance')


def case(data=None, ctx=None):
    data = wire() if data is None else data
    ctx = context(data) if ctx is None else ctx
    plan = generate_retake_plan(data, ctx)
    response = validate_candidate(plan.candidate(data), ctx)
    validate_paired_retakes(response)
    return build_structured_report(response, ctx.request), plan


def test_distinct_goals_survive_four_field_collapse_without_changing_input():
    report, plan = case()
    before = deepcopy((report, plan))
    guidance = api().build_paired_guidance(report, plan)
    items = [i for i in guidance.items if i.basis.region_code == 'B04']
    assert len(report.regions[0].retake_requirements) == 2 and len(items) == 6
    assert {i.basis.allowed_views for i in items} == {
        ('front',), ('left_oblique', 'right_oblique', 'left_profile', 'right_profile')}
    assert {i.basis.obligations for i in items} >= {
        (('alar_base', 'asymmetry'),), (('alar_base', 'contour'),), (('alar_base', 'transition'),)}
    assert tuple(i.basis for i in guidance.items) == plan.items
    assert (report, plan) == before
    assert guidance.request_id == report.request_id and guidance.status == report.status
    with pytest.raises(FrozenInstanceError):
        items[0].why_text = 'changed'


def test_unknown_angles_offer_alternatives_without_guessing_a_side_or_photo():
    report, plan = case()
    guidance = api().build_paired_guidance(report, plan)
    item = next(i for i in guidance.items if i.basis.obligations == (('alar_base', 'contour'),))
    assert '斜侧面' in item.view_text and '近90°侧面' in item.view_text
    assert '或' in item.view_text and '未指定左右' in item.view_text
    assert item.basis.required_view == 'unknown' and item.basis.photo_id is None
    assert '未定位单张' in item.why_text and '模型能力记录' in item.why_text
    front = next(i for i in guidance.items if i.basis.obligations == (('alar_base', 'asymmetry'),))
    assert '正面' in front.view_text and '可用支持记录' in front.why_text
    assert '没有拍' not in front.why_text


def test_chin_projection_guidance_keeps_profile_only_and_no_candidate_is_not_normal():
    data = wire()
    data['observations'] = [o for o in data['observations']
        if o['observation_id'] != 'SIDE_C08' and o['region_code'] != 'B07']
    data['regions']['B07'].update(conclusion='no_candidate_returned', observation_ids=[])
    data['regions']['C08'].update(assessment='partial', observation_ids=['O_C08'], evidence_photo_ids=['P01'])
    data['photos'][1]['region_checks']['C08']['supported_features'][0]['features'].remove('relative_projection')
    report, plan = case(data)
    guidance = api().build_paired_guidance(report, plan)
    item = next(i for i in guidance.items if i.basis.obligations == (('chin', 'relative_projection'),))
    assert '近90°侧面' in item.view_text and '正面' not in item.view_text
    assert all(i.basis.region_code != 'B07' for i in guidance.items)
    assert report.regions[1].conclusion == 'no_candidate_returned' and '不代表正常' in guidance.notice_text


@pytest.mark.parametrize('reason,expected', [('quality_limited', '具体原因未确认'),
    ('low_detail', '细节不足'), ('occluded', '遮挡')])
def test_model_quality_stays_scoped_and_does_not_become_local_detection(reason, expected):
    data = wire()
    data['photos'][1]['region_checks']['B04']['reason_codes'] = [reason]
    report, plan = case(data)
    item = next(i for i in api().build_paired_guidance(report, plan).items if i.basis.source == 'model_quality')
    assert item.basis.photo_id == 'P02' and item.basis.region_code == 'B04'
    assert expected in item.why_text and '模型候选' in item.why_text
    assert 'P02' in item.why_text and '本地检测' not in item.why_text
    assert 'B08' not in item.why_text and '已检测到' not in item.action_text
    assert '目标能力' in item.why_text and '不表示这些属性全部缺失' in item.limitation_text


def test_local_quality_names_only_actual_local_reason():
    data = wire()
    ctx = context(data)
    ctx.photo_checks[0].technical_quality = 'limited'
    ctx.photo_checks[0].quality_reasons = ['low_resolution']
    report, plan = case(data, ctx)
    item = next(i for i in api().build_paired_guidance(report, plan).items if i.basis.source == 'local_quality')
    assert '本地技术检查' in item.why_text and '分辨率偏低' in item.why_text
    assert '模糊' not in item.why_text and '曝光' not in item.why_text


def test_orientation_task_does_not_promise_to_resolve_unknown(all_regions_case):
    ctx, data = all_regions_case
    data = wire(data)
    ctx.photo_checks[0].orientation_status = 'unknown'
    for code in ('B04', 'B08'):
        data['regions'][code].update(assessment='partial', conclusion='undetermined', evidence_photo_ids=[])
    report, plan = case(data, ctx)
    items = api().build_paired_guidance(report, plan).items
    assert items and all(i.kind == 'metadata_check' for i in items)
    assert all('unknown' in i.limitation_text and '不能' in i.limitation_text for i in items)
    assert all('镜像' in i.action_text for i in items)


@pytest.mark.parametrize('outcome', ['side', 'empty'])
def test_incomplete_assessment_does_not_invent_a_capture_task(all_regions_case, outcome):
    ctx, data = incomplete_case(all_regions_case, outcome)
    report, plan = case(data, ctx)
    guidance = api().build_paired_guidance(report, plan)
    assert guidance.items == () and guidance.incomplete_regions == ('B07',)
    assert '不代表正常' in guidance.notice_text


@pytest.mark.parametrize('count,scope', [(0, 'no_face'), (2, 'multiple_faces'), (None, 'face_unknown')])
def test_face_scope_is_a_candidate_check_without_identity_claim(count, scope):
    data = wire()
    data['observations'] = []
    for photo in data['photos']:
        photo.update(face_count=count, face_assessability={0: 'no_face', 2: 'multiple_faces', None: 'unknown'}[count])
        for part in photo['region_checks'].values():
            part.update(visibility='unknown', visible_subregions=[], supported_features=[], reason_codes=[scope])
    for result in data['regions'].values():
        result.update(assessment='unassessable', conclusion='undetermined', observation_ids=[], evidence_photo_ids=[])
    report, plan = case(data)
    items = api().build_paired_guidance(report, plan).items
    assert items and all(i.kind == 'scope_check' and '模型候选' in i.why_text for i in items)
    assert all('身份' in i.limitation_text for i in items)


def test_failed_report_has_no_plan_or_photo_guidance():
    report, plan = case()
    report = replace(report, status='failed', regions=(), photos=(), error_code='MODEL_OUTPUT_INVALID')
    guidance = api().build_paired_guidance(report, None)
    assert guidance.items == () and guidance.incomplete_regions == () and guidance.rules_version is None
    assert '失败' in guidance.notice_text and '不是照片不足' in guidance.notice_text
    with pytest.raises(StructuredReportError):
        api().build_paired_guidance(report, plan)


@pytest.mark.parametrize('damage', ['no_plan', 'version', 'missing_item', 'photo', 'region', 'source',
    'action', 'reason', 'obligation', 'allowed_view', 'required_view', 'incomplete', 'photo_projection', 'limitation'])
def test_inconsistent_or_non_whitelist_guidance_is_rejected_without_echo(damage):
    report, plan = case()
    item = plan.items[0]
    if damage == 'no_plan':
        plan = None
    elif damage == 'version':
        plan = replace(plan, version='PRIVATE')
    elif damage == 'missing_item':
        plan = replace(plan, items=tuple(i for i in plan.items
            if (i.region_code, i.subregion) != (item.region_code, item.subregion)))
    elif damage == 'incomplete':
        plan = replace(plan, incomplete_regions=('B04',))
    elif damage == 'photo_projection':
        photo = replace(report.photos[0], retake_requirements=(report.regions[0].retake_requirements[0],))
        report = replace(report, photos=(photo, *report.photos[1:]))
    elif damage == 'limitation':
        region = replace(report.regions[0], limitations=('occluded',))
        report = replace(report, regions=(region, *report.regions[1:]))
    else:
        field, value = {'photo': ('photo_id', 'PRIVATE'), 'region': ('region_code', 'PRIVATE'),
            'source': ('source', 'PRIVATE'), 'action': ('action_code', 'PRIVATE'), 'reason': ('reason', 'PRIVATE'),
            'obligation': ('obligations', (('PRIVATE', 'contour'),)), 'allowed_view': ('allowed_views', ('PRIVATE',)),
            'required_view': ('required_view', 'PRIVATE')}[damage]
        plan = replace(plan, items=(replace(item, **{field: value}), *plan.items[1:]))
    with pytest.raises(StructuredReportError, match='^STRUCTURED_REPORT_INVALID$'):
        api().build_paired_guidance(report, plan)
