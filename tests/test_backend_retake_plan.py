"""Backend-owned retakes; synthetic capability metadata, no network or photos."""

from copy import deepcopy
from importlib import import_module

import pytest

from meijian_v2.vision_contract import BackendContext
from test_paired_report_session import paired_candidate
from test_paired_report_session import pictures, offline, prepare
from test_vision_provider import envelope
from test_vision_validation import all_regions_case
from meijian_v2.vision_contract import SUBREGIONS, View
from meijian_v2.vision_validation import allowed_views, validate_candidate
from typing import get_args


def wire(data=None):
    data = deepcopy(data if data is not None else paired_candidate())
    for photo in data['photos']:
        photo.pop('retake_requirements')
    for region in data['regions'].values():
        region.pop('limitations')
        region.pop('retake_requirements')
    return data


def context(data):
    from conftest import PROVENANCE
    return BackendContext(request=dict(schema_version='meijian.vision.v1', requested_regions=list(data['regions']),
        photos=[dict(photo_id=p['photo_id'], declared_view=p['observed_view'], declared_mirror='not_mirrored') for p in data['photos']],
        declarations={}), photo_checks=[dict(photo_id=p['photo_id'], technical_quality='accepted',
        quality_reasons=[], orientation_status='unknown') for p in data['photos']], provenance=PROVENANCE,
        origin='synthetic_fixture', remote_api_called=False, provider_config_id='test', authorization=None)


def plan(data):
    api = import_module('meijian_v2.backend_retake_plan')
    candidate = api.PairedCandidate.model_validate(data)
    return api.generate_retake_plan(candidate, context(data))


def test_backend_plan_preserves_input_observations_and_evidence():
    data = wire()
    original = deepcopy(data)
    result = plan(data)
    draft = result.candidate(data)
    assert data == original
    assert draft['observations'] == data['observations']
    for code, value in data['regions'].items():
        assert all(draft['regions'][code][k] == v for k, v in value.items())
    assert result.version == 'meijian.retake.rules.v5'
    with pytest.raises((AttributeError, TypeError)):
        result.version = 'changed'


@pytest.mark.parametrize('owner,field', [('photo','retake_requirements'), ('region','retake_requirements'), ('region','limitations')])
def test_new_protocol_rejects_model_owned_backend_fields(owner, field):
    api = import_module('meijian_v2.backend_retake_plan')
    data = wire()
    target = data['photos'][0] if owner == 'photo' else data['regions']['B08']
    target[field] = []
    with pytest.raises(ValueError):
        api.PairedCandidate.model_validate(data)


def test_columella_and_b04_shape_retakes_never_guess_front():
    result = plan(wire())
    for item in result.items:
        if item.action_code == 'add_view' and (item.region_code == 'B04' or item.subregion == 'columella'):
            assert item.required_view in {'unknown', None, 'left_profile', 'right_profile', 'left_oblique', 'right_oblique'}


def test_detail_front_improvement_keeps_separate_missing_side_capability():
    data = wire()
    data['photos'][0]['region_checks']['B08']['reason_codes'] = ['low_detail']
    result = plan(data)
    items = [i for i in result.items if i.region_code == 'B08']
    assert any(i.required_view == 'front' and i.action_code == 'increase_detail' for i in items)
    assert any(i.subregion == 'columella' and i.action_code == 'add_view' for i in items)
    assert not any(i.required_view == 'front' and i.action_code == 'add_view' for i in items)


@pytest.mark.parametrize('cause,action', [('occluded','remove_occlusion'), ('low_detail','increase_detail'), ('quality_limited','increase_detail')])
def test_chin_projection_gap_uses_corresponding_profile_cause(cause, action):
    data = wire()
    data['observations'] = [o for o in data['observations'] if o['observation_id'] != 'SIDE_C08']
    data['regions']['C08'].update(assessment='partial', observation_ids=['O_C08'], evidence_photo_ids=['P01'])
    check = data['photos'][1]['region_checks']['C08']
    check['supported_features'][0]['features'].remove('relative_projection')
    check['reason_codes'] = [cause]
    result = plan(data)
    items = [i for i in result.items if i.region_code == 'C08']
    assert any(i.required_view == 'left_profile' and i.action_code == action for i in items)
    assert not any(i.required_view == 'front' for i in items)


def test_unassessable_with_complete_capabilities_is_rejected_without_invented_retake():
    data = wire()
    data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B07']
    data['regions']['B07'].update(assessment='unassessable', conclusion='undetermined', observation_ids=[], evidence_photo_ids=[])
    with pytest.raises(ValueError, match='VISION_CONTRACT_INVALID'):
        plan(data)


def test_v6_actual_pair_generates_bound_plan_once(pictures, monkeypatch):
    data = wire()
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda req: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None
        report = session.project(result)
        assert result.provenance.prompt_version == 'meijian.report.paired.prompt.v8'
        assert result._response.observations == [import_module('meijian_v2.vision_contract').Observation.model_validate(o) for o in data['observations']]
        assert '后端生成' in report.notice
        assert 'meijian.retake.rules.v5' in report.full_text
        assert len(calls) == 1
        assert session.execute_once(session.challenge).error_code == 'EXECUTION_USED'
        session._retake_plan = None
        with pytest.raises(ValueError):
            session.project(result)
    finally:
        session.close()


def test_v6_rejects_legacy_wire_without_retry(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda req: envelope(paired_candidate()))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == 'MODEL_OUTPUT_INVALID'
        assert result.failure_phase == 'candidate_contract'
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize('region,sub,feature', [(r, s, f) for r, subs in SUBREGIONS.items() for s in sorted(subs)
    for f in ('contour', 'transition', *(['asymmetry'] if s in {'alar_base','nasolabial_junction','nasal_ala'} else []),
              *(['relative_projection'] if r == 'C08' else []))])
@pytest.mark.parametrize('view', get_args(View))
def test_every_missing_obligation_retains_canonical_allowed_angles(all_regions_case, region, sub, feature, view):
    api = import_module('meijian_v2.backend_retake_plan')
    ctx, data = all_regions_case
    data = wire(data)
    data['regions'][region].update(assessment='partial', conclusion='undetermined', evidence_photo_ids=[])
    data['photos'][1]['observed_view'] = view
    ctx.request.photos[1].declared_view = view
    ctx.photo_checks[1].orientation_status = 'unknown' if view == 'unknown' else 'confirmed'
    for p in data['photos']:
        for capability in p['region_checks'][region]['supported_features']:
            if capability['subregion'] == sub and feature in capability['features']:
                capability['features'].remove(feature)
    result = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    matching = [i for i in result.items if i.region_code == region and (sub, feature) in i.obligations]
    assert matching
    assert all(i.allowed_views == tuple(allowed_views(region, sub, feature)) for i in matching)
    assert all(i.required_view == 'unknown' or i.required_view in i.allowed_views for i in matching)


def test_fully_covered_without_observations_does_not_invent_missing_view(all_regions_case):
    api = import_module('meijian_v2.backend_retake_plan')
    ctx, data = all_regions_case
    data = wire(data)
    result = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    assert result.items == ()
    assert validate_candidate(result.candidate(data), ctx).status == 'completed'


def test_unknown_view_occlusion_keeps_actual_cause_without_guessing_angle():
    data = wire()
    data['photos'][0]['observed_view'] = 'unknown'
    data['photos'][0]['region_checks']['B08']['reason_codes'] = ['occluded']
    data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B08']
    data['regions']['B08'].update(conclusion='undetermined', observation_ids=[], evidence_photo_ids=[])
    result = plan(data)
    assert any(i.region_code == 'B08' and i.required_view == 'unknown' and i.action_code == 'remove_occlusion'
        for i in result.items)


@pytest.mark.parametrize('cause,action', [('blur','increase_detail'), ('low_resolution','increase_detail'), ('exposure','even_lighting')])
def test_local_quality_reason_maps_to_appropriate_action(cause, action):
    api = import_module('meijian_v2.backend_retake_plan')
    data = wire()
    ctx = context(data)
    ctx.photo_checks[0].technical_quality = 'limited'
    ctx.photo_checks[0].quality_reasons = [cause]
    result = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    assert any(i.photo_id == 'P01' and i.action_code == action for i in result.items)
    if cause == 'blur':
        assert not any(i.action_code == 'even_lighting' for i in result.items)


@pytest.mark.parametrize('field,value', [('version','changed'), ('items',())])
def test_internal_plan_mutation_is_bound_to_actual_result(pictures, monkeypatch, field, value):
    session, _, _ = prepare(pictures, monkeypatch)
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None
        object.__setattr__(session._retake_plan, field, value)
        with pytest.raises(ValueError, match='STRUCTURED_REPORT_INVALID'):
            session.project(result)
    finally:
        session.close()


def test_faulty_backend_plan_is_identified_without_publishing_or_retry(pictures, monkeypatch):
    from test_paired_report_session import inject_backend_candidate
    from test_retake_failure_diagnostics import invalid_retake
    inject_backend_candidate(monkeypatch, invalid_retake())
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == 'MODEL_OUTPUT_INVALID'
        assert result.contract_diagnostic.location == 'backend_retake_plan'
        assert result.contract_diagnostic.retake_context.region_code == 'B07'
        assert result._response is None and session._retake_plan is None
        assert len(calls) == 1
    finally:
        session.close()


def test_rules_version_change_requires_new_confirmation_and_zero_requests(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        monkeypatch.setattr(import_module('meijian_v2.paired_report_session'), 'RETAKE_RULES_VERSION', 'changed')
        result = session.execute_once(session.challenge)
        assert result.error_code == 'REMOTE_NOT_AUTHORIZED' and calls == []
    finally:
        session.close()


def test_only_orientation_missing_does_not_generate_another_front(all_regions_case):
    api = import_module('meijian_v2.backend_retake_plan')
    ctx, data = all_regions_case
    data = wire(data)
    ctx.photo_checks[0].orientation_status = 'unknown'
    for code in ('B04', 'B08'):
        data['regions'][code].update(assessment='partial', conclusion='undetermined', evidence_photo_ids=[])
    result = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    assert result.items and all(i.action_code == 'confirm_orientation' for i in result.items)
    validate_candidate(result.candidate(data), ctx)


@pytest.mark.parametrize('count,scope', [(0,'out_of_scope'), (2,'out_of_scope'), (None,'needs_input')])
def test_face_scope_keeps_original_status_rules(count, scope):
    api = import_module('meijian_v2.backend_retake_plan')
    data = wire()
    data['observations'] = []
    for r in data['regions'].values():
        r.update(assessment='unassessable', conclusion='undetermined', observation_ids=[], evidence_photo_ids=[])
    reason = 'no_face' if count == 0 else 'multiple_faces' if count == 2 else 'face_unknown'
    for photo in data['photos']:
        photo.update(face_count=count, face_assessability='no_face' if count == 0 else 'multiple_faces' if count == 2 else 'unknown')
        for c in photo['region_checks'].values():
            c.update(visibility='none', visible_subregions=[], supported_features=[], reason_codes=[reason])
    ctx = context(data)
    result = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    assert all(i.action_code == 'single_person' and i.required_view == 'unknown' for i in result.items)
    assert validate_candidate(result.candidate(data), ctx).status == scope


def test_front_cause_does_not_replace_chin_projection_gap():
    data = wire()
    data['observations'] = [o for o in data['observations'] if o['observation_id'] != 'SIDE_C08']
    data['regions']['C08'].update(assessment='partial', observation_ids=['O_C08'], evidence_photo_ids=['P01'])
    data['photos'][1]['region_checks']['C08']['supported_features'][0]['features'].remove('relative_projection')
    data['photos'][0]['region_checks']['C08']['reason_codes'] = ['low_detail']
    result = plan(data)
    assert any(i.region_code == 'C08' and ('chin','relative_projection') in i.obligations
        and i.action_code == 'add_view' and i.allowed_views == ('left_profile','right_profile') for i in result.items)
    assert not any(i.region_code == 'C08' and i.required_view == 'left_profile' and i.action_code == 'increase_detail'
        for i in result.items)


@pytest.mark.parametrize('conflict', ['declaration', 'orientation'])
def test_quality_improvement_cannot_hide_independent_view_conflict(conflict):
    api = import_module('meijian_v2.backend_retake_plan')
    data = wire()
    data['observations'] = [o for o in data['observations'] if not o['observation_id'].startswith('SIDE_')]
    for code in ('B07','C08'):
        data['regions'][code].update(assessment='partial', observation_ids=['O_' + code], evidence_photo_ids=['P01'])
        data['photos'][1]['region_checks'][code]['reason_codes'] = ['low_detail']
    ctx = context(data)
    if conflict == 'declaration':
        ctx.request.photos[1].declared_view = 'right_profile'
    else:
        ctx.photo_checks[1].orientation_status = 'conflict'
    result = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    for code in ('B07','C08'):
        items = [i for i in result.items if i.region_code == code]
        assert any(i.action_code == 'confirm_orientation' and i.reason == 'view_conflict' for i in items)
        assert any(i.action_code == 'increase_detail' for i in items)
    validate_candidate(result.candidate(data), ctx)
