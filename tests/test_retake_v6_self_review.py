"""Real generator -> final gates, including mixed causes and orientation gaps."""

from copy import deepcopy
from importlib import import_module

import pytest

from meijian_v2.paired_retake_validation import validate_paired_retakes
from meijian_v2.vision_validation import validate_candidate
from test_backend_retake_plan import wire
from test_vision_validation import all_regions_case
from test_paired_report_session import offline, pictures, prepare
from test_vision_provider import envelope


def generated(data, ctx):
    api = import_module('meijian_v2.backend_retake_plan')
    plan = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    response = validate_candidate(plan.candidate(data), ctx)
    validate_paired_retakes(response)
    return plan, response


@pytest.mark.parametrize('cause,action', [('low_detail','increase_detail'), ('occluded','remove_occlusion'),
    ('quality_limited','increase_detail')])
def test_b07_front_overview_quality_is_not_ignored_when_profile_is_complete(all_regions_case, cause, action):
    ctx, legacy = all_regions_case
    data = wire(legacy)
    data['regions']['B07'].update(assessment='partial', conclusion='undetermined', evidence_photo_ids=[])
    data['photos'][0]['region_checks']['B07']['reason_codes'] = [cause]
    original = deepcopy(data)
    plan, response = generated(data, ctx)
    assert any(i.region_code == 'B07' and i.required_view == 'front' and i.action_code == action for i in plan.items)
    assert not any(i.region_code == 'B07' and i.action_code == 'add_view' for i in plan.items)
    assert response.status == 'partial' and data == original


@pytest.mark.parametrize('region', ['B04', 'B08'])
@pytest.mark.parametrize('cause', ['low_detail','occluded','quality_limited'])
def test_profile_improvement_can_coexist_with_only_front_orientation_gap(all_regions_case, region, cause):
    ctx, legacy = all_regions_case
    data = wire(legacy)
    ctx.photo_checks[0].orientation_status = 'unknown'
    for code in ('B04','B08'):
        data['regions'][code].update(assessment='partial', conclusion='undetermined', evidence_photo_ids=[])
    data['photos'][1]['region_checks'][region]['reason_codes'] = [cause]
    plan, response = generated(data, ctx)
    assert any(i.region_code == region and i.required_view == 'left_profile' for i in plan.items)
    assert any(i.region_code == region and i.action_code == 'confirm_orientation' for i in plan.items)
    assert not any(i.region_code == region and i.action_code == 'add_view' for i in plan.items)
    assert response.status == 'partial'


def test_unmatched_limited_state_names_region_without_inventing_a_retake(pictures, monkeypatch):
    data = wire()
    data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B07']
    data['regions']['B07'].update(assessment='unassessable', conclusion='undetermined', observation_ids=[], evidence_photo_ids=[])
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda req: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == 'MODEL_OUTPUT_INVALID' and result._response is None
        detail = getattr(result.contract_diagnostic, 'backend_plan_context', None)
        assert detail is not None
        assert (detail.rule, detail.region_code, detail.assessment) == ('limited_state_without_basis', 'B07', 'unassessable')
        text = session.project(result).full_text
        assert '部位：B07' in text and 'limited_state_without_basis' in text
        assert 'PRIVATE' not in text and len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize('field,value', [('rule','PRIVATE'), ('region_code','C08'), ('assessment','partial'),
    ('conclusion', 'candidate_observed'), ('reason_codes', ('orientation_unknown',))])
def test_backend_plan_diagnostic_is_signed(pictures, monkeypatch, field, value):
    data = wire()
    data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B07']
    data['regions']['B07'].update(assessment='unassessable', conclusion='undetermined', observation_ids=[], evidence_photo_ids=[])
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda req: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        detail = getattr(result.contract_diagnostic, 'backend_plan_context', None)
        assert detail is not None
        object.__setattr__(detail, field, value)
        with pytest.raises(ValueError, match='STRUCTURED_REPORT_INVALID'):
            session.project(result)
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize('region,index', [('B07',0), ('B04',1), ('B08',1)])
@pytest.mark.parametrize('cause', ['low_detail','occluded','quality_limited'])
@pytest.mark.parametrize('declared', [('unknown','unknown'), ('front','left_profile')])
def test_actual_pair_keeps_all_observations_with_mixed_retake_causes(
        pictures, monkeypatch, all_regions_case, region, index, cause, declared):
    data = wire()
    for photo, complete in zip(data['photos'], all_regions_case[1]['photos']):
        photo['region_checks'] = deepcopy(complete['region_checks'])
    data['regions']['B07']['assessment'] = 'partial' if region == 'B07' else 'assessable'
    data['photos'][index]['region_checks'][region]['reason_codes'] = [cause]
    original = deepcopy(data)
    session, calls, _ = prepare(pictures, monkeypatch, views=declared, handler=lambda req: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None and result.status == 'partial'
        assert [o.model_dump() for o in result._response.observations] == data['observations']
        assert len(calls) == 1 and data == original
        assert session._retake_plan.version == 'meijian.retake.rules.v5'
        assert session.execute_once(session.challenge).error_code == 'EXECUTION_USED'
    finally:
        session.close()


@pytest.mark.parametrize('invalid', ['missing_capability','wrong_subregion','wrong_angle','missing_shape','wrong_photo'])
def test_confirm_orientation_cannot_hide_a_real_capability_gap(all_regions_case, invalid):
    api = import_module('meijian_v2.backend_retake_plan')
    ctx, legacy = all_regions_case
    data = wire(legacy)
    ctx.photo_checks[0].orientation_status = 'unknown'
    for code in ('B04','B08'):
        data['regions'][code].update(assessment='partial', conclusion='undetermined', evidence_photo_ids=[])
    data['photos'][1]['region_checks']['B08']['reason_codes'] = ['low_detail']
    if invalid in {'missing_capability','missing_shape'}:
        sub, feature = ('nasal_ala','asymmetry') if invalid == 'missing_capability' else ('nasal_tip','transition')
        for c in data['photos'][0]['region_checks']['B08']['supported_features']:
            if c['subregion'] == sub:
                c['features'].remove(feature)
    plan = api.generate_retake_plan(api.PairedCandidate.model_validate(data), ctx)
    candidate = plan.candidate(data)
    # An intentionally wrong backend plan must still be rejected. This is test
    # fault injection; no production suggestion or observation is removed.
    candidate['regions']['B08']['limitations'] = ['low_detail','orientation_unknown']
    candidate['regions']['B08']['retake_requirements'] = [
        dict(region_code='B08', subregion=None, required_view='left_profile', action_code='increase_detail'),
        dict(region_code='B08', subregion='nasal_tip' if invalid == 'wrong_subregion' else 'nasal_ala',
            required_view='left_profile' if invalid == 'wrong_angle' else 'front', action_code='confirm_orientation')]
    for photo in candidate['photos']:
        photo['retake_requirements'] = [i for i in photo['retake_requirements'] if i['region_code'] != 'B08']
    if invalid == 'wrong_photo':
        confirmation = candidate['regions']['B08']['retake_requirements'].pop()
        candidate['photos'][1]['retake_requirements'].append(confirmation)
    response = validate_candidate(candidate, ctx)
    with pytest.raises(ValueError, match='VISION_CONTRACT_INVALID'):
        validate_paired_retakes(response)


@pytest.mark.parametrize('field,value', [('rule','PRIVATE'), ('region_code','PRIVATE'), ('assessment','PRIVATE'),
    ('conclusion', 'PRIVATE'), ('reason_codes', ('orientation_unknown', 'PRIVATE')), ('reason_codes', 'PRIVATE')])
def test_backend_plan_capture_never_echoes_unknown_values_or_overwrites_first(field, value):
    from meijian_v2.candidate_diagnostics import capture_backend_plan_failure, capture_graph_failure, collect_candidate_diagnostic
    values = dict(rule='limited_state_without_basis', region_code='B07', assessment='partial')
    with collect_candidate_diagnostic() as state:
        capture_backend_plan_failure(**(values | {field:value}))
        assert state.detail is None
        capture_backend_plan_failure(**values)
        first = state.detail
        capture_graph_failure('photo_binding')
        assert state.detail is first and 'PRIVATE' not in repr(state)


def b07_front_case(all_regions_case, conflict, causes):
    ctx, legacy = all_regions_case
    data = wire(legacy)
    ctx.request.requested_regions = ['B07']
    for code, result in data['regions'].items():
        result.update(assessment='partial' if code == 'B07' else 'not_requested',
            conclusion='undetermined' if code == 'B07' else 'not_requested', evidence_photo_ids=[])
    if conflict == 'declaration':
        ctx.request.photos[0].declared_view = 'left_profile'
        ctx.photo_checks[0].orientation_status = 'unknown'
    elif conflict == 'orientation':
        ctx.photo_checks[0].orientation_status = 'conflict'
    data['photos'][0]['region_checks']['B07']['reason_codes'] = list(causes) + (['view_conflict'] if conflict else [])
    return ctx, data


@pytest.mark.parametrize('conflict', ['declaration', 'orientation', None])
@pytest.mark.parametrize('cause,action', [('low_detail','increase_detail'), ('occluded','remove_occlusion'),
    ('quality_limited','increase_detail')])
@pytest.mark.parametrize('side_gap', [False, True])
def test_b07_front_quality_keeps_its_own_conflict_and_separate_profile_gap(
        all_regions_case, conflict, cause, action, side_gap):
    ctx, data = b07_front_case(all_regions_case, conflict, [cause])
    if side_gap:
        next(c for c in data['photos'][1]['region_checks']['B07']['supported_features']
            if c['subregion'] == 'nasal_bridge')['features'].remove('transition')
    original, context_before = deepcopy(data), ctx.model_dump()
    plan, response = generated(data, ctx)
    expected_reasons = {cause} | ({'view_conflict'} if conflict else set()) | ({'missing_view'} if side_gap else set())
    assert set(response.regions['B07'].limitations) == expected_reasons
    assert any(i.photo_id == 'P1' and i.required_view == 'front' and i.action_code == action for i in plan.items)
    confirmations = [i for i in plan.items if i.action_code == 'confirm_orientation']
    assert [(i.photo_id, i.subregion, i.required_view, i.reason, i.allowed_views) for i in confirmations] == (
        [('P1', None, 'unknown', 'view_conflict', ('front',))] if conflict else [])
    assert not any(t.action_code == 'confirm_orientation' for t in response.photos[1].retake_requirements)
    assert any(t.action_code == 'confirm_orientation' for t in response.photos[0].retake_requirements) == bool(conflict)
    missing = [i for i in plan.items if i.action_code == 'add_view']
    if side_gap:
        assert len(missing) == 1
        assert (missing[0].subregion, missing[0].required_view, missing[0].obligations, missing[0].allowed_views) == (
            'nasal_bridge', 'unknown', (('nasal_bridge', 'transition'),), ('left_profile', 'right_profile'))
    else:
        assert missing == []
    assert response.regions['B07'].assessment == 'partial' and response.status == 'needs_input'
    assert data == original and ctx.model_dump() == context_before


@pytest.mark.parametrize('conflict', ['declaration', 'orientation'])
def test_b07_front_conflict_alone_never_invents_a_quality_improvement(all_regions_case, conflict):
    ctx, data = b07_front_case(all_regions_case, conflict, [])
    plan, response = generated(data, ctx)
    assert 'view_conflict' in response.regions['B07'].limitations
    assert any(i.photo_id == 'P1' and i.required_view == 'unknown' and i.action_code == 'confirm_orientation'
        for i in plan.items)
    assert not any(i.action_code in {'increase_detail', 'remove_occlusion', 'even_lighting'} for i in plan.items)


def test_b07_unknown_photo_quality_does_not_guess_a_front_or_profile(all_regions_case):
    ctx, data = b07_front_case(all_regions_case, None, ['low_detail'])
    data['photos'][0]['observed_view'] = 'unknown'
    ctx.request.photos[0].declared_view = 'unknown'
    ctx.photo_checks[0].orientation_status = 'unknown'
    plan, response = generated(data, ctx)
    assert response.photos[0].observed_view == 'unknown'
    assert [(i.required_view, i.action_code) for i in plan.items if i.photo_id == 'P1'] == [('unknown', 'increase_detail')]


def test_actual_pair_keeps_profile_observations_and_all_front_conflict_causes(pictures, monkeypatch, all_regions_case):
    data = wire()
    for photo, complete in zip(data['photos'], all_regions_case[1]['photos']):
        photo['region_checks'] = deepcopy(complete['region_checks'])
    data['observations'] = [o for o in data['observations'] if o['observation_id'].startswith('SIDE_')]
    for code, result in data['regions'].items():
        ids = [o['observation_id'] for o in data['observations'] if o['region_code'] == code]
        result.update(assessment='partial', conclusion='candidate_observed' if ids else 'undetermined',
            observation_ids=ids, evidence_photo_ids=['P02'] if ids else [])
    data['photos'][0]['region_checks']['B07']['reason_codes'] = ['low_detail', 'occluded', 'quality_limited', 'view_conflict']
    original = deepcopy(data)
    session, calls, _ = prepare(pictures, monkeypatch, views=('left_profile', 'left_profile'), handler=lambda req: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None and result.status == 'partial'
        response = result._response
        assert set(response.regions['B07'].limitations) == {'low_detail', 'occluded', 'quality_limited', 'view_conflict'}
        assert [o.model_dump() for o in response.observations] == data['observations']
        assert all(response.regions[code].evidence_photo_ids == value['evidence_photo_ids'] for code, value in data['regions'].items())
        confirmations = [i for i in session._retake_plan.items if i.region_code == 'B07' and i.action_code == 'confirm_orientation']
        assert [(i.photo_id, i.required_view) for i in confirmations] == [('P01', 'unknown')]
        assert session.project(result).status == 'partial' and data == original and len(calls) == 1
        assert session.execute_once(session.challenge).error_code == 'EXECUTION_USED' and len(calls) == 1
    finally:
        session.close()
