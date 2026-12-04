"""Incomplete candidate assessment is not automatically a photo retake need."""

from copy import deepcopy

import pytest

from meijian_v2.backend_retake_plan import generate_retake_plan
from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic
from meijian_v2.paired_retake_validation import validate_paired_retakes
from meijian_v2.structured_report import build_structured_report
from meijian_v2.vision_validation import validate_candidate, validate_response
from test_backend_retake_plan import wire
from test_paired_report_session import offline, pictures, prepare
from test_vision_provider import envelope
from test_vision_validation import all_regions_case


def incomplete_case(all_regions_case, outcome='side'):
    ctx, legacy = all_regions_case
    data = wire(legacy)
    ctx.request.requested_regions = ['B07']
    for code, result in data['regions'].items():
        result.update(assessment='partial' if code == 'B07' else 'not_requested',
            conclusion='undetermined' if code == 'B07' else 'not_requested', evidence_photo_ids=[])
    if outcome != 'empty':
        data['observations'] = [dict(observation_id='SIDE', region_code='B07', subregion='nasal_bridge',
            side='midline', feature='contour', appearance='flat', reference=None,
            evidence=[dict(photo_id='P2', view='left_profile', subregion='nasal_bridge')],
            uncertainty_codes=['candidate_only'])]
        if outcome == 'both':
            data['observations'].append(dict(observation_id='FRONT', region_code='B07', subregion='nasal_root',
                side='midline', feature='shadow', appearance='darker', reference=None,
                evidence=[dict(photo_id='P1', view='front', subregion='nasal_root')], uncertainty_codes=['candidate_only']))
        data['regions']['B07'].update(conclusion='candidate_observed',
            observation_ids=[o['observation_id'] for o in data['observations']],
            evidence_photo_ids=['P1', 'P2'] if outcome == 'both' else ['P2'])
    return ctx, data


@pytest.mark.parametrize('outcome,status', [('side', 'partial'), ('both', 'partial'), ('empty', 'needs_input')])
def test_complete_photos_keep_incomplete_assessment_without_inventing_retakes(all_regions_case, outcome, status):
    ctx, data = incomplete_case(all_regions_case, outcome)
    original = deepcopy(data)
    with collect_candidate_diagnostic() as diagnostic:
        plan = generate_retake_plan(data, ctx)
        response = validate_candidate(plan.candidate(data), ctx)
        validate_paired_retakes(response)
        response = validate_response(response, ctx.request)
    assert diagnostic.detail is None
    assert plan.items == () and plan.incomplete_regions == ('B07',)
    assert response.status == status and response.regions['B07'].assessment == 'partial'
    assert response.regions['B07'].conclusion == data['regions']['B07']['conclusion']
    assert response.regions['B07'].limitations == ['assessment_incomplete']
    assert response.regions['B07'].retake_requirements == []
    assert response.regions['B07'].evidence_photo_ids == data['regions']['B07']['evidence_photo_ids']
    assert [o.model_dump() for o in response.observations] == data['observations'] and data == original
    report = build_structured_report(response, ctx.request)
    assert '未据此要求补拍' in report.regions[1].text
    assert '不代表正常' in report.full_text


@pytest.mark.parametrize('gap', ['profile', 'front', 'low_detail', 'occluded', 'quality_limited', 'orientation'])
def test_real_photo_gaps_still_require_their_own_actions(all_regions_case, gap):
    ctx, data = incomplete_case(all_regions_case)
    if gap == 'profile':
        next(c for c in data['photos'][1]['region_checks']['B07']['supported_features']
            if c['subregion'] == 'nasal_bridge')['features'].remove('transition')
    elif gap == 'front':
        data['photos'][0]['region_checks']['B07'].update(visibility='none', visible_subregions=[],
            supported_features=[], reason_codes=['missing_view'])
    elif gap == 'orientation':
        ctx.photo_checks[0].orientation_status = 'conflict'
    else:
        data['photos'][0]['region_checks']['B07']['reason_codes'] = [gap]
    plan = generate_retake_plan(data, ctx)
    response = validate_candidate(plan.candidate(data), ctx)
    validate_paired_retakes(response)
    assert response.regions['B07'].retake_requirements
    assert 'assessment_incomplete' not in response.regions['B07'].limitations


@pytest.mark.parametrize('damage', ['profile', 'front', 'low_detail', 'occluded', 'quality_limited',
    'blur', 'exposure', 'orientation', 'declaration', 'unknown_view', 'foreign_photo', 'wrong_subregion',
    'wrong_region', 'no_observations', 'unassessable', 'empty_candidate'])
def test_incomplete_marker_cannot_bypass_real_gaps_or_invalid_evidence(all_regions_case, damage):
    ctx, data = incomplete_case(all_regions_case)
    candidate = deepcopy(data)
    for photo in candidate['photos']:
        photo['retake_requirements'] = []
    for code, result in candidate['regions'].items():
        result.update(limitations=['assessment_incomplete'] if code == 'B07' else [], retake_requirements=[])
    if damage == 'profile':
        next(c for c in candidate['photos'][1]['region_checks']['B07']['supported_features']
            if c['subregion'] == 'nasal_bridge')['features'].remove('transition')
    elif damage == 'front':
        candidate['photos'][0]['region_checks']['B07'].update(visibility='none', visible_subregions=[],
            supported_features=[], reason_codes=['missing_view'])
    elif damage in {'low_detail', 'occluded', 'quality_limited'}:
        candidate['photos'][0]['region_checks']['B07']['reason_codes'] = [damage]
    elif damage in {'blur', 'exposure'}:
        ctx.photo_checks[0].technical_quality = 'limited'
        ctx.photo_checks[0].quality_reasons = [damage]
    elif damage == 'orientation':
        ctx.photo_checks[0].orientation_status = 'conflict'
    elif damage == 'declaration':
        ctx.request.photos[0].declared_view = 'left_profile'
    elif damage == 'unknown_view':
        candidate['photos'][0]['observed_view'] = 'unknown'
    elif damage == 'foreign_photo':
        candidate['observations'][0]['evidence'][0]['photo_id'] = 'FOREIGN'
    elif damage == 'wrong_subregion':
        candidate['observations'][0]['evidence'][0]['subregion'] = 'nasal_root'
    elif damage == 'wrong_region':
        candidate['observations'][0].update(region_code='C08', subregion='chin')
        candidate['observations'][0]['evidence'][0]['subregion'] = 'chin'
    elif damage == 'no_observations':
        candidate['observations'] = []
    elif damage == 'unassessable':
        candidate['regions']['B07']['assessment'] = 'unassessable'
    else:
        candidate['regions']['B07'].update(assessment='assessable', conclusion='no_candidate_returned', observation_ids=[])
        candidate['observations'] = []
    with pytest.raises(ValueError, match='VISION_CONTRACT_INVALID'):
        validate_candidate(candidate, ctx)


@pytest.mark.parametrize('scope', ['photo', 'region_check'])
def test_backend_incomplete_marker_is_not_a_photo_fact(all_regions_case, scope):
    ctx, data = incomplete_case(all_regions_case)
    target = data['photos'][0] if scope == 'photo' else data['photos'][0]['region_checks']['B07']
    target['reason_codes'] = ['assessment_incomplete']
    with pytest.raises(ValueError, match='VISION_CONTRACT_INVALID'):
        plan = generate_retake_plan(data, ctx)
        validate_candidate(plan.candidate(data), ctx)


@pytest.mark.parametrize('damage', ['front_capability', 'quality', 'false_completed', 'extra_evidence'])
def test_response_revalidation_rejects_forged_incomplete_exceptions(all_regions_case, damage):
    ctx, data = incomplete_case(all_regions_case)
    plan = generate_retake_plan(data, ctx)
    payload = validate_candidate(plan.candidate(data), ctx).model_dump()
    if damage == 'front_capability':
        payload['photos'][0]['region_checks']['B07'].update(visibility='none', visible_subregions=[],
            supported_features=[], reason_codes=['missing_view'])
    elif damage == 'quality':
        payload['photos'][0]['region_checks']['B07']['reason_codes'] = ['low_detail']
    elif damage == 'false_completed':
        payload['status'] = 'completed'
        payload['regions']['B07']['assessment'] = 'assessable'
    else:
        payload['regions']['B07']['evidence_photo_ids'] = ['P1', 'P2']
    with pytest.raises(ValueError, match='VISION_CONTRACT_INVALID'):
        validate_response(payload, ctx.request)


@pytest.mark.parametrize('outcome', ['side', 'empty'])
def test_actual_pair_keeps_partial_results_without_fake_retake_or_empty_conclusion(pictures, monkeypatch, outcome):
    data = wire()
    data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B07' or
        (outcome == 'side' and o['observation_id'] == 'SIDE_B07')]
    data['regions']['B07'].update(assessment='partial', conclusion='candidate_observed' if outcome == 'side' else 'undetermined',
        observation_ids=['SIDE_B07'] if outcome == 'side' else [], evidence_photo_ids=['P02'] if outcome == 'side' else [])
    original = deepcopy(data)
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda req: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None and result.status == 'partial'
        response = result._response
        assert response.regions['B07'].assessment == 'partial'
        assert response.regions['B07'].conclusion == data['regions']['B07']['conclusion']
        assert response.regions['B07'].evidence_photo_ids == data['regions']['B07']['evidence_photo_ids']
        assert response.regions['B07'].limitations == ['assessment_incomplete']
        assert response.regions['B07'].retake_requirements == []
        assert [o.model_dump() for o in response.observations] == data['observations']
        assert data == original and len(calls) == 1
        assert '未据此要求补拍' in session.project(result).full_text
        assert session.execute_once(session.challenge).error_code == 'EXECUTION_USED' and len(calls) == 1
        object.__setattr__(session._retake_plan, 'incomplete_regions', ())
        with pytest.raises(ValueError, match='STRUCTURED_REPORT_INVALID'):
            session.project(result)
    finally:
        session.close()
