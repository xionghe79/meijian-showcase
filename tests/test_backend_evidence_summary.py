"""Pair-only derived summaries; synthetic metadata and single-attempt Mock IO."""

from contextlib import closing
from copy import deepcopy

import pytest

from meijian_v2.vision_validation import validate_candidate, validate_response
from test_backend_retake_plan import context, plan, wire
from test_paired_report_session import offline, pictures, prepare, paired_candidate


@pytest.mark.parametrize('region', ['B04', 'B07', 'B08', 'C08'])
@pytest.mark.parametrize('summary', [[], ['P01'], ['P02'], ['P02', 'P01']])
def test_observed_summary_is_derived_without_changing_observations(region, summary):
    data = wire()
    data['regions'][region]['evidence_photo_ids'] = summary
    original = deepcopy(data)
    generated = plan(data).candidate(data)
    expected = sorted({e['photo_id'] for o in data['observations']
        if o['observation_id'] in data['regions'][region]['observation_ids'] for e in o['evidence']})
    assert generated['regions'][region]['evidence_photo_ids'] == expected
    assert generated['observations'] == original['observations'] and data == original
    for code, result in original['regions'].items():
        assert all(generated['regions'][code][key] == result[key]
            for key in ('assessment', 'conclusion', 'observation_ids'))
    response = validate_candidate(generated, context(data))
    assert response.status == 'partial'
    validate_response(response.model_dump(), context(data).request)


def test_screenshot_extra_p02_is_not_published_as_b04_evidence(pictures, monkeypatch):
    data = paired_candidate()
    data['regions']['B04']['evidence_photo_ids'] = ['P01', 'P02']
    original = deepcopy(data)
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        assert result.error_code is None and result.contract_diagnostic is None
        response = result._response
        assert response.regions['B04'].evidence_photo_ids == ['P01']
        assert [o.model_dump() for o in response.observations] == original['observations']
        report = session.project(result)
        assert report.regions[0].evidence_photo_ids == ('P01',)
        with pytest.raises(ValueError):
            session.evidence_image(result, region_code='B04', observation_id=None, photo_id='P02')
        assert not session._photos.is_open and len(calls) == 1
        assert session.execute_once(session.challenge).error_code == 'EXECUTION_USED'
        assert data == original


@pytest.mark.parametrize('kind', ['summary_unknown', 'reference_missing', 'cross_region', 'orphan',
    'evidence_unknown', 'wrong_subregion', 'unsupported', 'unknown_view', 'declared_conflict',
    'unreferenced_coverage', 'empty_observations', 'no_candidate_gap', 'undetermined_evidence'])
def test_deriving_summary_does_not_hide_invalid_evidence_or_states(kind):
    data = wire()
    data['regions']['B04']['evidence_photo_ids'] = ['P01', 'P02']
    ctx = context(data)
    observation = next(o for o in data['observations'] if o['region_code'] == 'B04')
    if kind == 'summary_unknown':
        data['regions']['B04']['evidence_photo_ids'] = ['P01', 'FOREIGN']
    elif kind == 'reference_missing':
        data['regions']['B04']['observation_ids'] = ['MISSING']
    elif kind == 'cross_region':
        data['regions']['B04']['observation_ids'] = ['O_C08']
    elif kind == 'orphan':
        other = deepcopy(observation)
        subregion = 'nasolabial_junction' if observation['subregion'] == 'alar_base' else 'alar_base'
        other.update(observation_id='ORPHAN', subregion=subregion)
        for evidence in other['evidence']:
            evidence['subregion'] = subregion
        data['observations'].append(other)
    elif kind == 'evidence_unknown':
        observation['evidence'][0]['photo_id'] = 'FOREIGN'
    elif kind == 'wrong_subregion':
        observation['evidence'][0]['subregion'] = 'chin'
    elif kind == 'unsupported':
        data['photos'][0]['region_checks']['B04']['supported_features'] = []
    elif kind == 'unknown_view':
        data['photos'][0]['observed_view'] = 'unknown'
        ctx.request.photos[0].declared_view = 'unknown'
    elif kind == 'declared_conflict':
        ctx.request.photos[0].declared_view = 'left_profile'
    elif kind == 'unreferenced_coverage':
        for o in data['observations']:
            if o['region_code'] == 'B07':
                for evidence in o['evidence']:
                    evidence.update(photo_id='P01', view='front')
    elif kind == 'empty_observations':
        data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B04']
        data['regions']['B04']['observation_ids'] = []
    elif kind == 'no_candidate_gap':
        data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B07']
        data['regions']['B07'].update(conclusion='no_candidate_returned', observation_ids=[], evidence_photo_ids=['P01'])
    else:
        data['observations'] = [o for o in data['observations'] if o['region_code'] != 'B04']
        data['regions']['B04'].update(conclusion='undetermined', observation_ids=[], evidence_photo_ids=['P01'])
    original = deepcopy(data)
    with pytest.raises(ValueError):
        from meijian_v2.backend_retake_plan import PairedCandidate, generate_retake_plan
        generated = generate_retake_plan(PairedCandidate.model_validate(data), ctx).candidate(data)
        validate_candidate(generated, ctx)
    assert data == original


@pytest.mark.parametrize('conclusion', ['no_candidate_returned', 'undetermined'])
def test_nonobserved_conclusions_keep_their_own_evidence_rules(conclusion):
    data = wire()
    code = 'B07' if conclusion == 'no_candidate_returned' else 'B04'
    data['observations'] = [o for o in data['observations'] if o['region_code'] != code]
    result = data['regions'][code]
    result.update(conclusion=conclusion, observation_ids=[])
    if conclusion == 'undetermined':
        result.update(assessment='unassessable', evidence_photo_ids=[])
    generated = plan(data).candidate(data)
    assert generated['regions'][code]['evidence_photo_ids'] == result['evidence_photo_ids']
    validate_candidate(generated, context(data))


def test_shared_candidate_still_rejects_inconsistent_summary():
    data = paired_candidate()
    data['regions']['B04']['evidence_photo_ids'] = ['P01', 'P02']
    with pytest.raises(ValueError):
        validate_candidate(data, context(data))


@pytest.mark.parametrize('kind', ['unknown_summary', 'unknown_evidence', 'unsupported_extra_evidence',
    'cross_region', 'missing_reference', 'unknown_view'])
def test_invalid_observations_still_fail_in_actual_single_attempt(pictures, monkeypatch, kind):
    data = paired_candidate()
    data['regions']['B04']['evidence_photo_ids'] = ['P01', 'P02']
    observation = next(o for o in data['observations'] if o['region_code'] == 'B04')
    if kind == 'unknown_summary':
        data['regions']['B04']['evidence_photo_ids'].append('PRIVATE-FOREIGN')
    elif kind == 'unknown_evidence':
        observation['evidence'][0]['photo_id'] = 'PRIVATE-FOREIGN'
    elif kind == 'unsupported_extra_evidence':
        observation['evidence'].append(dict(photo_id='P02', view='left_profile', subregion=observation['subregion']))
    elif kind == 'cross_region':
        data['regions']['B04']['observation_ids'] = ['O_C08']
    elif kind == 'missing_reference':
        data['regions']['B04']['observation_ids'] = ['PRIVATE-MISSING']
    else:
        data['photos'][0]['observed_view'] = 'unknown'
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        assert result.error_code == 'MODEL_OUTPUT_INVALID' and result._response is None
        assert session.project(result).status == 'failed'
        assert 'PRIVATE' not in session.project(result).full_text
        assert not session._photos.is_open and len(calls) == 1
        assert session.execute_once(session.challenge).error_code == 'EXECUTION_USED'


def test_published_summary_tampering_is_rejected(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch)
    with closing(session):
        result = session.execute_once(session.challenge)
        assert result.error_code is None and len(calls) == 1
        result._response.regions['B04'].evidence_photo_ids = ['P01', 'P02']
        with pytest.raises(ValueError):
            validate_response(result._response.model_dump(), result._request)
        with pytest.raises(ValueError, match='STRUCTURED_REPORT_INVALID'):
            session.project(result)
