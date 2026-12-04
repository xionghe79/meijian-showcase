from copy import deepcopy

import pytest

from test_inner_c_paired_report import inner_c_candidate, REGION
from test_paired_report_session import pictures, prepare, offline
from test_vision_provider import envelope


@pytest.mark.parametrize('view,features', [('left_profile', ['transition']), ('front', ['transition']),
    ('unknown', ['transition']), ('left_oblique', ['contour']), ('right_oblique', ['transition', 'contour'])])
def test_unused_inner_c_capability_is_withdrawn(pictures, monkeypatch, view, features):
    data = inner_c_candidate()
    data['photos'][1]['observed_view'] = view
    part = deepcopy(data['photos'][0]['region_checks'][REGION])
    part['supported_features'][0]['features'] = features
    data['photos'][1]['region_checks'][REGION] = part
    original = deepcopy(data['observations'])
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, views=('left_oblique', view),
                              handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None, session.project(result).full_text
        assert result._response.photos[1].region_checks[REGION].supported_features == []
        assert [item.model_dump() for item in result._response.observations] == original
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize('features', [['contour'], ['transition', 'contour']])
def test_referenced_wrong_feature_drops_candidate_without_inventing_support(pictures, monkeypatch, features):
    data = inner_c_candidate()
    data['photos'][0]['region_checks'][REGION]['supported_features'][0]['features'] = features
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, views=('left_oblique', 'left_profile'),
                              handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code is None, session.project(result).full_text
        region = result._response.regions[REGION]
        assert region.assessment == 'unassessable' and region.conclusion == 'undetermined'
        assert not region.observation_ids and not result._response.observations
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize('case', ['private_feature', 'extra_field', 'wrong_subregion', 'wrong_photo', 'view_conflict'])
def test_withdrawal_cannot_hide_invalid_candidate(pictures, monkeypatch, case):
    data = inner_c_candidate()
    part = deepcopy(data['photos'][0]['region_checks'][REGION])
    part['supported_features'][0]['features'] = ['contour']
    data['photos'][1]['region_checks'][REGION] = part
    if case == 'private_feature':
        part['supported_features'][0]['features'] = ['PRIVATE_FEATURE']
    elif case == 'extra_field':
        part['PRIVATE_FIELD'] = 'PRIVATE_VALUE'
    elif case == 'wrong_subregion':
        part['supported_features'][0]['subregion'] = 'chin'
    elif case == 'wrong_photo':
        data['photos'][1]['photo_id'] = 'PRIVATE_PHOTO'
    else:
        data['observations'][0]['evidence'][0]['view'] = 'left_profile'
    session, _, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == 'MODEL_OUTPUT_INVALID'
        assert 'PRIVATE' not in session.project(result).full_text
    finally:
        session.close()
