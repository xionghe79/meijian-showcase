import asyncio

import httpx
import pytest
import socket

from meijian_v2 import local_live_api as live
from meijian_v2 import vision_provider as provider
from meijian_v2.main import app
from test_inner_c_paired_report import inner_c_candidate
from test_face_pilot import cartoon
from test_vision_provider import config, envelope


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError('Real network forbidden')
    monkeypatch.setattr(socket, 'getaddrinfo', denied)


@pytest.mark.parametrize('invalid', [False, True])
def test_live_http_v28_with_mock_transport(monkeypatch, invalid):
    calls = []
    monkeypatch.setattr(live, 'load_local_config', lambda: config(provider, model_id='DeepSeek-V4.1-Flash'))
    def transport(**kwargs):
        def send(request):
            calls.append(request)
            candidate = inner_c_candidate()
            if invalid:
                from copy import deepcopy
                candidate['photos'][1]['region_checks']['INNER_C'] = deepcopy(candidate['photos'][0]['region_checks']['INNER_C'])
                candidate['observations'][0]['evidence'][0]['photo_id'] = 'P02'
            return envelope(candidate)
        return httpx.MockTransport(send)
    monkeypatch.setattr(httpx, 'HTTPTransport', transport)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8770') as client:
            data = (await client.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + data['id']
            headers = {'Authorization': 'Bearer ' + data['token']}
            try:
                for slot in (0, 1):
                    result = await client.put(path + f'/photos/{slot}', headers=headers, content=cartoon())
                    assert result.status_code == 200
                body = dict(views=['left_oblique', 'left_profile'], mirrors=['unknown', 'unknown'],
                    declarations=dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
                                      same_person_same_session=True, photo_source='self'))
                denied = dict(body, declarations={})
                assert (await client.post(path + '/prepare', headers=headers, json=denied)).status_code == 422
                prepared = await client.post(path + '/prepare', headers=headers, json=body)
                assert prepared.status_code == 200, prepared.text
                assert not calls
                confirmation = prepared.json()
                stale = confirmation
                confirmation = (await client.post(path + '/prepare', headers=headers, json=body)).json()
                assert (await client.post(path + '/execute', headers=headers, json=dict(
                    revision=stale['revision'], challenge=stale['challenge'], confirmed=True))).status_code == 409
                execute = dict(revision=confirmation['revision'], challenge=confirmation['challenge'], confirmed=False)
                assert (await client.post(path + '/execute', headers=headers, json=execute)).status_code == 403
                execute['confirmed'] = True
                assert (await client.post(path + '/execute', headers=headers, json=execute)).status_code == 200
                for _ in range(200):
                    state = (await client.get(path + '/status', headers=headers)).json()
                    if state['status'] != 'running':
                        break
                    await asyncio.sleep(.01)
                result = await client.get(path + '/report', headers=headers)
                assert result.status_code == 200, (state, result.text)
                if invalid:
                    assert result.json()['report']['error_code'] == 'MODEL_OUTPUT_INVALID'
                    assert result.json()['diagnostic'] is not None
                    context = result.json()['diagnostic']['region_check_context']
                    assert context['observed_view'] == 'left_profile'
                    assert context['supported_features'] == ['transition']
                    return
                assert result.json()['report']['error_code'] is None, result.text
                assert len(result.json()['report']['regions']) == 34
                assert result.json()['provenance']['validator_version'].endswith('inner-c.v6')
                await client.post(path + '/execute', headers=headers, json=execute)
                assert len(calls) == 1
                params = dict(region_code='INNER_C', observation_id='inner_brow_to_nasal_root', photo_id='P01')
                image = await client.get(path + '/evidence', headers=headers, params=params)
                assert image.status_code == 200 and image.headers['cache-control'] == 'no-store'
                params['photo_id'] = 'P02'
                assert (await client.get(path + '/evidence', headers=headers, params=params)).status_code == 403
                assert (await client.get(path.replace('/live/', '/mock/') + '/report', headers=headers)).status_code == 403
            finally:
                await client.delete(path, headers=headers)
            assert (await client.get(path + '/report', headers=headers)).status_code == 404
    asyncio.run(run())


@pytest.mark.parametrize(('error', 'expected'), [
    (provider.ProviderError('MODEL_NOT_CONFIGURED'), 'MODEL_NOT_CONFIGURED'),
    (provider.ProviderError('MODEL_CONFIG_INVALID'), 'LIVE_PREPARATION_FAILED'),
    (RuntimeError('synthetic-private-detail'), 'LIVE_PREPARATION_FAILED'),
])
def test_prepare_configuration_failure_is_safe(monkeypatch, error, expected):
    def unavailable():
        raise error
    monkeypatch.setattr(live, 'load_local_config', unavailable)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8870') as client:
            session = (await client.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + session['id']
            headers = {'Authorization': 'Bearer ' + session['token']}
            try:
                for slot in (0, 1):
                    assert (await client.put(path + f'/photos/{slot}', headers=headers, content=cartoon())).status_code == 200
                body = dict(views=['front', 'left_profile'], mirrors=['unknown', 'unknown'],
                    declarations=dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
                        same_person_same_session=True, photo_source='self'))
                result = await client.post(path + '/prepare', headers=headers, json=body)
                assert result.status_code == 422
                assert result.json() == {'detail': expected}
            finally:
                await client.delete(path, headers=headers)
    asyncio.run(run())
