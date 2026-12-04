import asyncio

import httpx

from meijian_v2 import local_live_api as live
from meijian_v2 import vision_provider as provider
from meijian_v2.main import app
from test_advice_context import Core
from test_face_pilot import cartoon
from test_vision_provider import config


def test_photo_change_and_preparation_discard_answered_context(monkeypatch):
    # Configuration is synthetic; preparation never sends a provider request.
    monkeypatch.setattr(live, 'load_local_config',
                        lambda: config(provider, model_id='DeepSeek-V4.1-Flash'))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url='http://127.0.0.1:8770') as client:
            created = (await client.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + created['id']
            headers = {'Authorization': 'Bearer ' + created['token']}
            value = live.memory._sessions[created['id']]

            async def answer(request_id):
                value.update(state='succeeded', core=Core(request_id), actual_result=request_id)
                question = (await client.get(path + '/advice/questions', headers=headers)).json()
                body = {key: question[key] for key in (
                    'source_request_id', 'source_report_token', 'question_version', 'consent_version')}
                body.update(expected_context_revision=0, personal_information_consent=True,
                            answers=[dict(question_id='goal', status='reported_positive', value='basic_care')])
                response = await client.put(path + '/advice/context', headers=headers, json=body)
                assert response.status_code == 200
                return body

            try:
                old = await answer('before-upload')
                for slot in (0, 1):
                    response = await client.put(path + f'/photos/{slot}', headers=headers, content=cartoon())
                    assert response.status_code == 200
                assert 'advice_context' not in value and 'advice_source' not in value
                assert (await client.get(path + '/advice/questions', headers=headers)).status_code == 409
                await answer('after-upload')
                assert (await client.put(path + '/advice/context', headers=headers, json=old)).status_code == 409
                preparation = dict(views=['front', 'left_profile'], mirrors=['unknown', 'unknown'],
                    declarations=dict(processing_consent=True, transfer_consent=True,
                        adult_confirmed=True, same_person_same_session=True, photo_source='self'))
                response = await client.post(path + '/prepare', headers=headers, json=preparation)
                assert response.status_code == 200, response.text
                assert 'advice_context' not in value and 'advice_source' not in value
                assert (await client.get(path + '/advice/questions', headers=headers)).status_code == 409
            finally:
                await client.delete(path, headers=headers)
            assert (await client.get(path + '/advice/questions', headers=headers)).status_code == 404

    asyncio.run(run())
