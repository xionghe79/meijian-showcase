import asyncio
from types import SimpleNamespace as NS

import httpx
import pytest

from meijian_v2 import local_live_api as live
from meijian_v2.main import app
from meijian_v2.structured_report import StructuredReportError


class Core:
    def __init__(self, result):
        self.result = result
        self.closed = False

    def project(self, result):
        if self.closed or result is not self.result:
            raise StructuredReportError()
        obs = NS(region_code='NASOLABIAL_FOLD', subregion='nasolabial_fold_segment', feature='crease', appearance='visible')
        return NS(request_id=self.result, error_code=None, status='partial', regions=[NS(observations=[obs])])

    def close(self):
        self.closed = True


def test_context_http_binding_and_privacy():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8770') as c:
            session = (await c.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + session['id']
            h = {'Authorization': 'Bearer ' + session['token']}
            value = live.memory._sessions[session['id']]
            try:
                assert (await c.get(path+'/advice/questions', headers=h)).status_code == 409
                value.update(state='succeeded', core=Core('request-a'), actual_result='request-a')
                q = await c.get(path+'/advice/questions', headers=h)
                assert q.status_code == 200
                q = q.json()
                assert q['context_revision'] == 0
                assert len(q['questions']) == 5
                assert (await c.get(path+'/advice/questions')).status_code == 403
                body = {k: q[k] for k in ('source_request_id', 'source_report_token', 'question_version', 'consent_version')}
                body.update(expected_context_revision=0, personal_information_consent=True,
                            answers=[dict(question_id='symptoms', status='reported_negative', value='none')])
                attempts = await asyncio.gather(*(c.put(path+'/advice/context', headers=h, json=body) for _ in range(2)))
                assert sorted(r.status_code for r in attempts) == [200, 409]
                result = next(r for r in attempts if r.status_code == 200)
                data = result.json()
                assert data['context_revision'] == 1
                answer = next(a for a in data['answers'] if a['question_id']=='symptoms')
                assert answer['source'] == 'user_report' and answer['answer_id'] and answer['reported_at']
                assert next(a for a in data['answers'] if a['question_id']=='goal')['status'] == 'not_asked'
                assert (await c.put(path+'/advice/context', headers=h, json=body)).status_code == 409
                body['expected_context_revision'] = 1
                body['consent_version'] = 'obsolete'
                assert (await c.put(path+'/advice/context', headers=h, json=body)).status_code == 409
                body['consent_version'] = q['consent_version']
                body['expected_context_revision'] = 1
                body['personal_information_consent'] = False
                body['answers'] = []
                revoked = (await c.put(path+'/advice/context', headers=h, json=body)).json()
                assert revoked['answers'] == [] and revoked['context_revision'] == 2
                value.update(core=Core('request-b'), actual_result='request-b')
                newer = (await c.get(path+'/advice/questions', headers=h)).json()
                assert newer['context_revision'] == 0
                body['expected_context_revision'] = 0
                assert (await c.put(path+'/advice/context', headers=h, json=body)).status_code == 409
                value['actual_result'] = 'forged'
                assert (await c.get(path+'/advice/questions', headers=h)).status_code == 403
                value['actual_result'] = 'request-b'
                value['core'].close()
                assert (await c.get(path+'/advice/questions', headers=h)).status_code == 403
            finally:
                await c.delete(path, headers=h)
    asyncio.run(run())

@pytest.mark.parametrize('question,status,value', [
    ('goal', 'reported_positive', 'understand'),
    ('changes', 'reported_negative', 'none'),
    ('symptoms', 'unknown', None),
    ('care_habits', 'declined', None),
    ('preference', 'not_asked', None),
])
def test_answer_states(question, status, value):
    from meijian_v2.advice_context import AnswerInput
    assert AnswerInput(question_id=question, status=status, value=value).status == status


@pytest.mark.parametrize('patch', [
    {'question_id': 'medical_history'}, {'status': 'unknown', 'value': 'none'},
    {'status': 'reported_negative', 'value': None}, {'value': 'unbounded text'},
    {'professional_review': True}, {'status': 'reported_positive', 'value': 'none'},
])
def test_answer_rejects_invalid_or_professional_fields(patch):
    from pydantic import ValidationError
    from meijian_v2.advice_context import AnswerInput
    with pytest.raises(ValidationError):
        AnswerInput(**dict(dict(question_id='symptoms', status='reported_negative', value='none'), **patch))


from test_paired_report_session import pictures, prepare


def test_actual_report_questions_and_closed_gate(pictures, monkeypatch):
    from test_inner_c_paired_report import inner_c_candidate
    from test_vision_provider import envelope
    data = inner_c_candidate()
    target = 'nasolabial_fold_segment'
    data['regions']['NASOLABIAL_FOLD'].update(assessment='partial', conclusion='candidate_observed',
        observation_ids=['fold'], evidence_photo_ids=[])
    data['photos'][0]['observed_view'] = 'front'
    data['observations'] = []
    data['regions']['INNER_C'].update(assessment='unassessable', conclusion='undetermined', observation_ids=[])
    data['photos'][0]['region_checks']['INNER_C'] = dict(visibility='none', visible_subregions=[], supported_features=[], reason_codes=[])
    data['photos'][0]['region_checks']['NASOLABIAL_FOLD'] = dict(visibility='complete',
        visible_subregions=[target], supported_features=[dict(subregion=target, features=['crease'])], reason_codes=[])
    data['observations'].append(dict(observation_id='fold', region_code='NASOLABIAL_FOLD',
        subregion=target, side='unknown', feature='crease', appearance='visible', reference=None,
        evidence=[dict(photo_id='P01', view='front', subregion=target)], uncertainty_codes=['candidate_only']))
    core, calls, _ = prepare(pictures, monkeypatch, inner_c=True,
        views=('front', 'left_profile'), handler=lambda _: envelope(data))
    result = core.execute_once(core.challenge)
    assert result.error_code is None, result.contract_diagnostic
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8770') as c:
            created = (await c.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + created['id']
            h = {'Authorization': 'Bearer '+created['token']}
            v = live.memory._sessions[created['id']]
            v.update(core=core, actual_result=result, state='succeeded')
            try:
                q = await c.get(path+'/advice/questions', headers=h)
                assert q.status_code == 200, q.text
                assert q.json()['source_request_id'] == core.project(result).request_id
                body = {k: q.json()[k] for k in ('source_request_id', 'source_report_token', 'question_version', 'consent_version')}
                body.update(expected_context_revision=0, personal_information_consent=True, answers=[])
                assert (await c.put(path+'/advice/context', headers=h, json=body)).status_code == 200
                current = (await c.get(path+'/advice/questions', headers=h)).json()
                request = {k: current[k] for k in ('source_request_id', 'source_report_token',
                    'question_version', 'consent_version', 'context_id', 'context_revision')}
                request['knowledge_release'] = 'unpublished'
                integrated = await c.post(path+'/advice/report', headers=h, json=request)
                assert integrated.status_code == 200, integrated.text
                assert integrated.json()['sections'][0]['claims'][0]['observation_ids'] == ['fold']
                core.close()
                assert (await c.get(path+'/advice/report', headers=h)).status_code == 403
                assert (await c.get(path+'/advice/questions', headers=h)).status_code == 403
            finally:
                await c.delete(path, headers=h)
    try:
        asyncio.run(run())
        assert len(calls) == 1
    finally:
        core.close()


@pytest.mark.parametrize('patch', [
    {'personal_information_consent': 'true'}, {'expected_context_revision': True},
    {'professional_review': True}, {'source_report_token': 'x'*65},
    {'answers': [dict(question_id='symptoms', status='unknown')]*2},
    {'personal_information_consent': False, 'answers': [dict(question_id='goal', status='unknown')]},
])
def test_strict_context_input(patch):
    from pydantic import ValidationError
    from meijian_v2.advice_context import ContextInput, QUESTION_VERSION, CONSENT_VERSION
    data = dict(source_request_id='r', source_report_token='t', question_version=QUESTION_VERSION,
                consent_version=CONSENT_VERSION, expected_context_revision=0,
                personal_information_consent=True, answers=[])
    with pytest.raises(ValidationError):
        ContextInput(**dict(data, **patch))
