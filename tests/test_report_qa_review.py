"""Independent regression checks for report QA reading restrictions."""
import asyncio

import httpx
import pytest

from meijian_v2 import local_live_api as live
from meijian_v2.main import app
from test_report_qa_eval import SyntheticCore
from test_report_qa import setup, ask as ask_core


async def with_session(check):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1:8770') as client:
        made=(await client.post('/api/v1/live/sessions')).json()
        path='/api/v1/live/sessions/'+made['id']
        headers={'Authorization':'Bearer '+made['token']}
        value=live.memory._sessions[made['id']]
        core=SyntheticCore('mixed')
        value.update(state='succeeded',core=core,actual_result=core.result)
        try:
            await check(client,path,headers,value)
        finally:
            await client.delete(path,headers=headers)


async def ask(client,path,headers,question):
    ctx=(await client.get(path+'/qa/context',headers=headers)).json()
    body={k:ctx[k] for k in ('qa_version','source_request_id','qa_report_token','conversation_id')}
    body.update(expected_revision=ctx['revision'],question=question)
    response=await client.post(path+'/qa/turns',headers=headers,json=body)
    assert response.status_code==200,response.text
    return response.json()


def test_health_guard_requires_explicit_background_submission():
    async def check(client,path,headers,value):
        answer=await ask(client,path,headers,'鼻唇沟有疼痛，我可以先做什么？')
        assert answer['personal_advice_requires_refresh'] is True
        # Opening the form only creates its initial context; it is not a new consent/submission.
        opened=await client.get(path+'/advice/questions',headers=headers)
        assert opened.status_code==200,opened.text
        ctx=(await client.get(path+'/qa/context',headers=headers)).json()
        assert ctx['personal_advice_requires_refresh'] is True
        cleared=(await client.delete(path+'/qa/context',headers=headers)).json()
        assert cleared['personal_advice_requires_refresh'] is True
        assert '疼痛' not in repr(value.get('qa_health_guard'))
    asyncio.run(with_session(check))


def test_negative_symptom_clause_does_not_hide_positive_change():
    async def check(client,path,headers,value):
        answer=await ask(client,path,headers,'鼻唇沟没有疼痛，但是突然肿了，我可以先做什么？')
        assert answer['personal_advice_requires_refresh'] is True
    asyncio.run(with_session(check))


def test_unknown_anatomical_side_cannot_select_single_observation():
    async def check(client,path,headers,value):
        answer=await ask(client,path,headers,'左侧鼻梁的依据在哪？')
        assert answer['status']=='clarify'
        assert not any(c['type']=='report_observation' for c in answer['citations'])
    asyncio.run(with_session(check))


def test_explicit_absent_region_cannot_reuse_previous_focus():
    async def check(client,path,headers,value):
        value['core'].report=__import__('test_report_qa_eval').synthetic_report('no_fold')
        first=await ask(client,path,headers,'鼻梁这次怎么看？')
        assert first['focus']['region_code']=='B07'
        answer=await ask(client,path,headers,'法令纹这次怎么看？')
        assert answer['status'] in {'clarify','unavailable'}
        assert answer['focus'] is None
        assert not any(c.get('region_code')=='B07' for c in answer['citations'])
    asyncio.run(with_session(check))


@pytest.mark.parametrize('question', ['鼻梁凸形是什么意思', '鼻梁是什么意思', '鼻梁凸形的依据是哪张'])
def test_matching_or_generic_terms_still_answer(question):
    value, reader = setup()
    answer = ask_core(value, reader, question)
    assert answer['status'] == 'answered'
    assert answer['focus']['observation_id'] == 'nose'
    assert answer['remote_api_called'] is False


def test_explicit_term_selects_matching_observation_without_changing_report():
    from dataclasses import replace
    value, reader = setup()
    core = value['core']
    report = core.project(value['actual_result'])
    region = report.regions[0]
    other = replace(region.observations[0], observation_id='concave', appearance='concave')
    report = replace(report, regions=(replace(region, observations=(*region.observations, other)), *report.regions[1:]))
    core.project = lambda result: report
    answer = ask_core(value, reader, '鼻梁凸形是什么意思')
    assert answer['status'] == 'answered'
    assert answer['focus']['observation_id'] == 'nose'
    assert len(core.project(value['actual_result']).regions[0].observations) == 2
