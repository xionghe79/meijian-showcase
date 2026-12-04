"""Real core + in-memory synthetic pictures + mocked provider + ASGI QA regression."""
import asyncio
from copy import deepcopy

import httpx
import pytest

from meijian_v2 import local_live_api as live, vision_provider as provider
from meijian_v2.main import app
from meijian_v2.paired_report_session import _GuiPairedReportSession
from meijian_v2.vision_contract import Declarations
from test_face_pilot import cartoon
from test_inner_c_paired_report import inner_c_candidate
from test_vision_provider import config, envelope


@pytest.mark.parametrize('feature,appearance,question', [
    ('contour','concave','鼻梁本次凸形是什么意思'),
    ('contour','convex','鼻梁本次凹形是什么意思'),
    ('contour','flat','鼻梁本次凸形的依据是哪张'),
    ('contour','rounded','鼻梁有棱角怎么理解'),
    ('transition','interrupted','鼻梁连续是什么意思'),
    ('transition','continuous','鼻梁不连续是什么意思'),
    ('contour','concave','鼻梁不是凹形是什么意思'),
    ('contour','concave','鼻梁凹形和凸形有什么区别'),
])
def test_real_core_qa_does_not_answer_different_or_negated_term(monkeypatch, feature, appearance, question):
    async def run():
        data=inner_c_candidate()
        sub='nasal_bridge'
        data['photos'][1]['region_checks']['B07']=dict(visibility='partial', visible_subregions=[sub],
            supported_features=[dict(subregion=sub,features=[feature])],reason_codes=['missing_view'])
        data['regions']['B07'].update(assessment='partial',conclusion='candidate_observed',observation_ids=['bridge'],evidence_photo_ids=[])
        data['observations'].append(dict(observation_id='bridge',region_code='B07',subregion=sub,side='unknown',
            feature=feature,appearance=appearance,reference=None,evidence=[dict(photo_id='P02',view='left_profile',subregion=sub)],uncertainty_codes=['candidate_only']))
        calls=[]
        def reply(request):
            calls.append(request)
            return envelope(data)
        monkeypatch.setattr(httpx,'HTTPTransport',lambda **kw: httpx.MockTransport(reply))
        core=_GuiPairedReportSession(None,raw_images=[cartoon(),cartoon()],
            declarations=Declarations(processing_consent=True,transfer_consent=True,adult_confirmed=True,same_person_same_session=True,photo_source='self'),
            views=('left_oblique','left_profile'),mirrors=('unknown','unknown'),config=config(provider,model_id='DeepSeek-V4.1-Flash'),inner_c=True)
        result=core.execute_once(core.challenge)
        assert result.error_code is None
        before=deepcopy(core.project(result))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1:8770') as client:
            made=(await client.post('/api/v1/live/sessions')).json()
            path='/api/v1/live/sessions/'+made['id']; headers={'Authorization':'Bearer '+made['token']}
            live.memory._sessions[made['id']].update(state='succeeded',core=core,actual_result=result)
            try:
                context=(await client.get(path+'/qa/context',headers=headers)).json()
                body={k:context[k] for k in ('qa_version','source_request_id','qa_report_token','conversation_id')}
                body.update(expected_revision=0,question=question,focus=dict(region_code='B07',observation_id='bridge'))
                response=await client.post(path+'/qa/turns',headers=headers,json=body)
                assert response.status_code==200,response.text
                answer=response.json()
                assert answer['status']=='clarify', answer
                assert not any(c['type']=='term_knowledge' for c in answer['citations'])
                assert answer['actions'][0]['type']=='choose_clarification'
                # Choosing the actual observation is a new, explicit request.
                body.update(expected_revision=answer['revision'],question='',choice_id=answer['actions'][0]['choice_id'])
                body.pop('focus')
                chosen=(await client.post(path+'/qa/turns',headers=headers,json=body)).json()
                if chosen['intent']=='evidence':
                    assert chosen['status']=='answered',chosen
                else:
                    # The public snapshot does not carry the private vocabulary;
                    # synthetic demo explanations never apply to provider reports.
                    assert chosen['status']=='unavailable',chosen
                    assert not any(c['type']=='term_knowledge' for c in chosen['citations'])
                assert core.project(result)==before
                assert len(calls)==1
                assert answer['remote_api_called'] is False
            finally:
                await client.delete(path,headers=headers)
    asyncio.run(run())
