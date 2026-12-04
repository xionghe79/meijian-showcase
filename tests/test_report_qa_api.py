import asyncio
from dataclasses import replace
from meijian_v2.structured_report import StructuredReport, ReportRegion
import httpx
from meijian_v2 import local_live_api as live
from meijian_v2.main import app
from test_advice_report_api import Core


def test_qa_non_target_binding_strict_and_lifecycle():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1:8770') as c:
            made=(await c.post('/api/v1/live/sessions')).json()
            path='/api/v1/live/sessions/'+made['id']
            headers={'Authorization':'Bearer '+made['token']}
            value=live.memory._sessions[made['id']]
            core=Core()
            region=ReportRegion('B07','鼻梁','assessable','no_candidate_returned','未返回候选不等于正常。')
            core.report=StructuredReport('partial','合成', (region,), '合成', 'synthetic',None,False)
            value.update(state='succeeded',core=core,actual_result=core.result)
            try:
                response=await c.get(path+'/qa/context',headers=headers)
                assert response.status_code==200, response.text
                context=response.json()
                body={k:context[k] for k in ('qa_version','source_request_id','qa_report_token','conversation_id')}
                body.update(expected_revision=0,question='鼻梁这次怎么看',focus={'region_code':'B07'})
                turn=await c.post(path+'/qa/turns',headers=headers,json=body)
                assert turn.status_code==200,turn.text
                assert turn.json()['intent']=='region_observation'
                assert turn.json()['citations'][0]['type']=='report_region_status'
                assert turn.json()['remote_api_called'] is False
                assert (await c.post(path+'/qa/turns',headers=headers,json=body)).status_code==409
                body['expected_revision']=1
                assert (await c.post(path+'/qa/turns',headers=headers,json=dict(body,model='x'))).status_code==422
                assert (await c.post(path+'/qa/turns',headers=headers,content=b'x'*8193)).status_code==413
                assert (await c.post(path+'/qa/turns',headers=headers,json=dict(body,question='a'*301))).status_code==422
                cleared=(await c.delete(path+'/qa/context',headers=headers)).json()
                assert cleared['conversation_id']!=context['conversation_id']
                assert cleared['revision']==0
                assert (await c.post(path+'/qa/turns',headers=headers,json=body)).status_code==409
                assert response.headers['cache-control']=='no-store'
            finally:
                await c.delete(path,headers=headers)
    asyncio.run(run())
