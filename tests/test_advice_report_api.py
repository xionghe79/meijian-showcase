import asyncio

import httpx

from meijian_v2 import local_live_api as live
from meijian_v2.main import app
from test_advice_report import report


class Core:
    closed = False
    def __init__(self):
        self.result = object()
        self.report = report()
    def project(self, result):
        if self.closed or result is not self.result:
            raise ValueError('forbidden')
        return self.report
    def close(self):
        self.closed = True


def test_report_http_binding_revision_and_clear(tmp_path, monkeypatch):
    from meijian_v2 import advice_report as advice
    from test_advice_editorial_review import editorial_snapshot, bind_review
    from test_advice_knowledge import write_release
    pack = editorial_snapshot('general_factor_education', 'general_factor')
    pack['entries'][0].update(required_conditions=['view:front'], exclusions=['none_declared'])
    bind_review(pack['entries'][0])
    write_release(tmp_path, pack)
    monkeypatch.setitem(advice.RELEASES, 'synthetic', {'general_factor_education': tmp_path})
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8770') as c:
            created = (await c.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + created['id']
            headers = {'Authorization': 'Bearer '+created['token']}
            value = live.memory._sessions[created['id']]
            core = Core()
            value.update(state='succeeded', core=core, actual_result=core.result)
            try:
                q = (await c.get(path+'/advice/questions', headers=headers)).json()
                body = {k:q[k] for k in ('source_request_id','source_report_token','question_version','consent_version','context_id','context_revision')}
                body['knowledge_release'] = 'synthetic'
                assert (await c.get(path+'/advice/report', headers=headers)).status_code == 409
                response = await c.post(path+'/advice/report', headers=headers, json=body)
                assert response.status_code == 200, response.text
                data = response.json()
                assert data['status'] == 'partial'
                assert response.headers['cache-control'] == 'no-store'
                again = (await c.post(path+'/advice/report', headers=headers, json=body)).json()
                assert again['advice_report_id'] == data['advice_report_id']
                assert data['sections'][1]['claims']
                import json
                pack['release_version'] = 'synthetic-v2'
                write_release(tmp_path, pack)
                activation = json.loads((tmp_path/'activation.json').read_text())
                activation['release_version'] = 'synthetic-v2'
                (tmp_path/'activation.json').write_text(json.dumps(activation))
                assert (await c.get(path+'/advice/report', headers=headers)).status_code == 409
                upgraded = (await c.post(path+'/advice/report', headers=headers, json=body)).json()
                assert upgraded['knowledge_versions']['general_factor_education'] == 'synthetic-v2'
                assert upgraded['advice_report_id'] != data['advice_report_id']
                (tmp_path/'activation.json').unlink()
                assert (await c.get(path+'/advice/report', headers=headers)).status_code == 409
                refreshed = (await c.post(path+'/advice/report', headers=headers, json=body)).json()
                assert refreshed['advice_report_id'] != data['advice_report_id']
                assert refreshed['sections'][1]['claims'] == []
                assert (await c.get(path+'/advice/report')).status_code == 403
                assert (await c.post(path+'/advice/report', headers=headers, json=dict(body, professional_review=True))).status_code == 422
                update = {k:q[k] for k in ('source_request_id','source_report_token','question_version','consent_version')}
                update.update(expected_context_revision=0, personal_information_consent=False, answers=[])
                assert (await c.put(path+'/advice/context', headers=headers, json=update)).status_code == 200
                assert (await c.get(path+'/advice/report', headers=headers)).status_code == 409
                assert (await c.post(path+'/advice/report', headers=headers, json=body)).status_code == 409
                body['context_revision'] = 1
                assert (await c.post(path+'/advice/report', headers=headers, json=body)).status_code == 200
                from test_face_pilot import cartoon
                assert (await c.put(path+'/photos/0', headers=headers, content=cartoon())).status_code == 200
                assert 'advice_report_binding' not in value
                assert (await c.get(path+'/advice/report', headers=headers)).status_code == 409
            finally:
                await c.delete(path, headers=headers)
            assert (await c.get(path+'/advice/report', headers=headers)).status_code == 404
    asyncio.run(run())
