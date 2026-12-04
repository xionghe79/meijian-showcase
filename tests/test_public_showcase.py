"""Public snapshot acceptance: synthetic data, actual APIs, no external calls."""
import asyncio
from pathlib import Path

import httpx
import pytest

from meijian_v2.main import app


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    from meijian_v2 import vision_provider
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **k: pytest.fail('External network forbidden'))
    monkeypatch.setattr(vision_provider, 'load_local_config', lambda: pytest.fail('Local credentials forbidden'))


def test_original_public_demo_package_is_present_and_loads():
    from meijian_v2 import knowledge_retrieval as knowledge
    assert (knowledge.KNOWLEDGE_ROOT / 'local-policy.json').exists(), 'Original public demo package missing'
    version, mapping, entries, sources, explanations = knowledge._load(None, 'meijian.vision.v28')
    assert version == '2026-12-04-public-demo-v1'
    assert mapping['mappings'] and entries and sources and explanations
    assert all('B1-' not in e['knowledge_id'] for e in entries.values())


def test_public_demo_uses_existing_report_qa_evidence_and_background():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8870') as client:
            response = await client.post('/api/v1/live/demo-sessions')
            assert response.status_code == 200, response.text
            made = response.json()
            path = '/api/v1/live/sessions/' + made['id']
            headers = {'Authorization': 'Bearer ' + made['token']}
            try:
                report = (await client.get(path + '/report', headers=headers)).json()
                assert report['source'] == 'synthetic_demo'
                assert report['report']['remote_api_called'] is False
                assert (await client.put(path+'/photos/0',headers=headers,content=b'not accepted')).status_code == 403
                preparation=dict(views=['front','left_profile'],mirrors=['unknown','unknown'],
                    declarations=dict(processing_consent=True,transfer_consent=True,adult_confirmed=True,
                        same_person_same_session=True,photo_source='self'))
                assert (await client.post(path+'/prepare',headers=headers,json=preparation)).status_code == 403
                assert (await client.post(path+'/execute',headers=headers,json=dict(revision=0,challenge='forbidden',confirmed=True))).status_code == 403
                explanation = (await client.get(path + '/explanations?observation_id=demo-bridge', headers=headers)).json()
                assert explanation['status'] == 'matched', explanation
                ctx = (await client.get(path + '/qa/context', headers=headers)).json()
                body = {k:ctx[k] for k in ('qa_version', 'source_request_id', 'qa_report_token', 'conversation_id')}
                body.update(expected_revision=0, question='鼻梁凸形是什么意思')
                answer = (await client.post(path + '/qa/turns', headers=headers, json=body)).json()
                assert answer['status'] == 'answered', answer
                assert answer['remote_api_called'] is False
                image = await client.get(path + '/evidence?region_code=B07&observation_id=demo-bridge&photo_id=P02', headers=headers)
                assert image.status_code == 200 and image.content.startswith(b'\x89PNG')
                denied = await client.get(path + '/evidence?region_code=B07&observation_id=demo-bridge&photo_id=P01', headers=headers)
                assert denied.status_code == 403
                q = (await client.get(path + '/advice/questions', headers=headers)).json()
                binding = {k:q[k] for k in ('source_request_id','source_report_token','question_version','consent_version')}
                update = dict(binding, expected_context_revision=q['context_revision'], personal_information_consent=True,
                    answers=[dict(question_id=k,status='reported_negative' if k=='symptoms' else 'reported_positive',value=v)
                    for k,v in [('goal','basic_care'),('preference','simple_routine'),('symptoms','none')]])
                assert (await client.put(path+'/advice/context', headers=headers, json=update)).status_code == 200
                q = (await client.get(path+'/advice/questions', headers=headers)).json()
                payload = {k:q[k] for k in ('source_request_id','source_report_token','question_version','consent_version','context_id','context_revision','knowledge_release')}
                advice = (await client.post(path+'/advice/report', headers=headers, json=payload)).json()
                assert advice['sections'][2]['claims'], advice
                assert all('合成演示' in c['text'] for c in advice['sections'][2]['claims'])
                assert (await client.get(path+'/report')).status_code == 403
            finally:
                await client.delete(path, headers=headers)
            assert (await client.get(path+'/report',headers=headers)).status_code == 404
    asyncio.run(run())


def test_demo_creation_rejects_cross_site_and_input():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8870') as client:
            assert (await client.post('/api/v1/live/demo-sessions', headers={'Origin':'https://other.example'})).status_code == 403
            assert (await client.post('/api/v1/live/demo-sessions', json={'photo':'forbidden'})).status_code == 422
    asyncio.run(run())


def test_no_restricted_source_or_history_in_snapshot():
    root = Path(__file__).resolve().parents[1]
    assert not (root/'knowledge/drafts').exists()
    assert not (root/'docs/source-materials').exists()
    assert not (root/'experiments/keyword_bm25_v1').exists()
    assert not list(root.rglob('*.docx'))
    assert not (root/'.env').exists()


def test_demo_knowledge_never_labels_a_real_report_as_synthetic():
    from meijian_v2.public_demo import DemoCore
    from meijian_v2.knowledge_retrieval import _retrieve
    from meijian_v2.advice_context import bound_context
    from meijian_v2.advice_report import build_report, ACTIVE_RELEASE
    core=DemoCore()
    report=core.project(core.result)
    explanation=_retrieve(report,'meijian.vision.v28','demo-bridge')
    assert explanation['status']=='unavailable', 'Synthetic terms must require a trusted demo gate'
    context=bound_context({'actual_result':core.result},report)
    advice=build_report(report,context,ACTIVE_RELEASE)
    assert advice['sections'][1]['claims']==[], 'No demo factors outside a demo session'
    assert advice['sections'][2]['claims']==[]


def test_public_package_still_rejects_changed_source_bytes(tmp_path, monkeypatch):
    import shutil
    from meijian_v2 import knowledge_retrieval as knowledge
    source=knowledge.PROJECT_ROOT
    shutil.copytree(source/'knowledge',tmp_path/'knowledge')
    for name in (*knowledge.COMPATIBILITY_FILES,'docs/vision-contract-v1.md'):
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,target)
    monkeypatch.setattr(knowledge,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(knowledge,'KNOWLEDGE_ROOT',tmp_path/'knowledge')
    knowledge._load(None,'meijian.vision.v28')
    p=tmp_path/'src/meijian_v2/strict_report.py'
    p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='version_mismatch'):
        knowledge._load(None,'meijian.vision.v28')


@pytest.mark.parametrize('field,value', [('url','project://../../private'),('evidence_type','clinical_source'),('permission_status','pending')])
def test_demo_permission_cannot_authorize_arbitrary_sources(tmp_path, field, value):
    import hashlib
    import json
    import shutil
    from meijian_v2 import advice_knowledge as knowledge
    source=Path(__file__).resolve().parents[1]/'knowledge/advice-releases/2026-12-04-public-demo-v1/general_factor_education'
    shutil.copytree(source,tmp_path/'pack');root=tmp_path/'pack'
    package=json.loads((root/'snapshot.json').read_text(encoding='utf-8'))
    entry=package['entries'][0];entry['source'][field]=value
    content={k:v for k,v in entry.items() if k!='review'}
    entry['review']['content_sha256']=hashlib.sha256(json.dumps(content,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    raw=json.dumps(package,ensure_ascii=False).encode();(root/'snapshot.json').write_bytes(raw)
    activation=json.loads((root/'activation.json').read_text())
    activation['snapshot_sha256']=hashlib.sha256(raw).hexdigest()
    (root/'activation.json').write_text(json.dumps(activation))
    with pytest.raises(knowledge.AdviceKnowledgeError):
        knowledge.load_advice_knowledge(root,purpose='general_factor_education',target=knowledge.TARGET,
            population='adult',jurisdiction='CN',conditions={'view:front'})
