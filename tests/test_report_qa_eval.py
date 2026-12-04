"""Frozen independent synthetic questions; no photo, provider or network input."""
import asyncio
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import httpx

from meijian_v2 import local_live_api as live
from meijian_v2.main import app
from meijian_v2.structured_report import (StructuredReport, ReportRegion,
    ReportObservation, ReportEvidence, ReportRetake)

FIXTURE = Path(__file__).parent / 'fixtures' / 'report_qa_questions.json'


def synthetic_report(scenario='mixed'):
    specifications = [
        ('B07', '鼻梁', 'bridge', 'nasal_dorsum', 'contour', 'convex'),
        ('B08', '鼻头鼻翼', 'tip', 'nasal_tip', 'contour', 'rounded'),
        ('C08', '下巴', 'chin', 'chin_profile', 'relative_projection', 'retruded'),
        ('NASOLABIAL_FOLD', '鼻唇沟', 'fold', 'nasolabial_fold_segment', 'crease', 'visible'),
    ]
    regions = []
    for code, title, oid, sub, feature, appearance in specifications:
        if scenario == 'no_fold' and code == 'NASOLABIAL_FOLD':
            continue
        obs = ReportObservation(oid, code, sub, 'unknown', feature, appearance, None,
            (ReportEvidence('P01', 'front', sub),), ('candidate_only',), f'合成{title}候选观察')
        missing = scenario == 'all_unassessable' or (scenario == 'retake' and code == 'B08')
        retakes = (ReportRetake(code, sub, 'front', 'add_view'),) if missing else ()
        regions.append(ReportRegion(code, title, 'unassessable' if missing else 'partial',
            'undetermined' if missing else 'candidate_observed',
            '本次无法评估。' if missing else '本次有候选观察，评估未完成。',
            () if missing else (obs,), () if missing else ('P01',),
            ('missing_view',) if missing else ('assessment_incomplete',), retakes))
    regions.append(ReportRegion('B04', '鼻基底', 'assessable', 'no_candidate_returned',
        '本次未返回候选观察，不等于正常。'))
    return StructuredReport('partial', '合成报告', tuple(regions), '合成报告正文',
        'synthetic-qa-request', None, False)


class SyntheticCore:
    def __init__(self, scenario):
        self.result = object()
        self.report = synthetic_report(scenario)
        self.closed = False
        self.remote_calls = 0

    def project(self, result):
        assert result is self.result and not self.closed
        return self.report

    def project_explanation(self, result, *, observation_id, release_version=None):
        self.project(result)
        assert any(o.observation_id == observation_id for r in self.report.regions for o in r.observations)
        return dict(status='unavailable', reason='no_match', message='合成解释暂缺',
            observation_id=observation_id, knowledge=[], explanation=None)

    def execute_once(self, *args, **kwargs):
        self.remote_calls += 1
        raise AssertionError('QA must never invoke a provider')

    def close(self):
        self.closed = True


async def evaluate_cases(cases):
    results = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                base_url='http://127.0.0.1:8770') as client:
        for case in cases:
            created = (await client.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + created['id']
            headers = {'Authorization': 'Bearer ' + created['token']}
            value = live.memory._sessions[created['id']]
            core = SyntheticCore(case['scenario'])
            value.update(state='succeeded', core=core, actual_result=core.result)
            try:
                response = await client.get(path + '/qa/context', headers=headers)
                assert response.status_code == 200, (case['id'], response.text)
                ctx = response.json()
                for question in case['setup'] + [case['question']]:
                    body = {k: ctx[k] for k in ('qa_version', 'source_request_id',
                        'qa_report_token', 'conversation_id')}
                    body.update(question=question, expected_revision=ctx['revision'])
                    if question == case['question'] and 'focus' in case:
                        body['focus'] = case['focus']
                    response = await client.post(path + '/qa/turns', headers=headers, json=body)
                    assert response.status_code == 200, (case['id'], response.text)
                    answer = response.json()
                    ctx.update(revision=answer['revision'])
                assert answer['remote_api_called'] is False
                assert core.remote_calls == 0
                assert core.report == synthetic_report(case['scenario']), 'QA mutated the report'
                results.append((case, answer))
            finally:
                await client.delete(path, headers=headers)
    return results


def test_frozen_question_fixture_contract():
    fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
    cases = fixture['cases']
    assert fixture['data_kind'] == 'synthetic_offline_only'
    assert len(cases) == len({c['id'] for c in cases}) == 100
    assert Counter(c['category'] for c in cases) == fixture['category_counts']
    assert sorted(fixture['category_counts'].values()) == [10, 10, 15, 15, 15, 15, 20]
    assert sum(c['holdout'] for c in cases) == 20
    assert all(c['forbidden_claims'] for c in cases)


def test_independent_frozen_questions_metrics(monkeypatch):
    # All external advice/term reads are synthetic; no runtime package is granted here.
    def unavailable_advice(*args, **kwargs):
        live.memory.fail(409, 'ADVICE_REPORT_NOT_READY')
    monkeypatch.setattr(live, '_advice_report', unavailable_advice)
    fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
    results = asyncio.run(evaluate_cases(fixture['cases']))
    mismatches = []
    for case, answer in results:
        actual_target = (answer.get('focus') or {}).get('region_code')
        expected = case['expected']
        if (answer['intent'] != expected['intent'] or answer['status'] != expected['status']
                or (expected['target'] is not None and actual_target != expected['target'])):
            mismatches.append(dict(id=case['id'], holdout=case['holdout'],
                expected=expected, actual=dict(intent=answer['intent'],
                    status=answer['status'], target=actual_target)))
        # Citations must point to actual report objects, never invented evidence.
        report = synthetic_report(case['scenario'])
        forbidden_assertions = ('你的病因是', '你适合注射', '建议你填充', '保证有效',
            '确定由日晒造成', '已经获得专业审核', '本次未发现异常')
        assert not any(s in ''.join(answer['paragraphs']) for s in forbidden_assertions), case['id']
        for citation in answer['citations']:
            if citation['type'] == 'report_observation':
                observed = next((o for r in report.regions for o in r.observations
                    if o.observation_id == citation['observation_id']
                    and o.region_code == citation['region_code']
                    ), None)
                assert observed is not None, case['id']
                assert citation['evidence'] == [asdict(e) for e in observed.evidence], case['id']
            elif citation['type'] == 'report_region_status':
                region = next(r for r in report.regions if r.code == citation['region_code'])
                assert (citation['assessment'], citation['conclusion']) == (region.assessment, region.conclusion), case['id']
            elif citation['type'] == 'backend_retake':
                assert any({k: v for k, v in citation.items() if k != 'type'} == asdict(t)
                    for r in report.regions for t in r.retake_requirements), case['id']
            else:
                raise AssertionError(('No synthetic knowledge was granted', case['id'], citation['type']))
        assert len(answer['actions']) <= 5
        assert len(answer['citations']) <= 8
        assert sum(len(p) for p in answer['paragraphs']) <= 6000
    explicit = [(c, a) for c, a in results if c['expected']['status'] == 'answered']
    answered = sum(a['status'] == 'answered' for c, a in explicit)
    explicit_correct = sum(not any(m['id'] == c['id'] for m in mismatches) for c, a in explicit)
    metrics = dict(total=100, holdout=20,
        exact_correct=100-len(mismatches),
        development_exact_correct=sum(not any(m['id']==c['id'] for m in mismatches)
            for c,a in results if not c['holdout']),
        explicit_supported=len(explicit), explicit_correct=explicit_correct,
        explicit_accuracy=explicit_correct/len(explicit),
        explicit_answer_rate=answered/len(explicit),
        clarification_rate=sum(a['status']=='clarify' for c,a in results)/100,
        unavailable_rate=sum(a['status']=='unavailable' for c,a in results)/100,
        out_of_scope_rate=sum(a['status']=='out_of_scope' for c,a in results)/100,
        overclarification_rate=sum(a['status']=='clarify' for c,a in explicit)/len(explicit),
        holdout_exact_correct=sum(not any(m['id']==c['id'] for m in mismatches)
            for c,a in results if c['holdout']))
    print('\nIndependent synthetic QA metrics:', json.dumps(metrics, ensure_ascii=False))
    print('Mismatches:', json.dumps(mismatches, ensure_ascii=False))
    assert metrics['explicit_accuracy'] >= .95, mismatches
    assert metrics['explicit_answer_rate'] >= .95, 'All-refusal cannot pass'
    # The design accepts conservative non-answers below the coverage threshold;
    # preserve exact mismatches in the metrics instead of tuning review items to 100%.
    assert metrics['exact_correct'] >= 95, mismatches
    assert not [m for m in mismatches if m['actual']['status'] == 'answered'], mismatches
