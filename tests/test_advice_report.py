from types import SimpleNamespace as NS
from copy import deepcopy

import pytest

from meijian_v2.advice_context import TARGET, bound_context


def report():
    evidence = NS(photo_id='P01', view='front', subregion=TARGET[1])
    observation = NS(region_code=TARGET[0], subregion=TARGET[1], feature=TARGET[2], appearance=TARGET[3],
        observation_id='fold', text='合成候选折线', uncertainty_codes=('candidate_only',), evidence=(evidence,))
    return NS(request_id='request', error_code=None, status='partial', notice='合成报告',
        regions=(NS(code=TARGET[0], limitations=('assessment_incomplete',), observations=(observation,)),))


def context():
    return bound_context({'actual_result': object()}, report())


def test_missing_knowledge_keeps_observation_and_limitations():
    from meijian_v2.advice_report import build_report
    original = report()
    result = build_report(original, context(), 'unpublished')
    assert result['status'] == 'partial'
    assert result['sections'][0]['claims'][0]['observation_ids'] == ['fold']
    assert result['sections'][1]['claims'] == []
    assert 'assessment_incomplete' in result['limitations']
    assert result['missing_information']
    assert original.regions[0].observations[0].text == '合成候选折线'


def test_no_observation_is_not_normal():
    from meijian_v2.advice_report import build_report
    original = report()
    original.regions[0].observations = ()
    result = build_report(original, context(), 'unpublished')
    assert result['status'] == 'unavailable'
    assert result['sections'][0]['claims'] == []


def test_personalization_uses_actual_answers_and_permission_is_rechecked(tmp_path, monkeypatch):
    from meijian_v2 import advice_report as advice
    from test_advice_editorial_review import editorial_snapshot, bind_review
    from test_advice_knowledge import write_release
    folder = tmp_path/'care'
    folder.mkdir()
    pack = editorial_snapshot('nonclinical_personalization', 'basic_care')
    entry = pack['entries'][0]
    entry['required_conditions'] = ['view:front']
    entry['exclusions'] = ['none_declared']
    bind_review(entry)
    write_release(folder, pack)
    monkeypatch.setitem(advice.RELEASES, 'synthetic', {'nonclinical_personalization': folder})
    ctx = context()
    ctx.update(personal_information_consent=True, answers=[
        dict(question_id=k, status='reported_positive', value=v, answer_id=k)
        for k,v in [('goal','basic_care'), ('preference','simple_routine')]])
    ctx['answers'].append(dict(question_id='symptoms', status='reported_negative', value='none', answer_id='symptoms'))
    before = deepcopy(ctx)
    result = advice.build_report(report(), ctx, 'synthetic')
    suggestions = result['sections'][2]['claims']
    assert len(suggestions) == 1
    assert suggestions[0]['answer_ids'] == ['goal', 'preference', 'symptoms']
    assert suggestions[0]['knowledge_refs'][0]['review_level'] == 'ai_editorial'
    assert suggestions[0]['why_for_you']
    assert suggestions[0]['why_for_you'] in result['full_text']
    monkeypatch.setitem(advice.RELEASES['synthetic'], 'conflicts', ['synthetic-only'])
    conflicted = advice.build_report(report(), ctx, 'synthetic')
    assert conflicted['sections'][2]['claims'] == []
    assert 'knowledge_conflict:synthetic-only' in conflicted['missing_information']
    assert conflicted['sections'][3]['paragraph']
    monkeypatch.delitem(advice.RELEASES['synthetic'], 'conflicts')
    ctx['answers'][1]['value'] = 'observation_only'
    assert advice.build_report(report(), ctx, 'synthetic')['sections'][2]['claims'] == []
    ctx = before
    (folder/'activation.json').unlink()
    assert advice.build_report(report(), ctx, 'synthetic')['sections'][2]['claims'] == []


@pytest.mark.parametrize('status', ['unknown', 'declined', 'not_asked'])
def test_missing_symptoms_does_not_count_as_negative(status):
    from meijian_v2.advice_report import build_report
    ctx = context()
    ctx.update(personal_information_consent=True, answers=[dict(question_id='symptoms', status=status,
        value=None, answer_id='s')])
    result = build_report(report(), ctx, 'unpublished')
    assert 'symptoms_not_confirmed' in result['missing_information']


def test_explicit_self_report_is_not_personal_causation():
    from meijian_v2.advice_report import build_report
    ctx = context()
    ctx.update(personal_information_consent=True, answers=[dict(question_id='changes',
        status='reported_positive', value='expression_related', answer_id='changes')])
    result = build_report(report(), ctx, 'unpublished')
    claim = result['sections'][1]['claims'][0]
    assert claim['claim_type'] == 'user_reported_factor' and claim['source'] == 'user_report'
    assert claim['attribution'] == 'unknown' and claim['answer_ids'] == ['changes']


@pytest.mark.parametrize('goal', ['understand', 'record_changes', 'consultation_preparation'])
def test_information_matches_explicit_goal(tmp_path, monkeypatch, goal):
    from meijian_v2 import advice_report as advice
    from test_advice_editorial_review import editorial_snapshot, bind_review
    from test_advice_knowledge import write_release
    pack = editorial_snapshot('nonclinical_personalization', 'information_rule')
    entry = pack['entries'][0]
    entry.update(required_conditions=[f'answer:goal:reported_positive:{goal}'], exclusions=['none_declared'])
    bind_review(entry)
    write_release(tmp_path, pack)
    monkeypatch.setitem(advice.RELEASES, 'synthetic', {'nonclinical_personalization': tmp_path})
    ctx = context()
    ctx.update(personal_information_consent=True, answers=[
        dict(question_id='goal', status='reported_positive', value=goal, answer_id='g'),
        dict(question_id='preference', status='reported_positive', value='simple_routine', answer_id='p'),
        dict(question_id='symptoms', status='reported_negative', value='none', answer_id='s')])
    assert advice.build_report(report(), ctx, 'synthetic')['sections'][2]['claims'][0]['goal'] == goal
    ctx['answers'][0]['value'] = 'basic_care'
    assert advice.build_report(report(), ctx, 'synthetic')['sections'][2]['claims'] == []


def test_general_conditions_trace_answer_without_diagnosis(tmp_path, monkeypatch):
    from meijian_v2 import advice_report as advice
    from test_advice_editorial_review import editorial_snapshot, bind_review
    from test_advice_knowledge import write_release
    pack = editorial_snapshot('general_factor_education', 'general_factor')
    entry = pack['entries'][0]
    entry.update(required_conditions=['answer:changes:reported_positive:recent_change'], exclusions=['none_declared'])
    bind_review(entry)
    write_release(tmp_path, pack)
    monkeypatch.setitem(advice.RELEASES, 'synthetic', {'general_factor_education': tmp_path})
    ctx = context()
    ctx.update(personal_information_consent=True, answers=[dict(question_id='changes',
        status='reported_positive', value='recent_change', answer_id='actual-answer')])
    claims = advice.build_report(report(), ctx, 'synthetic')['sections'][1]['claims']
    claim = next(c for c in claims if c['claim_type'] == 'general_factor')
    assert claim['answer_ids'] == ['actual-answer']
    assert claim['attribution'] == 'general_only'


@pytest.mark.parametrize('status,value', [('unknown', None), ('declined', None), ('not_asked', None),
    ('reported_positive', 'discomfort'), ('reported_positive', 'sudden_change'), ('reported_positive', 'after_procedure')])
def test_nonnegative_symptoms_block_even_approved_care(tmp_path, monkeypatch, status, value):
    from meijian_v2 import advice_report as advice
    from test_advice_editorial_review import editorial_snapshot, bind_review
    from test_advice_knowledge import write_release
    pack = editorial_snapshot('nonclinical_personalization', 'basic_care')
    pack['entries'][0].update(required_conditions=['view:front'], exclusions=['none_declared'])
    bind_review(pack['entries'][0])
    write_release(tmp_path, pack)
    monkeypatch.setitem(advice.RELEASES, 'synthetic', {'nonclinical_personalization': tmp_path})
    ctx = context()
    ctx.update(personal_information_consent=True, answers=[
        dict(question_id='goal', status='reported_positive', value='basic_care', answer_id='g'),
        dict(question_id='preference', status='reported_positive', value='simple_routine', answer_id='p'),
        dict(question_id='symptoms', status=status, value=value, answer_id='s')])
    assert advice.build_report(report(), ctx, 'synthetic')['sections'][2]['claims'] == []
