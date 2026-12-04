from dataclasses import replace
import pytest
from fastapi import HTTPException
from meijian_v2 import report_qa as qa
from meijian_v2.structured_report import StructuredReport, ReportRegion, ReportObservation, ReportEvidence


def setup():
    obs=ReportObservation('nose','B07','nasal_bridge','unknown','contour','convex',None,
        (ReportEvidence('P02','left_profile','nasal_bridge'),),('candidate_only',),'鼻梁候选凸形')
    fold=replace(obs,observation_id='fold',region_code='NASOLABIAL_FOLD',subregion='nasolabial_fold_segment',feature='crease',appearance='visible')
    regions=(ReportRegion('B07','鼻梁','partial','candidate_observed','鼻梁候选，评估未完成',(obs,),limitations=('assessment_incomplete',)),
        ReportRegion('NASOLABIAL_FOLD','鼻唇沟','partial','candidate_observed','候选折线',(fold,)))
    report=StructuredReport('partial','合成',regions,'合成','request',None,False)
    class Core:
        calls=0
        explanation={'status':'matched','release_version':'synthetic','knowledge':[dict(knowledge_id='term',revision=1,text='合成解释',citations=[])]}
        def project(self,result):
            assert result is actual
            return report
        def project_explanation(self,result,**kw):
            self.project(result)
            self.calls+=1
            return self.explanation
    actual=object();core=Core()
    value=dict(state='succeeded',core=core,actual_result=actual)
    def advice(value):
        raise ValueError('not ready')
    return value,advice


def ask(value,reader,question,**extra):
    context=qa.context(value,reader)
    body={k:context[k] for k in ('qa_version','source_request_id','qa_report_token','conversation_id')}
    body.update(expected_revision=context['revision'],question=question,**extra)
    return qa.turn(value,qa.TurnInput.model_validate(body),reader)


def test_focus_followup_clear_and_safety_priority():
    value,reader=setup()
    first=ask(value,reader,'鼻梁这次怎么看')
    assert first['focus']['observation_id']=='nose'
    assert ask(value,reader,'那依据呢')['actions'][0]['photo_id']=='P02'
    assert ask(value,reader,'不要建议，只看依据')['intent']=='evidence'
    assert ask(value,reader,'解释该打几毫升')['status']=='out_of_scope'
    assert ask(value,reader,'这个呢',focus=None)['status']=='clarify'
    assert ask(value,reader,'鼻梁怎么看',focus={'region_code':'NASOLABIAL_FOLD'})['status']=='clarify'
    assert ask(value,reader,'整体情况')['focus'] is None
    assert ask(value,reader,'那依据呢')['status']=='clarify'


def test_health_restriction_survives_chat_clear_until_new_background():
    value,reader=setup()
    value['advice_context']=dict(context_id='context',context_revision=2)
    result=ask(value,reader,'鼻唇沟突然肿痛怎么办')
    assert result['personal_advice_requires_refresh'] is True
    assert qa.context(value,reader,clear=True)['personal_advice_requires_refresh'] is True
    assert ask(value,reader,'鼻唇沟我先做什么')['personal_advice_requires_refresh'] is True
    assert '肿痛' not in repr(value)
    value['advice_context']['context_revision']=3
    assert qa.context(value,reader)['personal_advice_requires_refresh'] is False


def test_term_gate_dependency_recheck_and_twenty_turn_limit():
    value,reader=setup()
    answer=ask(value,reader,'鼻梁凸形是什么意思')
    assert answer['intent']=='term_explanation'
    before=qa.context(value,reader)
    value['core'].explanation=dict(status='unavailable',reason='withdrawn')
    after=qa.context(value,reader)
    assert after['conversation_id']!=before['conversation_id']
    assert after['context_reset'] is True
    for _ in range(20):
        ask(value,reader,'整体情况')
    with pytest.raises(HTTPException) as error:
        ask(value,reader,'整体情况')
    assert error.value.detail=='QA_LIMIT_REACHED'


def test_limited_knowledge_no_model_fallback_and_no_fake_retake():
    value,reader=setup()
    value['core'].explanation=dict(status='unavailable',reason='reference_evidence_unavailable')
    answer=ask(value,reader,'鼻梁解释一下')
    assert answer['status']=='unavailable'
    assert value['core'].calls>0
    retake=ask(value,reader,'为什么没看完整，要补拍吗')
    assert retake['intent']=='limitation_retake'
    assert all(c['type']!='backend_retake' for c in retake['citations'])
    assert '没有据此生成补拍' in ''.join(retake['paragraphs'])

@pytest.mark.parametrize('question,expected',[
    ('鼻梁本次结果怎样','region_observation'),('鼻梁本次是什么状态','region_observation'),
    ('鼻背观察是什么','region_observation'),('鼻根有哪些候选','region_observation'),
    ('鼻梁有什么发现','region_observation'),('鼻梁的证据是什么','evidence'),
    ('鼻梁看不清怎么办','limitation_retake'),('不需要护理建议，只看鼻梁依据','evidence'),
    ('概括一下这份报告','report_summary'),('报告小结是什么','report_summary'),
    ('鼻根观察怎么理解','term_explanation'),('鼻梁要重拍吗','limitation_retake'),
    ('下巴是不是畸形','scope_boundary'),('给鼻头打针的操作层次','scope_boundary')])
def test_intent_semantic_priority(question,expected):
    value,reader=setup()
    assert ask(value,reader,question)['intent']==expected


def test_invalid_choice_and_observation_limit_do_not_advance_revision():
    value,reader=setup()
    ask(value,reader,'这个呢')
    state=value['qa_state']
    previous_revision=state['revision']
    with pytest.raises(HTTPException) as error:
        ask(value,reader,'',choice_id='forged-choice')
    assert error.value.detail=='QA_CONTEXT_STALE'
    assert state['revision']==previous_revision
    state['observation_ids']={f'other-{i}' for i in range(20)}
    with pytest.raises(HTTPException) as error:
        ask(value,reader,'鼻梁依据是什么')
    assert error.value.detail=='QA_LIMIT_REACHED'
    assert state['revision']==previous_revision


def test_health_questions_creation_alone_cannot_clear_guard():
    value,reader=setup()
    ask(value,reader,'鼻唇沟突然变化怎么办')
    value['advice_context']=dict(context_id='just-created',context_revision=0)
    assert qa.context(value,reader)['personal_advice_requires_refresh']
    value['advice_context']['context_revision']=1
    assert not qa.context(value,reader)['personal_advice_requires_refresh']


def test_dependency_raw_policy_change_invalidates_same_explanation(tmp_path,monkeypatch):
    from meijian_v2 import knowledge_retrieval as knowledge
    monkeypatch.setattr(knowledge,'KNOWLEDGE_ROOT',tmp_path)
    policy=tmp_path/'local-policy.json'
    policy.write_text('{"active_release":"synthetic"}')
    value,reader=setup()
    ask(value,reader,'鼻梁凸形是什么意思')
    before=qa.context(value,reader)
    policy.write_text('{"active_release":"synthetic", "changed":true}')
    after=qa.context(value,reader)
    assert before['conversation_id']!=after['conversation_id']
    assert after['context_reset']
