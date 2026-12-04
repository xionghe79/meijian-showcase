"""Phase A deterministic prose from published observations and local knowledge only."""
import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .advice_context import TARGET
from .advice_knowledge import AdviceKnowledgeError, load_advice_knowledge, _read

VERSION = 'meijian.advice.report.v1'
# Backend-only selection and paths; public clients never select a filesystem location.
ACTIVE_RELEASE = '2026-12-04-public-demo-v1'
_RELEASE_ROOT = Path(__file__).resolve().parents[2] / 'knowledge' / 'advice-releases' / ACTIVE_RELEASE
RELEASES = {ACTIVE_RELEASE: {purpose: _RELEASE_ROOT / purpose
    for purpose in ('general_factor_education', 'nonclinical_personalization')}}


class ReportInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    source_request_id: str = Field(min_length=1, max_length=64)
    source_report_token: str = Field(min_length=1, max_length=64)
    question_version: str = Field(min_length=1, max_length=64)
    consent_version: str = Field(min_length=1, max_length=64)
    context_id: str = Field(min_length=1, max_length=64)
    context_revision: StrictInt = Field(ge=0)
    knowledge_release: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def build_report(report, context, release, *, allow_demo=False):
    observations = [o for region in report.regions for o in region.observations
                    if (o.region_code, o.subregion, o.feature, o.appearance) == TARGET]
    limitations = sorted({code for region in report.regions if region.code == TARGET[0] for code in region.limitations})
    sections = [dict(title=title, claims=[]) for title in (
        '本次观察', '可能的相关因素', '结合你的目标可以做什么', '仍需确认什么')]
    gaps = []
    for o in observations:
        sections[0]['claims'].append(dict(claim_type='visible_observation', text='本次记录的候选观察：' + o.text,
            observation_ids=[o.observation_id], evidence=[dict(photo_id=e.photo_id, view=e.view,
            subregion=e.subregion) for e in o.evidence], uncertainty_codes=list(o.uncertainty_codes),
            knowledge_refs=[], answer_ids=[]))
    answers = {a['question_id']: a for a in context['answers']} if context['personal_information_consent'] else {}
    known = {k: a for k,a in answers.items() if a['status'] in {'reported_positive', 'reported_negative'}}
    reported_labels = {'changes': {'recent_change': '最近注意到变化', 'longstanding': '已存在较长时间',
        'expression_related': '随表情变化', 'none': '未注意到变化'}, 'care_habits': {
        'sun_protection': '有防晒习惯', 'moisturizing': '有保湿习惯', 'both': '有防晒和保湿习惯', 'none': '未进行这些护理'}}
    for key, labels in reported_labels.items():
        if key in known:
            a = known[key]
            sections[1]['claims'].append(dict(claim_type='user_reported_factor',
                text='你自述：' + labels[a['value']] + '。这不是照片事实，也不能确定折线的原因。',
                observation_ids=[o.observation_id for o in observations], knowledge_refs=[],
                answer_ids=[a['answer_id']], attribution='unknown', source='user_report'))
    symptoms_clear = known.get('symptoms', {}).get('value') == 'none'
    if not symptoms_clear:
        gaps.append('symptoms_not_confirmed')
    goal = known.get('goal')
    preference = known.get('preference')
    facts = {f'view:{e.view}' for o in observations for e in o.evidence}
    facts.update(f"answer:{k}:{a['status']}:{a['value']}" for k,a in known.items())
    selected_knowledge = []
    release_versions = {}
    for purpose in ('general_factor_education', 'nonclinical_personalization'):
        try:
            root = RELEASES.get(release, {}).get(purpose)
            if root is None:
                raise AdviceKnowledgeError('ADVICE_KNOWLEDGE_UNAVAILABLE')
            activation = _read(root, 'activation.json')
            entries = load_advice_knowledge(root, purpose=purpose, target=TARGET,
                population='adult', jurisdiction='CN', conditions=facts)
            if not allow_demo and any(e['source']['permission_status']=='original_public_demo_content' for e in entries):
                raise AdviceKnowledgeError('ADVICE_KNOWLEDGE_UNAVAILABLE')
            if activation != _read(root, 'activation.json'):
                raise AdviceKnowledgeError('ADVICE_KNOWLEDGE_UNAVAILABLE')
            release_versions[purpose] = json.loads(activation)['release_version']
            selected_knowledge.append(hashlib.sha256(activation).hexdigest())
        except (AdviceKnowledgeError, OSError, ValueError, KeyError):
            gaps.append('knowledge_unavailable:' + purpose)
            continue
        selected_knowledge.extend(entries)
        for entry in entries:
            if entry['knowledge_id'] in RELEASES[release].get('conflicts', ()):
                gaps.append('knowledge_conflict:' + entry['knowledge_id'])
                continue
            # Free-text exclusions cannot be interpreted as deterministic approval.
            if entry['exclusions'] != ['none_declared']:
                gaps.append('exclusions_not_supported:' + entry['knowledge_id'])
                continue
            if not observations:
                continue
            refs = [dict(knowledge_id=entry['knowledge_id'], revision=entry['revision'],
                source_id=entry['source']['source_id'], source_locator=entry['source']['locator'],
                source_version=entry['source']['version'], source_url=entry['source']['url'],
                release_version=release_versions[purpose],
                review_level=entry['review']['review_level'], review_record=entry['review']['review_record'])]
            claim = dict(claim_type='general_factor', text=entry['text'],
                observation_ids=[o.observation_id for o in observations], knowledge_refs=refs,
                answer_ids=[], matched_conditions=entry['required_conditions'], missing_conditions=[],
                limitations=entry['limitations'], attribution='general_only')
            claim['answer_ids'] = [a['answer_id'] for k,a in known.items() if any(
                c.startswith('answer:' + k + ':') for c in entry['required_conditions'])]
            if purpose == 'general_factor_education':
                sections[1]['claims'].append(claim)
                continue
            if not goal or not preference:
                gaps.append('goal_or_preference_missing')
                continue
            if preference['value'] == 'observation_only':
                continue
            if not symptoms_clear:
                gaps.append('personalization_requires_context')
                continue
            kind = entry['knowledge_type']
            if kind == 'basic_care' and goal['value'] != 'basic_care':
                continue
            if kind == 'consultation_preparation' and goal['value'] != 'consultation_preparation':
                continue
            if kind == 'information_rule' and goal['value'] in {'understand', 'record_changes'} and not any(
                c == f"answer:goal:reported_positive:{goal['value']}" for c in entry['required_conditions']):
                gaps.append('goal_specific_knowledge_missing')
                continue
            basis = [goal, preference, known['symptoms']]
            basis.extend(a for k,a in known.items() if any(
                c.startswith('answer:' + k + ':') for c in entry['required_conditions']) and a not in basis)
            goal_text = {'basic_care': '基础护理', 'consultation_preparation': '咨询准备',
                'understand': '了解本次观察', 'record_changes': '记录变化'}[goal['value']]
            preference_text = {'simple_routine': '简化日常护理', 'consultation_preparation': '了解咨询准备'}[preference['value']]
            claim.update(claim_type='self_care_suggestion' if kind == 'basic_care' else 'consultation_direction',
                action=entry['text'],
                goal=goal['value'], why_for_you=f'你选择了{goal_text}，偏好{preference_text}。此项只依据你的回答组织，不判断个人病因或医疗适用性。',
                answer_ids=[a['answer_id'] for a in basis], basis_ids=[a['answer_id'] for a in basis],
                required_information=entry['required_conditions'], review_requirement='editorial',
                review_status=entry['review']['review_level'], alternatives=['可选择暂不处理或仅记录变化。'])
            sections[2]['claims'].append(claim)
    # Stable ordering changes only from explicit goals/conditions, never visual observations.
    sections[2]['claims'].sort(key=lambda c: (c['goal'], c['knowledge_refs'][0]['knowledge_id']))
    messages = []
    if 'knowledge_unavailable:general_factor_education' in gaps:
        messages.append('一般因素知识暂缺，尚不能补充有来源支持的一般因素。')
    if 'knowledge_unavailable:nonclinical_personalization' in gaps:
        messages.append('本次尚无满足适用条件的建议知识，原观察和已展示的一般因素保持不变。')
    if not goal or not preference:
        gaps.append('goal_or_preference_missing')
        messages.append('可选择补充关注目标与偏好，也可以跳过；原观察保持不变。')
    if not symptoms_clear:
        messages.append('相关不适或变化情况尚未排除，暂不组织美容改善建议；未知与拒答不代表没有症状。')
    if any(g.startswith(('exclusions_not_supported', 'goal_specific_knowledge_missing', 'knowledge_conflict')) for g in gaps):
        messages.append('部分知识存在适用条件缺口或冲突，相关内容暂不展示。')
    for i, section in enumerate(sections):
        section['paragraph'] = '\n'.join(c['text'] + ('\n' + c['why_for_you'] if 'why_for_you' in c else '') for c in section['claims'])
        if i == 0 and 'assessment_incomplete' in limitations:
            section['paragraph'] += '\n本次评估未完成，保留有效局部候选；不代表该部位正常，也不据此要求补拍。'
        if i == 1:
            section['paragraph'] += '\n一般知识不能确定本人的形成原因。'
    sections[3]['paragraph'] = '\n'.join(messages)
    return dict(status='unavailable' if not observations else 'partial' if gaps else 'ready',
        advice_report_version=VERSION, source_request_id=report.request_id,
        source_report_token=context['source_report_token'], question_version=context['question_version'],
        context_id=context['context_id'], context_revision=context['context_revision'],
        knowledge_release=release, knowledge_versions=release_versions, sections=sections, missing_information=sorted(set(gaps)),
        limitations=limitations, professional_review_status='not_available_phase_a', notice=report.notice,
        full_text='\n\n'.join(s['title'] + '\n' + s['paragraph'] for s in sections),
        knowledge_fingerprint=fingerprint(selected_knowledge))
