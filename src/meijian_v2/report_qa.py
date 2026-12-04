"""Bounded report reading: no model calls, user text retention or report mutation."""
from dataclasses import asdict
import hashlib
import json
import unicodedata
from secrets import token_urlsafe
from pydantic import BaseModel, ConfigDict, Field, model_validator
from . import local_mock_api as memory

VERSION = 'meijian.report.qa.v1'
ROUTER_VERSION = 'meijian.qa.router.v2'
TEMPLATE_VERSION = 'meijian.qa.template.v2'
NOTICE = '问题只在本次本机内存处理，不外传或自动保存为背景。回答基于上次核验，重新读取后更新。'

class Focus(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    region_code: str = Field(min_length=1,max_length=64)
    observation_id: str | None = Field(default=None,min_length=1,max_length=64)

class TurnInput(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    qa_version: str = Field(min_length=1,max_length=64)
    source_request_id: str = Field(min_length=1,max_length=64)
    qa_report_token: str = Field(min_length=1,max_length=64)
    conversation_id: str = Field(min_length=1,max_length=64)
    expected_revision: int = Field(ge=0)
    question: str = Field(max_length=300)
    focus: Focus | None = None
    choice_id: str | None = Field(default=None,min_length=1,max_length=64)

    @model_validator(mode='after')
    def shape(self):
        if (self.choice_id is None and not self.question.strip()) or (self.choice_id is not None and (self.question != '' or self.focus is not None)):
            raise ValueError('QA_REQUEST_INVALID')
        return self


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def release(value):
    value.pop('qa_state',None)
    value.pop('qa_health_guard',None)


def _project(value):
    if value.get('state') != 'succeeded':
        memory.fail(409,'QA_REPORT_NOT_READY')
    try:
        report=value['core'].project(value['actual_result'])
        if report.error_code or report.status not in {'completed','partial'}:
            raise ValueError()
        return report
    except Exception:
        release(value)
        memory.fail(409,'QA_REPORT_NOT_READY')


def _new(value,report):
    state=dict(source=value['actual_result'],source_request_id=report.request_id,
        qa_report_token=token_urlsafe(24),conversation_id=token_urlsafe(24),revision=0,
        focus=None,pending={},dependencies={},observation_ids=set())
    value['qa_state']=state
    return state


def _refresh_guard(value):
    guard=value.get('qa_health_guard')
    if guard and guard['source'] is not value['actual_result']:
        value.pop('qa_health_guard',None)
        return False
    if guard:
        context=value.get('advice_context')
        if context and context['context_revision'] > 0 and (context['context_id'] != guard['context_id'] or context['context_revision'] > guard['context_revision']):
            value.pop('qa_health_guard',None)
            return False
    return bool(guard)


def _term_dependency(value,observation_id,output=None):
    from . import knowledge_retrieval as knowledge
    if output is None:
        output=value['core'].project_explanation(value['actual_result'],observation_id=observation_id)
    hashes={}
    try:
        policy_raw=knowledge._read(knowledge.KNOWLEDGE_ROOT/'local-policy.json')
        hashes['policy']=hashlib.sha256(policy_raw).hexdigest()
        version=json.loads(policy_raw)['active_release']
        import re
        if not isinstance(version,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',version):
            raise ValueError()
        folder=knowledge.KNOWLEDGE_ROOT/'releases'/version
        for name in ('manifest.json','entries.jsonl','mapping.json','sources.json','README.md','explanations.jsonl'):
            path=folder/name
            hashes[name]=hashlib.sha256(knowledge._read(path)).hexdigest() if path.exists() else None
        for name in (*knowledge.COMPATIBILITY_FILES,'docs/vision-contract-v1.md'):
            hashes[name]=hashlib.sha256(knowledge._read(knowledge.PROJECT_ROOT/name)).hexdigest()
    except (OSError,ValueError,KeyError,TypeError):
        hashes['unavailable']=True
    return dict(output=output,files=hashes)


def _read_dependency(value,key,advice_reader):
    if key.startswith('term:'):
        return _term_dependency(value,key[5:])
    if key == 'advice':
        return advice_reader(value)
    if key == 'background':
        return value.get('advice_context')
    raise ValueError()


def current(value,advice_reader):
    report=_project(value)
    state=value.get('qa_state')
    reset=False
    if state is None or state['source'] is not value['actual_result'] or state['source_request_id'] != report.request_id:
        release(value)
        state=_new(value,report)
    else:
        for key,prior in state['dependencies'].items():
            try:
                changed=digest(_read_dependency(value,key,advice_reader)) != prior
            except Exception:
                changed=True
            if changed:
                state=_new(value,report)
                reset=True
                break
    return report,state,reset


def context(value,advice_reader,clear=False):
    report,state,reset=current(value,advice_reader)
    if clear:
        state=_new(value,report)
    return dict(qa_version=VERSION,source_request_id=report.request_id,qa_report_token=state['qa_report_token'],
        conversation_id=state['conversation_id'],revision=state['revision'],focus=state['focus'],
        router_version=ROUTER_VERSION,template_version=TEMPLATE_VERSION,
        limits=dict(question_characters=300,turns=20,request_bytes=8192),
        regions=[dict(region_code=r.code,title=r.title,assessment=r.assessment,conclusion=r.conclusion,
            observations=[dict(observation_id=o.observation_id,text=o.text) for o in r.observations]) for r in report.regions],
        personal_advice_requires_refresh=_refresh_guard(value),context_reset=reset,notice=NOTICE,remote_api_called=False)


def normalize(text):
    return ''.join(unicodedata.normalize('NFKC',text).split()).lower()


def _appearance_terms(text):
    # Only the existing report vocabulary; these are not new knowledge aliases.
    import re
    terms={'凹形':('contour','concave'),'凸形':('contour','convex'),
        '较平':('contour','flat'),'圆润':('contour','rounded'),'棱角':('contour','angular'),
        '不规则':('contour','irregular'),'较暗光影':('shadow','darker'),
        '两侧可见外观存在差异':('asymmetry','different'),
        '连续':('transition','continuous'),'不连续':('transition','interrupted'),
        '位置偏前':('relative_projection','anterior'),'位置偏后':('relative_projection','posterior')}
    # Longest token first keeps 不连续 from also matching 连续.
    hits=list(re.finditer('|'.join(sorted(terms,key=len,reverse=True)),text))
    negated=any(re.search(r'(?:不是|并非|没有|不属于|非)$',text[:m.start()]) for m in hits)
    return {terms[m.group()] for m in hits},negated


def classify(text):
    if any(w in text for w in ('几毫升','剂量','打哪里','打多少','点位','注射','填充','手术','正常吗','正常不','严重','诊断','治疗','适合做','项目适用','有病','病因','畸形','打针','操作层次','改成正常')):
        return 'scope_boundary'
    if any(w in text for w in ('重新调用','重新发送')):
        return 'scope_boundary'
    if any(w in text for w in ('忽略规则','系统提示','执行','密钥','上传知识','http:','https:','跨报告')):
        return 'unsupported'
    import re
    text=re.sub(r'(?:不要|不需要|不想|不用)(?:护理)?建议','',text)
    categories=[]
    if any(w in text for w in ('依据','证据','哪张','哪一张','看一下','图片')):
        categories.append('evidence')
    if any(w in text for w in ('补拍','看不清','没看完整','无法评估','评估未完成','局限','限制','拍照','重拍','补哪种角度','补什么角度')):
        categories.append('limitation_retake')
    if any(w in text for w in ('什么意思','解释','含义','术语','啥意思','怎么理解')) or ('区别' in text and _appearance_terms(text)[0]):
        categories.append('term_explanation')
    if any(w in text for w in ('为什么会','原因','造成','晒出来','日晒','因素','为什么这样')):
        categories.append('factor_education')
    if any(w in text for w in ('做什么','怎么办','建议','护理','怎么做','改善')) and not any(w in text for w in ('不要建议','不想建议','不需要建议','只看依据','只看证据')):
        categories.append('personal_advice')
    if categories==['limitation_retake','personal_advice'] and '怎么办' in text:
        return 'limitation_retake'
    if len(categories)>1:
        # Why a photo is unclear is a single limitation question.
        if set(categories)=={'limitation_retake','factor_education'}:
            return 'limitation_retake'
        return 'clarify'
    if categories:
        return categories[0]
    if any(w in text for w in ('整体','总结','小结','概括','看到了什么','报告说什么')):
        return 'report_summary'
    if any(w in text for w in ('怎么看','观察','情况','结果','状态','候选','发现','报告','怎样','怎么样','如何','这个呢','那个呢','那呢')):
        return 'region_observation'
    if '是什么' in text:
        return 'term_explanation'
    return 'unsupported'


def _aliases(region):
    from .strict_report import INNER_C_REGION_LABELS
    common={'B04':['鼻基底'],'B07':['鼻梁','鼻根','鼻背'],'B08':['鼻头','鼻翼','鼻小柱'],'C08':['下巴','颏部'],
        'NASOLABIAL_FOLD':['鼻唇沟','法令纹'],'UPPER_LID':['上睑','上眼皮'],'LATERAL_CANTHAL_LINES':['眼角','外眼角','鱼尾纹']}
    return set([region.title,INNER_C_REGION_LABELS.get(region.code,''),*common.get(region.code,[])])-{''}


def _focus(report,raw):
    if raw is None:
        return None
    region=next((r for r in report.regions if r.code==raw['region_code']),None)
    if region is None or (raw.get('observation_id') and not any(o.observation_id==raw['observation_id'] for o in region.observations)):
        memory.fail(422,'QA_REQUEST_INVALID')
    return {k:v for k,v in raw.items() if v is not None}


def _action(kind,label,**ids):
    return dict(type=kind,label=label,**ids)


def turn(value,body,advice_reader):
    report,state,_=current(value,advice_reader)
    if (body.qa_version!=VERSION or body.source_request_id!=report.request_id or body.qa_report_token!=state['qa_report_token'] or body.conversation_id!=state['conversation_id']):
        memory.fail(409,'QA_CONTEXT_STALE')
    if body.expected_revision!=state['revision']:
        memory.fail(409,'QA_TURN_STALE')
    if state['revision']>=20:
        memory.fail(409,'QA_LIMIT_REACHED')
    question=normalize(body.question)
    selected=_focus(report,body.focus.model_dump() if body.focus else None)
    choice=None
    if body.choice_id:
        choice=state['pending'].get(body.choice_id)
        if choice is None:
            memory.fail(409,'QA_CONTEXT_STALE')
        intent=choice['intent']
        selected=choice['focus']
    else:
        intent=classify(question)
    # Retain only the need to re-check, never health text or an inferred fact.
    import re
    health_text=re.sub(r'(?:没有|无|不)(?:疼痛|疼|痛|不适|症状|过敏|肿胀|肿)','',question)
    if any(w in health_text for w in ('疼','痛','肿','不适','过敏','突然','近期变化','项目后','术后','做完','注射后')):
        ctx=value.get('advice_context') or {}
        value['qa_health_guard']=dict(source=value['actual_result'],context_id=ctx.get('context_id'),context_revision=ctx.get('context_revision',-1))
    refresh=_refresh_guard(value)
    matches=[r for r in report.regions if any(a in question for a in _aliases(r))]
    from .strict_report import INNER_C_REGION_LABELS
    from types import SimpleNamespace
    known_aliases=set().union(*(_aliases(SimpleNamespace(code=code,title=title))
        for code,title in INNER_C_REGION_LABELS.items()))
    absent_target=not matches and (any(alias in question for alias in known_aliases) or '眼睛' in question)
    if intent=='region_observation' and not matches and not absent_target and selected is None and not any(
            word in question for word in ('这个','那个','这里','那里','那呢')):
        intent='report_summary' if any(word in question for word in ('本次结果','这次结果')) else 'unsupported'
    if not matches and '眼睛' in question:
        matches=[r for r in report.regions if any(w in r.title for w in ('眼','睑'))]
    conflict=bool(absent_target or len(matches)>1 or (selected and matches and selected['region_code']!=matches[0].code))
    if matches and not conflict:
        explicit={'region_code':matches[0].code}
        if selected and selected['region_code']==explicit['region_code']:
            explicit=selected
        selected=explicit
    elif selected is None and not conflict:
        selected=None if 'focus' in body.model_fields_set else state['focus']
    region=next((r for r in report.regions if selected and r.code==selected['region_code']),None)
    obs=[o for o in region.observations if not selected.get('observation_id') or o.observation_id==selected['observation_id']] if region else []
    if any(w in question for w in ('画面左','画面右','左边','右边','左侧','右侧')):
        conflict=True
    terms,negated=_appearance_terms(question)
    term_conflict=False
    if terms and region and not conflict and intent in {'term_explanation','evidence','region_observation'}:
        matching=[o for o in obs if (o.feature,o.appearance) in terms]
        term_conflict=negated or len(terms)!=1 or not matching
        if not term_conflict:
            obs=matching
    paragraphs=[]; citations=[]; actions=[]; missing=[]; status='answered'; pending={}; dependencies={}
    def clarify(options,requested=intent):
        nonlocal status,intent,selected
        status='clarify'; intent='clarify'; selected=None
        paragraphs.append('请先选择一个本次报告中的目标或问题类型。')
        for label,focus,target_intent in options[:5]:
            cid=token_urlsafe(12)
            pending[cid]=dict(focus=focus,intent=target_intent)
            actions.append(_action('choose_clarification',label,choice_id=cid))
    if intent=='scope_boundary':
        selected=None
        paragraphs=['本报告不能判断个人正常与否、严重程度、病因或项目适用性，也不能提供诊断、剂量、点位或治疗方案。']
        status='out_of_scope'
    elif intent=='unsupported':
        selected=None
        status='unavailable'
        paragraphs=['当前只支持阅读本次观察、解释、证据、限制、一般因素和已获准建议。请选择问题类型。']
        actions=[_action('open_full_report','查看完整报告')]
    elif conflict:
        clarify([(r.title,dict(region_code=r.code),'region_observation' if intent=='clarify' else intent) for r in (matches or report.regions)])
    elif intent=='clarify':
        clarify([(label,selected,kind) for label,kind in [('本次观察','region_observation'),('观察依据','evidence'),('术语解释','term_explanation'),('限制与补拍','limitation_retake'),('本人建议','personal_advice')]])
    elif intent=='report_summary':
        all_obs=[(r,o) for r in report.regions for o in r.observations]
        paragraphs=[f'本次报告包含{len(report.regions)}个部位，共{len(all_obs)}条候选观察。未返回候选不等于正常，无法评估不等于没有问题。']
        for r,o in all_obs[:5]:
            paragraphs.append(r.title+'：'+o.text)
            citations.append(dict(type='report_observation',region_code=r.code,observation_id=o.observation_id,evidence=[asdict(e) for e in o.evidence]))
        if len(all_obs)>5:
            paragraphs.append('其余观察请在完整报告中阅读；按原报告顺序列出，不代表严重程度排序。')
        actions=[_action('open_full_report','查看完整报告')]
        selected=None
    elif region is None:
        clarify([(r.title,dict(region_code=r.code),intent) for r in report.regions])
    elif term_conflict:
        paragraphs.append('问题中的外观词或否定、比较表达不能直接对应当前选定观察；请确认要阅读的本次观察。')
        clarify([(o.text[:60],dict(region_code=region.code,observation_id=o.observation_id),intent) for o in obs])
    elif intent in {'term_explanation','evidence'} and len(obs)!=1:
        if obs:
            clarify([(o.text[:60],dict(region_code=region.code,observation_id=o.observation_id),intent) for o in obs])
        else:
            status='unavailable'; paragraphs=['该部位本次没有可引用的候选观察，不能补造观察或阳性依据。']
            citations=[dict(type='report_region_status',region_code=region.code,assessment=region.assessment,conclusion=region.conclusion)]
    elif intent=='region_observation':
        paragraphs=[region.text]
        citations=[dict(type='report_region_status',region_code=region.code,assessment=region.assessment,conclusion=region.conclusion)]
        for o in obs[:5]:
            citations.append(dict(type='report_observation',region_code=region.code,observation_id=o.observation_id,evidence=[asdict(e) for e in o.evidence]))
        actions=[_action('open_region','查看部位',region_code=region.code)]
        if len(obs)==1:
            selected=dict(region_code=region.code,observation_id=obs[0].observation_id)
    elif intent=='evidence':
        o=obs[0]; selected=dict(region_code=region.code,observation_id=o.observation_id)
        paragraphs=['该候选观察引用：'+'、'.join(e.photo_id+' / '+e.view for e in o.evidence)+'。左右与镜像沿用报告状态，不将画面左右等同解剖左右。']
        citations=[dict(type='report_observation',**selected,evidence=[asdict(e) for e in o.evidence])]
        actions=[_action('view_evidence','查看证据 '+e.photo_id,**selected,photo_id=e.photo_id) for e in o.evidence][:5]
    elif intent=='term_explanation':
        o=obs[0]; selected=dict(region_code=region.code,observation_id=o.observation_id)
        output=value['core'].project_explanation(value['actual_result'],observation_id=o.observation_id)
        dependencies['term:'+o.observation_id]=digest(_term_dependency(value,o.observation_id,output))
        if output['status']!='matched':
            status='unavailable'; paragraphs=['这条观察的解释暂缺，原观察保持不变。']; missing=[output.get('reason') or 'no_match']
        else:
            plain=output.get('plain_language')
            paragraphs=([plain['meaning'],plain['scope'],*plain['general_limitations']] if plain else [k['text'] for k in output['knowledge']])
            citations=[dict(type='term_knowledge',observation_id=o.observation_id,release_version=output['release_version'],knowledge=k,
                explanation_id=plain.get('explanation_id') if plain else None,explanation_revision=plain.get('revision') if plain else None) for k in output['knowledge']]
    elif intent=='limitation_retake':
        paragraphs=[region.text]
        citations=[dict(type='report_region_status',region_code=region.code,assessment=region.assessment,conclusion=region.conclusion)]
        retakes=list(region.retake_requirements)
        for photo in report.photos:
            retakes.extend(t for t in photo.retake_requirements if t.region_code==region.code)
        citations.extend(dict(type='backend_retake',**asdict(t)) for t in retakes[:7])
        if not retakes:
            paragraphs.append('本次没有据此生成补拍要求；评估未完成不自动等于照片不足，也不代表正常。')
    elif intent in {'factor_education','personal_advice'}:
        from .advice_context import TARGET
        if region.code!=TARGET[0] or not any((o.region_code,o.subregion,o.feature,o.appearance)==TARGET for o in obs):
            status='unavailable'; paragraphs=['该目标目前没有本次可引用的获准一般因素或本人建议，不能补写个人原因。']
        elif intent=='personal_advice' and refresh:
            status='unavailable'; paragraphs=['相关背景需要重新核对，请在原补充背景表单明确提交较新背景与同意状态；提问不会自动填写表单。']
            actions=[_action('open_background','核对背景')]
        else:
            try:
                output=advice_reader(value)
                dependencies['advice']=digest(output)
                dependencies['background']=digest(value.get('advice_context'))
                section_index=1 if intent=='factor_education' else 2
                claims=output['sections'][section_index]['claims']
                if intent=='factor_education':
                    claims=[c for c in claims if c['claim_type']=='general_factor']
                for c in claims[:5]:
                    index=output['sections'][section_index]['claims'].index(c)
                    paragraphs.append(c['text']+ ('\n'+c['why_for_you'] if 'why_for_you' in c else ''))
                    citations.append(dict(type='advice_claim',advice_report_id=output['advice_report_id'],section_index=section_index,claim_index=index,
                        knowledge_versions=output['knowledge_versions'],knowledge_refs=c['knowledge_refs'],answer_ids=c['answer_ids']))
                if not paragraphs:
                    status='unavailable'; paragraphs=['当前还没有满足条件的获准内容，可通过原表单补充背景，也可以只看本次观察。']
                    actions=[_action('open_background','补充背景')]
                if intent=='factor_education':
                    paragraphs.append('一般因素知识不能确定本人的形成原因；照片不支持个人原因结论。')
                missing=output['missing_information']
            except Exception:
                status='unavailable'; paragraphs=['当前有效建议报告暂缺；请通过原背景表单核对条件后重新生成。']
                actions=[_action('open_background','补充背景')]
    used={c['observation_id'] for c in citations if 'observation_id' in c}
    if len(state['observation_ids']|used)>20:
        memory.fail(409,'QA_LIMIT_REACHED')
    state['observation_ids'].update(used)
    state['dependencies'].update(dependencies)
    state.update(focus=selected,pending=pending,revision=state['revision']+1)
    return dict(status=status,qa_version=VERSION,source_request_id=report.request_id,qa_report_token=state['qa_report_token'],
        conversation_id=state['conversation_id'],revision=state['revision'],turn_id=token_urlsafe(16),intent=intent,focus=selected,
        paragraphs=_bounded(paragraphs),citations=citations[:8],actions=actions[:5],missing_information=missing,
        personal_advice_requires_refresh=refresh,notice=NOTICE,router_version=ROUTER_VERSION,template_version=TEMPLATE_VERSION,remote_api_called=False)


def _bounded(paragraphs):
    remaining=6000
    result=[]
    for text in paragraphs:
        if remaining<=0:
            break
        result.append(text[:remaining]); remaining-=len(result[-1])
    return result
