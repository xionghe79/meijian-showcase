import { useEffect, useRef, useState } from 'react';
import type { ExplainedObservation } from './ObservationExplanation';

type Binding = { source_request_id:string; source_report_token:string; question_version:string;
  consent_version:string; context_id:string; context_revision:number };
type Question = { question_id:string; label:string; reason:string; options:string[] };
type Questions = Binding & { purpose:string; questions:Question[]; knowledge_release:string };
type Evidence = {photo_id:string; view:string; subregion:string};
type Claim = {text:string; observation_ids:string[]; evidence?:Evidence[]; why_for_you?:string;
  knowledge_refs?:{knowledge_id:string; revision:string; source_id:string; source_locator:string; review_level:string}[]};
type Integrated = Binding & {advice_report_id:string; knowledge_release:string; status:string;
  knowledge_versions:Record<string,string>; notice:string; sections:{title:string; paragraph:string; claims:Claim[]}[]};
type Props = {personalAdviceRequiresRefresh?:boolean;onBackgroundChanged?:()=>void;onBackgroundDirty?:(dirty:boolean)=>void;session:{id:string;token:string}; requestId:string; observations:ExplainedObservation[];
  onEvidence:(region:string, observation:string, photo:string)=>void};
const optionLabels:Record<string,string> = {understand:'了解本次观察',basic_care:'基础护理',record_changes:'记录变化',
  consultation_preparation:'咨询准备',recent_change:'最近注意到变化',longstanding:'已存在较长时间',
  expression_related:'随表情变化',none:'明确没有上述情况',discomfort:'有不适',sudden_change:'突然变化',
  after_procedure:'相关项目后变化',sun_protection:'有防晒习惯',moisturizing:'有保湿习惯',both:'有防晒和保湿习惯',
  simple_routine:'简化日常护理',observation_only:'仅观察，暂不处理'};
const allowedOptions:Record<string,string[]> = {goal:['understand','basic_care','record_changes','consultation_preparation'],
  changes:['recent_change','longstanding','expression_related','none'],symptoms:['discomfort','sudden_change','after_procedure','none'],
  care_habits:['sun_protection','moisturizing','both','none'],preference:['simple_routine','observation_only','consultation_preparation']};
const record=(x:unknown):x is Record<string,unknown>=>typeof x==='object' && x!==null;
const bindingKeys=['source_request_id','source_report_token','question_version','consent_version','context_id','context_revision'] as const;
const validVersion=(x:unknown):x is string=>typeof x==='string' && /^[A-Za-z0-9_.-]{1,64}$/.test(x);
function binding(q:Binding) { return Object.fromEntries(bindingKeys.map(k=>[k,q[k]])); }
function validQuestions(x:unknown,id:string):x is Questions {
  return record(x) && validVersion(x.knowledge_release) && x.source_request_id===id && bindingKeys.every(k=>k==='context_revision'
    ? Number.isInteger(x[k]) && Number(x[k])>=0 : typeof x[k]==='string' && !!x[k]) && typeof x.purpose==='string'
    && Array.isArray(x.questions) && x.questions.length===5 && new Set(x.questions.map(q=>record(q)?q.question_id:null)).size===5 && x.questions.every(q=>record(q)
      && ['goal','changes','symptoms','care_habits','preference'].includes(String(q.question_id))
      && typeof q.label==='string' && typeof q.reason==='string' && Array.isArray(q.options)
      && q.options.length<=8 && q.options.every(o=>typeof o==='string' && Object.prototype.hasOwnProperty.call(optionLabels,o)
        && allowedOptions[String(q.question_id)].includes(o)));
}
function validReport(x:unknown,q:Questions,observations:ExplainedObservation[]):x is Integrated {
  return record(x) && bindingKeys.every(k=>k==='consent_version' ? x[k]===undefined || x[k]===q[k] : x[k]===q[k])
    && typeof x.advice_report_id==='string' && x.knowledge_release===q.knowledge_release
    && record(x.knowledge_versions) && Object.entries(x.knowledge_versions).every(([purpose,version])=>
      ['general_factor_education','nonclinical_personalization'].includes(purpose) && validVersion(version))
    && ['partial','ready','unavailable'].includes(String(x.status)) && typeof x.notice==='string'
    && Array.isArray(x.sections) && x.sections.length===4 && x.sections.every(s=>record(s)
      && typeof s.title==='string' && typeof s.paragraph==='string' && s.paragraph.length<=32000
      && Array.isArray(s.claims) && s.claims.length<=128 && s.claims.every(c=>record(c)
        && typeof c.text==='string' && c.text.length<=8000 && Array.isArray(c.observation_ids)
        && (c.knowledge_refs===undefined || Array.isArray(c.knowledge_refs) && c.knowledge_refs.every(r=>record(r)
          && ['knowledge_id','source_id','source_locator','revision'].every(k=>typeof r[k]==='string')
          && ['ai_editorial','professional_content'].includes(String(r.review_level))))
        && c.observation_ids.every(id=>observations.some(o=>o.observation_id===id))
        && (c.evidence===undefined || Array.isArray(c.evidence) && c.evidence.every(e=>record(e)
          && observations.some(o=>(c.observation_ids as unknown[]).includes(o.observation_id) && o.evidence.some(v=>
            v.photo_id===e.photo_id && v.view===e.view && v.subregion===e.subregion))))));
}

export default function AdviceReport({session,requestId,observations,onEvidence,personalAdviceRequiresRefresh=false,onBackgroundChanged,onBackgroundDirty}:Props) {
  const [q,setQ]=useState<Questions|null>(null);
  const [result,setResult]=useState<Integrated|null>(null);
  const [answers,setAnswers]=useState<Record<string,string>>({});
  const [consent,setConsent]=useState(false);
  const [busy,setBusy]=useState(false);
  const [saving,setSaving]=useState(false);
  const [message,setMessage]=useState('正在读取本次报告…');
  const generation=useRef(0);
  const controller=useRef<AbortController|null>(null);
  function invalidate() {
    generation.current++;
    controller.current?.abort();
    setResult(null);
    setBusy(false);
  }
  async function request(path:string, signal:AbortSignal, body?:unknown) {
    const response=await fetch(`/api/v1/live/sessions/${session.id}/advice/${path}`,{
      method:body===undefined?'GET':'POST',signal,cache:'no-store',
      headers:{Authorization:'Bearer '+session.token,...(body===undefined?{}:{'Content-Type':'application/json'})},
      ...(body===undefined?{}:{body:JSON.stringify(body)})});
    if(!response.ok) throw new Error(response.status===409?'整合结果已变化，请重新生成。':'整合服务暂不可用，原观察保持不变。');
    return response.json() as Promise<unknown>;
  }
  function acceptQuestions(value:unknown) {
    if(!validQuestions(value,requestId)) throw new Error('整合结果已变化，请重新生成。');
    setQ(value);
    return value;
  }
  async function generate(save:boolean, revoke=false) {
    invalidate();
    const version=generation.current;
    const abort=new AbortController(); controller.current=abort;
    setBusy(true); setMessage('正在组织本次结果…');
    try {
      const latest=await request('questions',abort.signal);
      if(version!==generation.current) return;
      let context=acceptQuestions(latest);
      if(save || revoke) {
        setSaving(true);
        const body={...binding(context),expected_context_revision:context.context_revision,
          personal_information_consent:!revoke && consent,
          answers:!revoke && consent ? Object.entries(answers).map(([question_id,value])=>({question_id,
            status:['unknown','declined'].includes(value)?value:value==='none'?'reported_negative':'reported_positive',
            value:['unknown','declined'].includes(value)?null:value})) : []};
        delete (body as Record<string,unknown>).context_id;
        delete (body as Record<string,unknown>).context_revision;
        const response=await fetch(`/api/v1/live/sessions/${session.id}/advice/context`,{method:'PUT',signal:abort.signal,
          cache:'no-store',headers:{Authorization:'Bearer '+session.token,'Content-Type':'application/json'},body:JSON.stringify(body)});
        if(!response.ok) throw new Error(response.status===409?'整合结果已变化，请重新生成。':'背景未能保存，请重新读取后再试。');
        const updated=await response.json();
        if(version!==generation.current) return;
        if(!record(updated) || bindingKeys.some(k=>k==='context_revision' ? updated[k]!==context[k]+1 : updated[k]!==context[k]))
          throw new Error('整合结果已变化，请重新生成。');
        context=acceptQuestions({...context,...updated});
        setSaving(false);
        onBackgroundDirty?.(false);
        onBackgroundChanged?.();
      }
      const value=await request('report',abort.signal,{...binding(context),knowledge_release:context.knowledge_release});
      if(version!==generation.current) return;
      if(!validReport(value,context,observations)) throw new Error('整合结果已变化，请重新生成。');
      setResult(value); setMessage('仅使用当前已发布观察；不会重新分析照片。');
    } catch(error) {
      const safe=['整合结果已变化，请重新生成。','整合服务暂不可用，原观察保持不变。','背景未能保存，请重新读取后再试。'];
      if(version===generation.current) setMessage(error instanceof Error && safe.includes(error.message)?error.message:safe[1]);
    } finally {
      if(version===generation.current) {setBusy(false);setSaving(false);}
    }
  }
  useEffect(()=>{
    void generate(false);
    return ()=>{generation.current++;controller.current?.abort();};
  },[session.id,session.token,requestId]);
  return <section className="advice-report" aria-label="整合报告">
    <h2>本次整合报告</h2>
    <p className="panel-intro">按本次观察与已提供的背景组织内容，未覆盖的解释保持暂缺。</p>
    <p role="status">{message}</p>
    {result && <>
      {result.sections.filter((_,index)=>!personalAdviceRequiresRefresh || index!==2).map((section,index)=><section key={index}>
        <h3>{section.title}</h3><p className="advice-prose">{section.paragraph || '本次尚无可展示的内容，原观察保持不变。'}</p>
        {section.claims.flatMap((claim,i)=>(claim.evidence??[]).map(e=>{
          const o=observations.find(o=>claim.observation_ids.includes(o.observation_id) && o.evidence.some(v=>v.photo_id===e.photo_id));
          return o && <button key={`${i}:${e.photo_id}`} onClick={()=>onEvidence(o.region_code,o.observation_id,e.photo_id)}>查看整合证据 {e.photo_id}</button>;
        }))}
      </section>)}
      <details><summary>整合报告依据与版本</summary>
        <p>{result.notice}</p><p>请求知识版本：{result.knowledge_release==='unpublished'?'尚无已激活建议知识':result.knowledge_release}</p>
        {Object.entries(result.knowledge_versions).map(([purpose,version])=><p key={purpose}>实际加载：{purpose==='general_factor_education'?'一般因素':'目标建议'} · {version}</p>)}
        <p>源请求：{result.source_request_id} · 背景修订：{result.context_revision}</p>
        {result.sections.filter((_,index)=>!personalAdviceRequiresRefresh || index!==2).flatMap(s=>s.claims).map((c,i)=><div key={i}>
          <p>观察依据：{c.observation_ids.join('、') || '非照片观察'}</p>
          {(c.knowledge_refs??[]).map((r,j)=><p key={j}>{r.knowledge_id} · 修订 {r.revision} · {r.source_id} · {r.source_locator} · {r.review_level==='ai_editorial'?'AI编辑核查，未经专业人士签审':r.review_level}</p>)}
        </div>)}
      </details>
    </>}
    {personalAdviceRequiresRefresh && <p role="alert">本人建议需重新核对背景，旧建议已隐藏。</p>}
    <details className="advice-background"><summary>补充背景（可跳过）</summary>
      <p>{q?.purpose ?? '只在本次本地会话内使用背景，不默认保存或外传。'}</p>
      <label><input type="checkbox" checked={consent} disabled={saving} onChange={e=>{
        const value=e.target.checked;setConsent(value);invalidate();onBackgroundDirty?.(true);
        if(!value){setAnswers({});void generate(false,true);}
        else setMessage('可选填背景，保存后更新整合报告。');
      }}/>同意处理本次背景信息</label>
      {q?.questions.map(question=><label key={question.question_id}>{question.label}
        <select aria-label={question.label} disabled={!consent || saving} value={answers[question.question_id]??''} onChange={e=>{
          invalidate();onBackgroundDirty?.(true);setAnswers(old=>{const next={...old};if(e.target.value)next[question.question_id]=e.target.value;else delete next[question.question_id];return next;});
          setMessage('背景已修改，请保存并更新；旧整合报告已隐藏。');
        }}><option value="">跳过</option><option value="unknown">不确定</option><option value="declined">不愿回答</option>
          {question.options.map(value=><option key={value} value={value}>{optionLabels[value]}</option>)}
        </select><small>{question.reason}</small>
      </label>)}
      <button disabled={!q || !consent || busy} onClick={()=>void generate(true)}>保存背景并更新报告</button>
    </details>
    <button disabled={busy} onClick={()=>{setConsent(false);setAnswers({});void generate(false,true);}}>仅看本次观察／重新生成</button>
  </section>;
}
