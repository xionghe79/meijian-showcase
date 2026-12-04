import { useEffect, useRef, useState } from 'react';

type Focus={region_code:string;observation_id?:string|null};
type Region={region_code:string;title:string;observations:{observation_id:string;text:string}[]};
type Context={qa_version:string;source_request_id:string;qa_report_token:string;conversation_id:string;revision:number;
  router_version:string;template_version:string;regions:Region[];focus:Focus|null;personal_advice_requires_refresh:boolean;notice:string};
type Action={type:string;label:string;region_code?:string;observation_id?:string;photo_id?:string;choice_id?:string};
type Turn=Context & {turn_id:string;status:string;intent:string;paragraphs:string[];citations:Record<string,unknown>[];
  actions:Action[];missing_information:string[];remote_api_called:false};
type Props={session:{id:string;token:string};requestId:string;backgroundRevision:number;backgroundDirty:boolean;
  onRefreshRequired:(required:boolean)=>void;onEvidence:(region:string,observation:string,photo:string)=>void;
  onRegion:(region:string)=>void;onBackground:()=>void;onFullReport:()=>void};
const object=(x:unknown):x is Record<string,unknown>=>typeof x==='object' && x!==null && !Array.isArray(x);
const text=(x:unknown):x is string=>typeof x==='string' && x.length>0 && x.length<=6000;
const identity=['qa_version','source_request_id','qa_report_token','conversation_id','router_version','template_version'] as const;
const same=(a:Context,b:Context)=>identity.every(k=>a[k]===b[k]);
const citationLabels:Record<string,string>={report_observation:'本次候选观察',report_region_status:'本次部位状态',backend_retake:'报告补拍要求',term_knowledge:'获准术语知识',advice_claim:'当前建议依据'};
function validFocus(value:unknown,regions:Region[]):value is Focus|null {
  return value===null || object(value) && typeof value.region_code==='string' && regions.some(r=>r.region_code===value.region_code
    && (value.observation_id==null || r.observations.some(o=>o.observation_id===value.observation_id)));
}
function validContext(x:unknown,id:string):x is Context {
  return object(x) && identity.every(k=>text(x[k])) && x.source_request_id===id && Number.isInteger(x.revision) && Number(x.revision)>=0
    && typeof x.personal_advice_requires_refresh==='boolean' && typeof x.notice==='string' && Array.isArray(x.regions)
    && x.regions.length<=64 && x.regions.every(r=>object(r) && text(r.region_code) && text(r.title) && Array.isArray(r.observations)
      && r.observations.length<=128 && r.observations.every(o=>object(o) && text(o.observation_id) && text(o.text)))
    && validFocus(x.focus,x.regions as Region[]);
}
function validTurn(x:unknown,c:Context):x is Turn {
  if(!object(x) || !same(x as Context,c) || x.revision!==c.revision+1 || x.remote_api_called!==false
    || !['answered','clarify','unavailable','out_of_scope'].includes(String(x.status)) || !text(x.turn_id) || !text(x.intent)
    || !validFocus(x.focus,c.regions) || typeof x.personal_advice_requires_refresh!=='boolean' || typeof x.notice!=='string') return false;
  return Array.isArray(x.paragraphs) && x.paragraphs.every(p=>typeof p==='string') && x.paragraphs.join('').length<=6000
    && Array.isArray(x.missing_information) && x.missing_information.every(p=>typeof p==='string')
    && Array.isArray(x.citations) && x.citations.length<=8 && x.citations.every(v=>object(v)
      && ['report_observation','report_region_status','backend_retake','term_knowledge','advice_claim'].includes(String(v.type)))
    && Array.isArray(x.actions) && x.actions.length<=5 && x.actions.every(a=>object(a) && text(a.label)
      && ['view_evidence','open_region','open_background','choose_clarification','open_full_report'].includes(String(a.type))
      && (a.type==='choose_clarification'?text(a.choice_id):true)
      && (['open_region','view_evidence'].includes(String(a.type))?validFocus({region_code:a.region_code,...(a.observation_id?{observation_id:a.observation_id}:{})},c.regions):true)
      && (a.type==='view_evidence'?text(a.observation_id) && text(a.photo_id):true));
}
export default function ReportQuestions(props:Props) {
  const {session,requestId,backgroundRevision,backgroundDirty}=props;
  const [context,setContext]=useState<Context|null>(null);
  const current=useRef<Context|null>(null);
  const [history,setHistory]=useState<{question:string;answer:Turn}[]>([]);
  const [focus,setFocus]=useState<Focus|null>(null);
  const [question,setQuestion]=useState('');
  const [busy,setBusy]=useState(false);
  const [message,setMessage]=useState('正在核对本次报告…');
  const generation=useRef(0);
  const abort=useRef<AbortController|null>(null);
  const callbacks=useRef(props);callbacks.current=props;
  function clearLocal() {setHistory([]);setFocus(null);}
  function fail() {current.current=null;setContext(null);clearLocal();setMessage('追问上下文已变化或暂不可用，请重新读取；原报告保持不变。');}
  async function request(method='GET',body?:unknown,signal?:AbortSignal) {
    const response=await fetch(`/api/v1/live/sessions/${session.id}/qa/${body===undefined?'context':'turns'}`,{
      method,cache:'no-store',signal,headers:{Authorization:'Bearer '+session.token,...(body===undefined?{}:{'Content-Type':'application/json'})},
      ...(body===undefined?{}:{body:JSON.stringify(body)})});
    if(!response.ok) throw new Error('QA_UNAVAILABLE');
    return response.json() as Promise<unknown>;
  }
  async function refresh(version:number,signal?:AbortSignal) {
    const value=await request('GET',undefined,signal);
    if(version!==generation.current) return null;
    if(!validContext(value,requestId)) throw new Error('QA_INVALID');
    const old=current.current;
    if(old && (!same(old,value) || old.revision!==value.revision)) {
      clearLocal();setMessage('背景或依据已变化，旧追问已释放，请重新提问。');
    }
    if(value.personal_advice_requires_refresh && !old?.personal_advice_requires_refresh) clearLocal();
    current.current=value;setContext(value);callbacks.current.onRefreshRequired(value.personal_advice_requires_refresh);
    return value;
  }
  async function recheck() {
    const version=++generation.current;abort.current?.abort();const controller=new AbortController();abort.current=controller;
    setBusy(true);
    try {await refresh(version,controller.signal);} catch {if(version===generation.current) fail();}
    finally {if(version===generation.current)setBusy(false);}
  }
  useEffect(()=>{
    current.current=null;clearLocal();setQuestion('');void recheck();
    return ()=>{generation.current++;abort.current?.abort();};
  },[session.id,session.token,requestId,backgroundRevision]);
  useEffect(()=>{
    if(backgroundDirty){generation.current++;abort.current?.abort();clearLocal();setBusy(false);}
  },[backgroundDirty]);
  useEffect(()=>{
    const handle=()=>void recheck();window.addEventListener('focus',handle);
    return ()=>window.removeEventListener('focus',handle);
  },[session.id,session.token,requestId]);
  async function submit(value:string,choice_id?:string) {
    if(busy || backgroundDirty || (!choice_id && !value.trim()) || (current.current?.revision??0)>=20) return;
    const version=++generation.current;abort.current?.abort();const controller=new AbortController();abort.current=controller;
    setBusy(true);
    try {
      const before=current.current;const c=await refresh(version,controller.signal);
      if(!c || (before && (!same(before,c) || before.revision!==c.revision))) return;
      const body={qa_version:c.qa_version,source_request_id:c.source_request_id,qa_report_token:c.qa_report_token,
        conversation_id:c.conversation_id,expected_revision:c.revision,question:choice_id?'':value,
        ...(choice_id?{choice_id}:{focus})};
      const answer=await request('POST',body,controller.signal);
      if(version!==generation.current) return;
      if(!validTurn(answer,c)) throw new Error('QA_INVALID');
      const next={...c,...answer};current.current=next;setContext(next);setFocus(answer.focus);
      setHistory(old=>[...(answer.personal_advice_requires_refresh && !c.personal_advice_requires_refresh?[]:old),{question:choice_id?'选择：'+value:value,answer}].slice(-20));setQuestion('');
      callbacks.current.onRefreshRequired(answer.personal_advice_requires_refresh);setMessage(answer.notice);
    } catch {if(version===generation.current)fail();}
    finally {if(version===generation.current)setBusy(false);}
  }
  async function reset() {
    const version=++generation.current;abort.current?.abort();clearLocal();setQuestion('');setBusy(true);
    try {await request('DELETE');if(version===generation.current){current.current=null;await refresh(version);setMessage('已清空追问和焦点；背景核对限制仍按当前状态保留。');}}
    catch {if(version===generation.current)fail();}
    finally {if(version===generation.current)setBusy(false);}
  }
  async function action(a:Action,answer:Turn) {
    if(busy) return;
    if(a.type==='choose_clarification'){void submit(a.label,a.choice_id);return;}
    const version=++generation.current;setBusy(true);
    try {
      const c=await refresh(version);
      if(!c || !same(c,answer)) return;
      if(a.type==='view_evidence')callbacks.current.onEvidence(a.region_code!,a.observation_id!,a.photo_id!);
      if(a.type==='open_region')callbacks.current.onRegion(a.region_code!);
      if(a.type==='open_background')callbacks.current.onBackground();
      if(a.type==='open_full_report')callbacks.current.onFullReport();
    }catch{if(version===generation.current)fail();}
    finally{if(version===generation.current)setBusy(false);}
  }
  const regions=context?.regions??[];
  return <section className="report-questions" aria-label="问这份报告">
    <h2>问这份报告</h2>
    <p className="panel-intro">围绕本次报告继续了解，回答不会改写原观察。</p>
    {message!==context?.notice && <p role="status">{message}</p>}
    {backgroundDirty && <p role="alert">背景已编辑但尚未保存，旧追问已隐藏。请先保存背景，或选择“仅看本次观察／重新生成”撤回背景后继续提问。</p>}
    {context?.personal_advice_requires_refresh && <p role="alert">请重新核对可选背景；旧本人建议暂时隐藏，原视觉观察保持不变。</p>}
    <details className="qa-tools"><summary>选择部位与对话设置</summary>
    <p className="panel-intro">问题只在本机内存处理，不外传、不自动保存为背景；最多20轮，无新增模型调用。回答基于上次核验，无法识别时会请你选择。</p>
    <div className="qa-controls">
      <label>追问部位<select aria-label="追问部位" disabled={!context || busy} value={focus?.region_code??''}
        onChange={e=>setFocus(e.target.value?{region_code:e.target.value}:null)}>
        <option value="">未指定部位</option>{regions.map(r=><option key={r.region_code} value={r.region_code}>{r.title}</option>)}
      </select></label>
      {focus && <label>追问观察<select aria-label="追问观察" disabled={busy} value={focus.observation_id??''}
        onChange={e=>setFocus({region_code:focus.region_code,...(e.target.value?{observation_id:e.target.value}:{})})}>
        <option value="">整个部位</option>{regions.find(r=>r.region_code===focus.region_code)?.observations.map(o=><option key={o.observation_id} value={o.observation_id}>{o.text}</option>)}
      </select></label>}
      <p>当前焦点：{focus?regions.find(r=>r.region_code===focus.region_code)?.title:'未指定'}{focus?.observation_id?' · 已选观察':''}</p>
      <button disabled={busy || !focus} onClick={()=>setFocus(null)}>清除焦点</button>
      <button disabled={busy} onClick={()=>void reset()}>清空追问与焦点</button>
      <button disabled={busy} onClick={()=>void recheck()}>重新读取追问上下文</button>
    </div>
    </details><div className="qa-history" aria-live="polite">{history.map(({question:asked,answer},index)=><article key={answer.turn_id}>
      <h3>第{index+1}轮</h3><p className="qa-question">{asked}</p>
      {answer.paragraphs.map((p,i)=><p key={i}>{p}</p>)}
      {answer.missing_information.map((p,i)=><p key={i}>{p}</p>)}
      {answer.citations.length>0 && <details><summary>证据及出处</summary>{answer.citations.map((c,i)=><div key={i}>
        <p>{citationLabels[String(c.type)]} · {String(c.region_code??c.observation_id??c.advice_report_id??'')}</p>
        <pre>{JSON.stringify(c,null,2)}</pre>
      </div>)}</details>}
      <div>{answer.actions.map((a,i)=><button key={i} disabled={busy || (a.type==='choose_clarification' && context?.revision!==answer.revision)} onClick={()=>void action(a,answer)}>{a.label}</button>)}</div>
    </article>)}</div>
    {(context?.revision??0)>=20 && <p>已达到20轮，请先清空本次追问。</p>}
    <fieldset disabled={backgroundDirty} className="qa-inputs"><form onSubmit={e=>{e.preventDefault();void submit(question);}}>
      <label>报告问题<textarea aria-label="报告问题" maxLength={300} value={question} disabled={!context || busy || context.revision>=20} onChange={e=>setQuestion(e.target.value)}/></label>
      <small>{question.length}/300</small><button disabled={!context || busy || !question.trim() || context.revision>=20}>提问</button>
    </form>
    <div className="qa-shortcuts">{['这次看到了什么','为什么没看完整，需要补拍吗','我可以先做什么'].map(q=><button key={q} disabled={!context || busy || context.revision>=20} onClick={()=>void submit(q)}>{q}</button>)}</div></fieldset>
  </section>;
}
