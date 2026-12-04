import { useEffect, useRef, useState } from "react";
import ObservationExplanation, { type ExplainedObservation } from "./ObservationExplanation";
import AdviceReport from "./AdviceReport";
import ReportQuestions from "./ReportQuestions";

type Session = { id: string; token: string };
type Observation = ExplainedObservation & {
  text: string;
};
type Report = {
  source: string;
  diagnostic: unknown;
  failure_phase: string | null;
  provenance: Record<string, string | null>;
  report: {
    request_id: string;
    overview: string;
    notice: string;
    status: string;
    error_code: string | null;
    remote_api_called: boolean;
    full_text: string;
    regions: {
      code: string;
      title: string;
      text: string;
      assessment: string;
      limitations: string[];
      observations: Observation[];
    }[];
  };
};
const views = [
  "unknown",
  "front",
  "left_oblique",
  "right_oblique",
  "left_profile",
  "right_profile",
];
const viewLabels = [
  "未知",
  "正面",
  "左斜侧",
  "右斜侧",
  "左近90°侧面",
  "右近90°侧面",
];

const requestErrors: Record<string, string> = {
  MODEL_NOT_CONFIGURED: '尚未配置模型服务',
  LIVE_SESSION_BUSY: '已有分析会话占用，请在原页面清空照片；若原页面已关闭，可等待会话过期或重启本地后端。',
  LOCAL_SESSION_LIMIT: '当前打开的会话过多，请清空其他页面的照片后再试。',
  LIVE_PREPARATION_FAILED: '分析准备未成功，请检查照片和模型服务配置后再试。',
  SESSION_NOT_FOUND: '本次会话已过期或服务已重启，请重新准备分析。',
  SESSION_FORBIDDEN: '无法访问本次会话，请重新准备分析。',
  SESSION_MODE_MISMATCH: '本次会话类型不匹配，请重新准备分析。',
  EXECUTION_RUNNING: '本次任务仍在处理中，请等待当前任务结束。',
  TWO_PHOTOS_REQUIRED: '请先选择两张照片。',
  UPLOAD_BUSY: '照片正在上传，请稍后再试。',
  PHOTO_TOO_LARGE: '照片文件过大，请选择 8 MiB 以内的照片。',
  PHOTO_FORMAT_OR_PIXEL_LIMIT: '照片格式或像素超出限制，请更换 JPEG 或 PNG 照片。',
  PHOTO_INVALID: '无法读取这张照片，请更换有效的 JPEG 或 PNG 图片。',
  STALE_REVISION: '照片或声明已发生变化，请重新准备分析。',
  MODEL_CONFIG_INVALID: '模型服务配置无效，请检查本地配置。',
};
const localRequestFailed = '本地请求未成功，请重新核对当前会话或本地服务。';

export default function LiveFlow({ files, demo = false }: { files: (File | undefined)[]; demo?: boolean }) {
  const owner = useRef<Session | null>(null);
  const generation = useRef(0);
  const [metadata, setMetadata] = useState(["unknown", "unknown"]);
  const [mirrors, setMirrors] = useState(["unknown", "unknown"]);
  const [subject, setSubject] = useState(false);
  const [source, setSource] = useState("self");
  const [confirmation, setConfirmation] = useState<Record<
    string,
    string | number
  > | null>(null);
  const [approved, setApproved] = useState(false);
  const [busy, setBusy] = useState(false);
  const [canRecover, setCanRecover] = useState(false);
  const [message, setMessage] = useState(
    "真实模式使用当前 v28 三十四部位能力。先准备，再确认一次发送。",
  );
  const [report, setReport] = useState<Report | null>(null);
  const [selected, setSelected] = useState("");
  const [image, setImage] = useState<string | null>(null);
  const imageRef = useRef<string | null>(null);
  const evidenceGeneration = useRef(0);
  const [search, setSearch] = useState("");
  const [tab, setTab] = useState<'report'|'advice'|'questions'>('report');
  const [backgroundRevision, setBackgroundRevision] = useState(0);
  const [backgroundDirty, setBackgroundDirty] = useState(false);
  const [refreshRequired, setRefreshRequired] = useState(false);
  const background = useRef<HTMLDivElement>(null);
  const fullReport = useRef<HTMLDetailsElement>(null);

  function clearImage() {
    evidenceGeneration.current += 1;
    if (imageRef.current) URL.revokeObjectURL(imageRef.current);
    imageRef.current = null;
    setImage(null);
  }
  async function request(
    path: string,
    session: Session | null,
    options: RequestInit = {},
  ) {
    const response = await fetch(
      "/api/v1/live/sessions" + (session ? "/" + session.id : "") + path,
      {
        ...options,
        cache: "no-store",
        headers: {
          ...options.headers,
          ...(session ? { Authorization: "Bearer " + session.token } : {}),
        },
      },
    ).catch(() => { throw new Error('无法连接本地服务，请确认后端已启动后再试。'); });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      const code = typeof body?.detail === 'string' ? body.detail : '';
      throw new Error(requestErrors[code] ?? localRequestFailed);
    }
    return response;
  }
  useEffect(() => {
    generation.current += 1;
    setConfirmation(null);
    setCanRecover(false);
    setApproved(false);
    setReport(null);
    setTab('report');
    setBackgroundDirty(false);
    setRefreshRequired(false);
    clearImage();
    setBusy(false);
    setMessage(
      "照片或声明变化后须重新准备。关闭会话可取消本地处理，第三方已接收请求可能继续并收费。",
    );
    return () => {
      generation.current += 1;
      const session = owner.current;
      owner.current = null;
      if (session)
        void request("", session, { method: "DELETE" }).catch(() => {});
      if (imageRef.current) URL.revokeObjectURL(imageRef.current);
    };
  }, [files, metadata, mirrors, subject, source]);

  async function prepare() {
    const version = generation.current;
    setBusy(true);
    setCanRecover(false);
    setReport(null);
    setBackgroundDirty(false);
    setRefreshRequired(false);
    clearImage();
    setConfirmation(null);
    setApproved(false);
    let session: Session | null = null;
    try {
      const previous = owner.current;
      owner.current = null;
      if (previous)
        await request("", previous, { method: "DELETE" }).catch(() => {});
      session = await (await request("", null, { method: "POST" })).json();
      if (!session) throw new Error("本次会话创建未成功，请稍后再试。");
      if (version !== generation.current) {
        await request("", session, { method: "DELETE" });
        return;
      }
      owner.current = session;
      for (let slot = 0; slot < 2; slot += 1)
        await request("/photos/" + slot, session, {
          method: "PUT",
          body: files[slot],
        });
      const result = await (
        await request("/prepare", session, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            views: metadata,
            mirrors,
            declarations: {
              processing_consent: true,
              transfer_consent: true,
              adult_confirmed: subject,
              same_person_same_session: subject,
              photo_source: source,
            },
          }),
        })
      ).json();
      if (version !== generation.current) return;
      setConfirmation(result);
      setMessage("请核对下面的服务、照片、用途和费用风险，再确认本次发送。");
    } catch (error) {
      if (owner.current === session) owner.current = null;
      if (session)
        void request("", session, { method: "DELETE" }).catch(() => {});
      if (version === generation.current)
        setMessage(
          error instanceof Error ? error.message : localRequestFailed,
        );
    } finally {
      if (version === generation.current) setBusy(false);
    }
  }
  async function loadDemo() {
    const version = generation.current;
    setBusy(true); setReport(null); clearImage();
    setTab('report');
    setBackgroundDirty(false); setRefreshRequired(false);
    let session: Session | null = null;
    try {
      const previous = owner.current; owner.current = null;
      if (previous) await request('', previous, {method:'DELETE'}).catch(()=>{});
      const response = await fetch('/api/v1/live/demo-sessions', {method:'POST',cache:'no-store'});
      if (!response.ok) throw new Error('DEMO_SESSION_UNAVAILABLE');
      session = await response.json();
      if (!session) throw new Error('DEMO_SESSION_UNAVAILABLE');
      if (version !== generation.current) {
        await request('', session, {method:'DELETE'}); return;
      }
      owner.current = session;
      await pollReport(session, version);
      if (version === generation.current) setMessage('已载入固定合成报告；未读取照片、配置或调用模型。');
    } catch {
      if (session) void request('', session, {method:'DELETE'}).catch(()=>{});
      if (owner.current === session) owner.current = null;
      if (version === generation.current) setMessage('合成演示暂不可用，请确认本机后端已启动。');
    } finally {
      if (version === generation.current) setBusy(false);
    }
  }
  async function clearDemo() {
    generation.current += 1;
    const session = owner.current; owner.current = null;
    setReport(null); clearImage(); setCanRecover(false); setBusy(false);
    if (session) await request('', session, {method:'DELETE'}).catch(()=>{});
    setMessage('本次合成演示会话已清空。');
  }
  async function execute() {
    const session = owner.current;
    if (!session || !confirmation || !approved) return;
    const version = generation.current;
    setBusy(true);
    setApproved(false);
    setMessage("已请求一次发送，正在等待响应与后端校验。");
    try {
      await request("/execute", session, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          revision: confirmation.revision,
          challenge: confirmation.challenge,
          confirmed: true,
        }),
      });
      await pollReport(session, version);
    } catch (error) {
      if (version === generation.current) {
        setMessage(
          (error instanceof Error ? error.message : localRequestFailed) +
            "。发送结果不确定时请先查询原任务，避免重复发送。",
        );
        setConfirmation(null);
        setCanRecover(true);
      }
    } finally {
      if (version === generation.current) setBusy(false);
    }
  }
  async function pollReport(session: Session, version: number) {
      while (version === generation.current && owner.current === session) {
        const state = await (await request("/status", session)).json();
        if (version !== generation.current || owner.current !== session) return;
        if (state.status !== "running") {
          if (state.error || ['draft', 'ready', 'prepared'].includes(state.status)) {
            setCanRecover(false); setConfirmation(null);
            setMessage(state.error ? '原任务已结束，报告未发布；重新发送须重新准备与确认。'
              : '原任务尚未开始执行；可重新准备与确认，不会自动发送。');
            return;
          }
          const result: Report = await (
            await request("/report", session)
          ).json();
          if (version !== generation.current || owner.current !== session) return;
          setCanRecover(false);
          setReport(result);
          setSelected(result.report.regions[0]?.code ?? "");
          setMessage(
            result.report.error_code
              ? "本次执行失败，报告未发布。重新发送需要重新准备与确认。"
              : "本次结果已由后端校验并投影，视觉准确性仍需独立验证。",
          );
          setConfirmation(null);
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 800));
      }
  }
  async function recover() {
    const session=owner.current;
    if (!session || busy) return;
    const version=generation.current;
    setBusy(true);setMessage('正在只读查询原任务，不会重新发送照片或调用模型。');
    try {
      await pollReport(session,version);
    } catch (error) {
      if (version === generation.current) {
        if (error instanceof Error && error.message==='SESSION_NOT_FOUND') {
          setCanRecover(false);
          setMessage('本地会话已结束或服务已重启，内存结果无法恢复；重新发送须重新准备与确认。');
        } else setMessage('查询原任务暂未成功，未重新发送。可再次查询；不要重复确认发送。');
      }
    } finally {
      if (version === generation.current) setBusy(false);
    }
  }
  async function evidence(region: string, observation: string, photo: string) {
    const version = generation.current;
    clearImage();
    const evidenceVersion = evidenceGeneration.current;
    try {
      const response = await request(
        "/evidence?" +
          new URLSearchParams({
            region_code: region,
            observation_id: observation,
            photo_id: photo,
          }),
        owner.current,
      );
      const blob = await response.blob();
      if (
        version !== generation.current ||
        evidenceVersion !== evidenceGeneration.current
      )
        return;
      imageRef.current = URL.createObjectURL(blob);
      setImage(imageRef.current);
    } catch {
      setMessage("证据无法访问，请重新核对当前会话。");
    }
  }
  const region = report?.report.regions.find((item) => item.code === selected);
  const stateLabel = (state: string) => ({partial:'局部可评估',assessable:'可评估',unassessable:'暂无法评估'}[state] ?? state);
  const tabs = [{id:'report',label:'观察报告'},{id:'advice',label:'解读与建议'},{id:'questions',label:'报告追问'}] as const;
  return (
    <section className={`mock-flow analysis-flow ${demo ? 'is-demo' : ''}`} aria-label={demo ? '合成报告工作台' : 'v28 真实分析'}>
      <div className="analysis-heading"><div><span className="section-kicker">{demo ? 'EXPLORE A SAMPLE' : '照片信息'}</span>
      <h2>{demo ? (report ? '本次观察报告' : '先体验一份报告') : '准备本次分析'}</h2></div>
      {demo && <>
        <div className="analysis-actions">
        <button disabled={busy} onClick={()=>void loadDemo()}>载入完整合成演示</button>
        <button disabled={busy} onClick={()=>void clearDemo()}>清空演示</button>
        </div>
      </>}
      </div>
      {demo && <p className="sample-note">全部为合成演示，不分析真人照片，不调用外部模型。</p>}
      <div className="analysis-form" hidden={demo}>
      <label>
        照片主体
        <select
          disabled={busy}
          value={source}
          onChange={(event) => setSource(event.target.value)}
        >
          <option value="self">本人</option>
          <option value="authorized_subject">已授权他人</option>
        </select>
      </label>
      <label className="subject-confirmation">
        <input
          type="checkbox"
          checked={subject}
          disabled={busy}
          onChange={(event) => setSubject(event.target.checked)}
        />
        确认已成年，两张照片为同一人同次拍摄。
      </label>
      {[0, 1].map((slot) => (
        <div className="photo-metadata" key={slot}>
          P0{slot + 1}{" "}
          <select
            aria-label={`P0${slot + 1} 视角`}
            disabled={busy}
            value={metadata[slot]}
            onChange={(event) =>
              setMetadata((old) =>
                old.map((value, index) =>
                  index === slot ? event.target.value : value,
                ),
              )
            }
          >
            {views.map((view, index) => (
              <option key={view} value={view}>
                {viewLabels[index]}
              </option>
            ))}
          </select>
          <select
            aria-label={`P0${slot + 1} 镜像`}
            disabled={busy}
            value={mirrors[slot]}
            onChange={(event) =>
              setMirrors((old) =>
                old.map((value, index) =>
                  index === slot ? event.target.value : value,
                ),
              )
            }
          >
            <option value="unknown">镜像未知</option>
            <option value="mirrored">已镜像</option>
            <option value="not_mirrored">未镜像</option>
          </select>
        </div>
      ))}
      <button
        disabled={busy || !subject || files.some((file) => !file)}
        onClick={prepare}
      >
        准备真实分析
      </button>
      {confirmation && (
        <>
          <p className="send-notice">本次将两张照片发送至已配置服务，用于面部观察分析。失败也可能收费，第三方可能留存、训练或转交照片。</p>
          <details className="send-service">
            <summary>查看接收服务</summary>
            <p>接收地址：{confirmation.endpoint}</p>
            <p>请求模型：{confirmation.model}</p>
          </details>
          <label>
            <input
              type="checkbox"
              disabled={busy}
              checked={approved}
              onChange={(event) => setApproved(event.target.checked)}
            />
            我已核对本次两张照片、用途与服务，同意外传并承担一次调用的费用风险。
          </label>
          <button disabled={busy || !approved} onClick={execute}>
            确认本次真实发送
          </button>
        </>
      )}
      </div>
      {(!demo || busy || message.includes('暂不可用')) && <p role="status">{message}</p>}
      {canRecover && <button disabled={busy} onClick={()=>void recover()}>查询原任务（不重新发送）</button>}
      {report && (
        <>
          <section className="report-summary" aria-label="报告概况"><div><h3>整体小结</h3>
            <p>{report.report.error_code ? report.report.overview : '先看本次观察，再结合证据与局限理解。未返回候选不代表正常。'}</p></div>
            <div className="summary-metrics"><div><strong>{report.report.regions.length}</strong><span>报告部位</span></div>
              <div><strong>{report.report.regions.reduce((n,r)=>n+r.observations.length,0)}</strong><span>候选观察</span></div>
              <div><strong>{new Set(report.report.regions.flatMap(r=>r.observations.flatMap(o=>o.evidence.map(e=>e.photo_id)))).size}</strong><span>引用图号</span></div></div>
          </section>
          {!report.report.error_code && (
            <>
            <div className="report-tabs" role="tablist" aria-label="报告视图">{tabs.map((item,index)=><button key={item.id}
              id={'tab-'+item.id} role="tab" aria-selected={tab===item.id} aria-controls={'panel-'+item.id}
              onClick={()=>setTab(item.id)} onKeyDown={e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
                e.preventDefault();const next=tabs[(index+(e.key==='ArrowRight'?1:2))%3];setTab(next.id);
                document.getElementById('tab-'+next.id)?.focus();}}}>{item.label}</button>)}</div>
            <div id="panel-questions" role="tabpanel" aria-labelledby="tab-questions" hidden={tab!=='questions'}>
            {owner.current && <ReportQuestions key={report.report.request_id} session={owner.current} requestId={report.report.request_id}
              backgroundRevision={backgroundRevision} backgroundDirty={backgroundDirty} onRefreshRequired={setRefreshRequired}
              onEvidence={(code,observation,photo)=>{setTab('report');setSelected(code);void evidence(code,observation,photo);}}
              onRegion={code=>{setTab('report');setSelected(code);clearImage();}}
              onBackground={()=>{setTab('advice');const details=background.current?.querySelector('details.advice-background');if(details instanceof HTMLDetailsElement){details.open=true;requestAnimationFrame(()=>details.scrollIntoView({block:'center'}));}}}
              onFullReport={()=>{if(fullReport.current){fullReport.current.open=true;fullReport.current.scrollIntoView({block:'center'});}}}/>}
            </div>
            <div ref={background} id="panel-advice" role="tabpanel" aria-labelledby="tab-advice" hidden={tab!=='advice'}>
            {owner.current && report.report.regions.some(r=>r.observations.some(o=>o.region_code==='NASOLABIAL_FOLD' && o.subregion==='nasolabial_fold_segment' && o.feature==='crease' && o.appearance==='visible'))
              ? <AdviceReport key={report.report.request_id} session={owner.current!} requestId={report.report.request_id}
                  observations={report.report.regions.flatMap(r=>r.observations)} personalAdviceRequiresRefresh={refreshRequired} onBackgroundDirty={setBackgroundDirty} onBackgroundChanged={()=>setBackgroundRevision(v=>v+1)} onEvidence={(code,observation,photo)=>{setTab('report');setSelected(code);void evidence(code,observation,photo);}}/>
              : <p>本次没有符合新增整合范围的鼻唇沟观察；请继续查看各部位原观察，无法确认不代表正常。</p>}
            </div>
            <div id="panel-report" role="tabpanel" aria-labelledby="tab-report" hidden={tab!=='report'}><div className="live-result">
              <aside>
                <h3>部位导航</h3>
                <input
                  aria-label="搜索真实部位"
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  placeholder="搜索部位"
                />
                {report.report.regions
                  .filter((item) => (item.title + item.code).includes(search))
                  .map((item) => (
                    <button
                      key={item.code}
                      aria-current={selected===item.code ? 'true' : undefined}
                      onClick={() => {
                        setSelected(item.code);
                        clearImage();
                      }}
                    >
                      <span>{item.title}</span><small className={'region-status status-'+item.assessment}>{stateLabel(item.assessment)}</small>
                    </button>
                  ))}
              </aside>
              <article>
                <h2>{region?.title}</h2>
                <p className="region-description">{region?.observations.length ? '以下内容属于本次候选观察，可按图号查看依据。' : region?.text}</p>
                {!!region?.observations.length && <details className="region-scope">
                  <summary>评估范围与补拍说明</summary><p>{region.text}</p>
                </details>}
                {region?.observations.map((item) => (
                  <section key={item.observation_id}>
                    <p className="observation-text">{item.text}</p>
                    {item.evidence.map((entry) => (
                      <button
                        key={entry.photo_id}
                        onClick={() =>
                          evidence(
                            region.code,
                            item.observation_id,
                            entry.photo_id,
                          )
                        }
                      >
                        查看证据 {entry.photo_id}
                      </button>
                    ))}
                    {owner.current && <ObservationExplanation
                      key={report.report.request_id + ":" + item.observation_id}
                      session={owner.current} requestId={report.report.request_id} observation={item}
                    />}
                  </section>
                ))}
                {image && <img src={image} alt="本次观察的获准证据图" />}
                {!image && <div className="evidence-placeholder"><span aria-hidden="true">◈</span><strong>让每条观察都有据可查</strong><p>点击图号查看本条观察的获准证据。</p></div>}
              </article>
            </div>
            </div>
            </>
          )}
          <details ref={fullReport} className="technical-details">
            <summary>完整报告、补拍和版本</summary>
            <p>{report.report.notice}</p>
            <p>真实调用标记 {String(report.report.remote_api_called)} · 错误码 {report.report.error_code ?? '无'} · 阶段 {report.failure_phase ?? '无'}</p>
            <pre>{report.report.full_text}</pre>
            <pre>{JSON.stringify(report.provenance, null, 2)}</pre>
            <pre>{JSON.stringify(report.diagnostic, null, 2)}</pre>
          </details>
        </>
      )}
    </section>
  );
}
