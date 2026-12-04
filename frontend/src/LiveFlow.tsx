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
    );
    if (!response.ok) {
      const body = await response.json();
      throw new Error(
        typeof body.detail === "string" ? body.detail : "LOCAL_REQUEST_FAILED",
      );
    }
    return response;
  }
  useEffect(() => {
    generation.current += 1;
    setConfirmation(null);
    setCanRecover(false);
    setApproved(false);
    setReport(null);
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
      if (!session) throw new Error("SESSION_CREATE_FAILED");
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
          error instanceof Error ? error.message : "LOCAL_REQUEST_FAILED",
        );
    } finally {
      if (version === generation.current) setBusy(false);
    }
  }
  async function loadDemo() {
    const version = generation.current;
    setBusy(true); setReport(null); clearImage();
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
          (error instanceof Error ? error.message : "LOCAL_REQUEST_FAILED") +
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
  return (
    <section className="mock-flow" aria-label="v28 真实分析">
      <h2>{demo ? '完整离线报告演示' : 'v28 · 三十四部位真实分析'}</h2>
      {demo && <>
        <p>全部为合成演示，不分析真人照片，不调用外部模型。</p>
        <button disabled={busy} onClick={()=>void loadDemo()}>载入完整合成演示</button>
        <button disabled={busy} onClick={()=>void clearDemo()}>清空演示</button>
      </>}
      <div hidden={demo}>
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
      <label>
        <input
          type="checkbox"
          checked={subject}
          disabled={busy}
          onChange={(event) => setSubject(event.target.checked)}
        />
        确认已成年，两张照片为同一人同次拍摄。
      </label>
      {[0, 1].map((slot) => (
        <div key={slot}>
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
          <dl>
            {[
              "model",
              "endpoint",
              "protocol",
              "photo_count",
              "purpose",
              "max_output_tokens",
              "timeout_seconds",
              "fee_notice",
            ].map((key) => (
              <div key={key}>
                <dt>{key}</dt>
                <dd>{confirmation[key]}</dd>
              </div>
            ))}
          </dl>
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
      <p role="status">{message}</p>
      {canRecover && <button disabled={busy} onClick={()=>void recover()}>查询原任务（不重新发送）</button>}
      {report && (
        <>
          <h3>整体小结</h3>
          <p className="live-overview">{report.report.error_code ? report.report.overview
            : `本次报告列出 ${report.report.regions.length} 个部位。请结合候选观察、证据与局限阅读；未返回候选不代表正常。`}</p>
          {!report.report.error_code && <details><summary>展开整体小结</summary>
            <p className="live-overview">{report.report.overview}</p>
          </details>}
          <p>{report.report.notice}</p>
          <p>
            真实调用标记 {String(report.report.remote_api_called)} · 错误码{" "}
            {report.report.error_code ?? "无"} · 阶段{" "}
            {report.failure_phase ?? "无"}
          </p>
          {!report.report.error_code && (
            <>
            {owner.current && <ReportQuestions key={report.report.request_id} session={owner.current} requestId={report.report.request_id}
              backgroundRevision={backgroundRevision} backgroundDirty={backgroundDirty} onRefreshRequired={setRefreshRequired}
              onEvidence={(code,observation,photo)=>{setSelected(code);void evidence(code,observation,photo);}}
              onRegion={code=>{setSelected(code);clearImage();}}
              onBackground={()=>{const details=background.current?.querySelector('details.advice-background');if(details instanceof HTMLDetailsElement){details.open=true;details.scrollIntoView({block:'center'});}}}
              onFullReport={()=>{if(fullReport.current){fullReport.current.open=true;fullReport.current.scrollIntoView({block:'center'});}}}/>}
            <div ref={background}>
            {owner.current && report.report.regions.some(r=>r.observations.some(o=>o.region_code==='NASOLABIAL_FOLD' && o.subregion==='nasolabial_fold_segment' && o.feature==='crease' && o.appearance==='visible'))
              ? <AdviceReport key={report.report.request_id} session={owner.current!} requestId={report.report.request_id}
                  observations={report.report.regions.flatMap(r=>r.observations)} personalAdviceRequiresRefresh={refreshRequired} onBackgroundDirty={setBackgroundDirty} onBackgroundChanged={()=>setBackgroundRevision(v=>v+1)} onEvidence={(code,observation,photo)=>{setSelected(code);void evidence(code,observation,photo);}}/>
              : <p>本次没有符合新增整合范围的鼻唇沟观察；请继续查看各部位原观察，无法确认不代表正常。</p>}
            </div>
            <div className="live-result">
              <aside>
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
                      onClick={() => {
                        setSelected(item.code);
                        clearImage();
                      }}
                    >
                      {item.title} · {item.assessment}
                    </button>
                  ))}
              </aside>
              <article>
                <h2>{region?.title}</h2>
                <p>{region?.text}</p>
                {region?.observations.map((item) => (
                  <section key={item.observation_id}>
                    <p>{item.text}</p>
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
              </article>
            </div>
            </>
          )}
          <details ref={fullReport}>
            <summary>完整报告、补拍和版本</summary>
            <pre>{report.report.full_text}</pre>
            <pre>{JSON.stringify(report.provenance, null, 2)}</pre>
            <pre>{JSON.stringify(report.diagnostic, null, 2)}</pre>
          </details>
        </>
      )}
    </section>
  );
}
