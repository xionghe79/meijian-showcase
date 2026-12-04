import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import regionNames from "./regions.json";
import "./style.css";
import MockFlow, { type MockReport } from "./MockFlow";
import LiveFlow from "./LiveFlow";

type Status = "observed" | "partial" | "empty" | "unknown";
type Photo = { url: string; name: string };
const statusLabels: Record<Status, string> = {
  observed: "有候选观察",
  partial: "局部受限",
  empty: "未返回候选",
  unknown: "无法确定",
};
const groups = ["额眉", "眼周", "鼻部", "面颊", "口周", "下巴与侧脸"];
function groupFor(title: string) {
  if (/额|眉|内 C|颞|太阳穴/.test(title)) return "额眉";
  if (/眼|睑/.test(title)) return "眼周";
  if (/鼻唇沟|颊|纹理/.test(title)) return "面颊";
  if (/鼻/.test(title)) return "鼻部";
  if (/唇|口|人中|木偶/.test(title)) return "口周";
  return "下巴与侧脸";
}
const regions = Object.entries(regionNames).map(([code, title], index) => ({
  code,
  title,
  group: groupFor(title),
  status: (
    [
      "observed",
      "observed",
      "partial",
      "empty",
      "observed",
      "unknown",
    ] as Status[]
  )[index % 6],
  photo: index % 2,
}));
type Region = (typeof regions)[number];
const examples: Record<string, string> = {
  B04: "鼻翼根部与邻近鼻唇交接处存在可辨的局部轮廓。",
  CHEEK: "上颊局部可辨认出一段圆缓轮廓。",
  PHILTRUM: "鼻下至上唇之间可辨认出中央纵沟的局部轮廓。",
  INNER_C: "斜侧视角下，可连续追踪眉弓鼻侧至鼻根的局部皮肤过渡。",
};

function PhotoViewer({
  photo,
  index,
  zoom,
}: {
  photo?: Photo;
  index: number;
  zoom: number;
}) {
  const area = useRef<HTMLDivElement>(null);
  const drag = useRef<{
    x: number;
    y: number;
    left: number;
    top: number;
  } | null>(null);
  useEffect(() => {
    area.current?.scrollTo(0, 0);
  }, [photo?.url, index]);
  return (
    <div
      className="photo-canvas"
      ref={area}
      onPointerDown={(event) => {
        if (!photo || event.button !== 0) return;
        const node = event.currentTarget;
        drag.current = {
          x: event.clientX,
          y: event.clientY,
          left: node.scrollLeft,
          top: node.scrollTop,
        };
        node.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        if (!drag.current) return;
        event.currentTarget.scrollLeft =
          drag.current.left - event.clientX + drag.current.x;
        event.currentTarget.scrollTop =
          drag.current.top - event.clientY + drag.current.y;
      }}
      onPointerUp={() => {
        drag.current = null;
      }}
      onPointerCancel={() => {
        drag.current = null;
      }}
    >
      {photo ? (
        <img
          draggable={false}
          src={photo.url}
          alt={`P0${index + 1} 本地预览`}
          style={{
            width: `${zoom}%`,
            maxWidth: "none",
            height: zoom === 100 ? "100%" : "auto",
          }}
        />
      ) : (
        <div className="placeholder">
          <span className="photo-symbol">▧</span>
          <strong>P0{index + 1} · 照片待选择</strong>
          <p>选择照片后可缩放、平移查看</p>
          <small>本地照片预览</small>
        </div>
      )}
    </div>
  );
}

function App() {
  const [live, setLive] = useState(false);
  const [files, setFiles] = useState<(File | undefined)[]>([
    undefined,
    undefined,
  ]);
  const [serverReport, setServerReport] = useState<MockReport | null>(null);
  const [selected, setSelected] = useState<Region>(regions[0]);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const [photos, setPhotos] = useState<(Photo | undefined)[]>([
    undefined,
    undefined,
  ]);
  const photoRefs = useRef(photos);
  const [activePhoto, setActivePhoto] = useState(0);
  const [compare, setCompare] = useState(false);
  const [zoom, setZoom] = useState(100);
  const [evidence, setEvidence] = useState(false);
  const [scenario, setScenario] = useState("report");
  const [technical, setTechnical] = useState(false);
  const [message, setMessage] = useState("");
  const [overview, setOverview] = useState(true);
  const heading = useRef<HTMLHeadingElement>(null);
  const displayedRegions = serverReport
    ? serverReport.regions.map((region) => ({
        ...region,
        group: groupFor(region.title),
      }))
    : regions;

  useEffect(
    () => () => {
      photoRefs.current.forEach(
        (photo) => photo && URL.revokeObjectURL(photo.url),
      );
    },
    [],
  );

  function replacePhotos(next: (Photo | undefined)[]) {
    photoRefs.current = next;
    setPhotos(next);
  }
  function choosePhoto(file: File | undefined, slot: number) {
    if (!file) return;
    if (
      !["image/jpeg", "image/png"].includes(file.type) ||
      file.size > 8 * 1024 * 1024
    ) {
      setMessage("请选择 8 MiB 以内的 JPEG 或 PNG 照片。");
      return;
    }
    const previous = photoRefs.current[slot];
    if (previous) URL.revokeObjectURL(previous.url);
    const next = [...photoRefs.current];
    next[slot] = { url: URL.createObjectURL(file), name: file.name };
    replacePhotos(next);
    setFiles((previous) =>
      previous.map((old, index) => (index === slot ? file : old)),
    );
    setActivePhoto(slot);
    setZoom(100);
    setEvidence(false);
    setMessage(
      live
        ? "照片已在浏览器预览，真实分析需重新准备。"
        : "照片已在浏览器内预览。下方仍为固定演示结果，与所选照片无关联。",
    );
  }
  function clear() {
    setFiles([undefined, undefined]);
    setServerReport(null);
    photoRefs.current.forEach(
      (photo) => photo && URL.revokeObjectURL(photo.url),
    );
    replacePhotos([undefined, undefined]);
    setEvidence(false);
    setZoom(100);
    setCompare(false);
    setActivePhoto(0);
    setMessage(
      live
        ? "本次照片与真实分析会话已清空。"
        : "本地照片预览已清空，演示数据继续保留。",
    );
  }
  function showRegion(region: Region) {
    setSelected(region);
    setEvidence(false);
    heading.current?.focus();
  }
  const visible = displayedRegions.filter(
    (region) =>
      `${region.title} ${region.code}`
        .toLowerCase()
        .includes(query.toLowerCase()) &&
      (filter === "all" || region.status === filter),
  );
  const counts = Object.entries(statusLabels).map(([status, title]) => ({
    status,
    title,
    count: displayedRegions.filter((region) => region.status === status).length,
  }));

  if (new URLSearchParams(window.location.search).get('demo') === '1') return (
    <div className="app">
      <header className="topbar"><a className="brand" href="/">美见<span>MEIJIAN</span></a>
        <span className="demo-badge">求职展示 · 合成数据 · 零模型调用</span></header>
      <main><p>此入口演示报告、解释、背景与追问的实际本地接口，预置结果不证明视觉识别准确性。</p>
        <LiveFlow files={files} demo />
        <a href="/">返回上传与界面演示</a>
      </main>
    </div>
  );

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#overview" onClick={() => setOverview(true)}>
          美见<span>MEIJIAN</span>
        </a>
        <span className="workspace-name">面部观察工作台</span>
        <div className="header-actions">
          <span className="demo-badge">
            {live ? "本地实验 · v28 真实链路" : "交互原型 · 演示数据"}
          </span>
          <button onClick={clear}>清空照片</button>
        </div>
      </header>
      <main>
        <div className="page-heading">
          <div>
            <p className="eyebrow">本地实验工作台</p>
            <h1>看见细节，理解依据。</h1>
            <p>
              {live
                ? "从整体观察到局部证据，查看本次实际结果。"
                : "从整体观察到局部证据，逐一查看本次演示。"}
            </p>
          </div>
          <label className="scenario" hidden={live}>
            演示场景
            <select
              value={scenario}
              onChange={(event) => {
                setScenario(event.target.value);
                setEvidence(false);
              }}
            >
              <option value="report">部分结果报告</option>
              <option value="failure">执行失败</option>
              <option value="empty">尚未生成报告</option>
            </select>
          </label>
        </div>
        <div className="demo-notice">
          <p><a href="/?demo=1">一键体验完整合成报告（无需照片或密钥）</a></p>
          {live
            ? "真实模式使用后端发布结果。每次发送前核对照片、服务、用途与费用。"
            : "固定 Mock 数据用于体验界面。照片可在明确同意后提交至本机内存，尚未进行识别。"}
        </div>
        <section className="mock-flow">
          <label>
            接口模式
            <select
              value={live ? "live" : "mock"}
              onChange={(event) => {
                setLive(event.target.value === "live");
                setEvidence(false);
                setMessage("");
              }}
            >
              <option value="mock">本地 Mock 演示</option>
              <option value="live">v28 真实分析</option>
            </select>
          </label>
        </section>
        {live && <LiveFlow files={files} />}
        {!live && <MockFlow files={files} onReport={setServerReport} />}
        <div hidden={live}>
          {serverReport && (
            <p className="demo-notice">
              当前状态来自本机 Mock 接口报告，照片未进行识别。
            </p>
          )}
          <section className="summary" id="overview" aria-label="整体小结">
            <div className="summary-heading">
              <div>
                <span className="small-label">整体小结</span>
                <h2>
                  {scenario === "report"
                    ? "部分观察可供查看"
                    : scenario === "failure"
                      ? "本次演示报告未生成"
                      : "准备好照片，从这里开始"}
                </h2>
              </div>
              <button
                onClick={() => setOverview(!overview)}
                aria-expanded={overview}
              >
                {overview ? "收起小结 −" : "展开小结 +"}
              </button>
            </div>
            {overview && (
              <>
                {scenario === "report" ? (
                  <>
                    <p className="summary-copy">
                      本演示包含 34
                      个部位。局部受限可与已有观察同时存在，未返回候选不代表正常。
                    </p>
                    <div className="stats">
                      {counts.map((item) => (
                        <button
                          key={item.status}
                          className={`stat ${filter === item.status ? "chosen" : ""}`}
                          onClick={() =>
                            setFilter(
                              filter === item.status ? "all" : item.status,
                            )
                          }
                        >
                          <span className={`dot ${item.status}`} />
                          {item.title}
                          <strong>
                            {item.count}
                            <small>部位</small>
                          </strong>
                        </button>
                      ))}
                    </div>
                  </>
                ) : (
                  <p className="summary-copy">
                    {scenario === "failure"
                      ? "演示错误 MODEL_OUTPUT_INVALID · candidate_contract。请查看技术详情，重新发送需重新确认。"
                      : "先选择照片体验查看操作，也可切回报告场景浏览固定演示内容。"}
                  </p>
                )}
              </>
            )}
          </section>
        </div>
        <div className={live ? "workbench live-workbench" : "workbench"}>
          <aside className="navigation" hidden={live}>
            <div className="nav-title">
              <h2>部位导航</h2>
              <span>{regions.length}</span>
            </div>
            <label className="search">
              <span>⌕</span>
              <input
                aria-label="搜索部位"
                placeholder="搜索名称或编号"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </label>
            <select
              aria-label="筛选部位状态"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
            >
              <option value="all">全部状态</option>
              {Object.entries(statusLabels).map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </select>
            <div className="region-list">
              {groups.map((group) => {
                const items = visible.filter(
                  (region) => region.group === group,
                );
                return (
                  items.length > 0 && (
                    <section key={group}>
                      <h3>
                        {group}
                        <span>{items.length}</span>
                      </h3>
                      {items.map((region) => (
                        <button
                          key={region.code}
                          className={`region ${selected.code === region.code ? "active" : ""}`}
                          onClick={() => showRegion(region)}
                          aria-pressed={selected.code === region.code}
                        >
                          <span>{region.title}</span>
                          <span
                            className={`dot ${region.status}`}
                            aria-label={statusLabels[region.status]}
                          />
                        </button>
                      ))}
                    </section>
                  )
                );
              })}
              {visible.length === 0 && (
                <p className="no-results">
                  没有匹配部位
                  <button
                    onClick={() => {
                      setQuery("");
                      setFilter("all");
                    }}
                  >
                    重置筛选
                  </button>
                </p>
              )}
            </div>
          </aside>
          <section className="viewer" aria-label="照片查看器">
            <div className="panel-header">
              <div>
                <h2>照片与依据</h2>
                <span>
                  {evidence
                    ? `演示引用 · ${selected.title} · P0${activePhoto + 1}`
                    : "本地预览"}
                </span>
              </div>
              <button
                aria-pressed={compare}
                onClick={() => setCompare(!compare)}
              >
                {compare ? "单图查看" : "双图并排"}
              </button>
            </div>
            <div className="photo-tabs">
              {[0, 1].map((index) => (
                <button
                  key={index}
                  className={activePhoto === index ? "selected" : ""}
                  onClick={() => {
                    setActivePhoto(index);
                    setEvidence(false);
                    setZoom(100);
                  }}
                >
                  P0{index + 1}
                  <span>{index === 0 ? "正面目标" : "补充视角"}</span>
                </button>
              ))}
            </div>
            <div className={`canvases ${compare ? "compare" : ""}`}>
              {compare ? (
                [0, 1].map((index) => (
                  <PhotoViewer
                    key={index}
                    photo={photos[index]}
                    index={index}
                    zoom={zoom}
                  />
                ))
              ) : (
                <PhotoViewer
                  photo={photos[activePhoto]}
                  index={activePhoto}
                  zoom={zoom}
                />
              )}
            </div>
            <div className="zoom-controls">
              <button
                aria-label="缩小"
                onClick={() => setZoom(Math.max(50, zoom - 25))}
              >
                −
              </button>
              <output aria-label="缩放比例">{zoom}%</output>
              <button
                aria-label="放大"
                onClick={() => setZoom(Math.min(300, zoom + 25))}
              >
                +
              </button>
              <button onClick={() => setZoom(100)}>适应窗口</button>
              <span>放大后拖动查看</span>
            </div>
            <div className="photo-inputs">
              {[0, 1].map((index) => (
                <label key={index} className="photo-input">
                  <span>
                    P0{index + 1}
                    <strong>{photos[index] ? "更换照片" : "选择照片"}</strong>
                  </span>
                  <small>
                    {photos[index]
                      ? "已选择 · 仅本地预览"
                      : "JPEG / PNG · ≤ 8 MiB"}
                  </small>
                  <input
                    aria-label={`选择 P0${index + 1} 照片`}
                    type="file"
                    accept="image/jpeg,image/png"
                    onChange={(event) => {
                      choosePhoto(event.target.files?.[0], index);
                      event.target.value = "";
                    }}
                  />
                </label>
              ))}
            </div>
            <p role="status" className="feedback">
              {message ||
                "照片保留在当前浏览器页面，清空或关闭页面后释放预览。"}
            </p>
          </section>
          <aside className="details" aria-label="部位详情" hidden={live}>
            <div className="panel-header">
              <h2>观察详情</h2>
              <span className="small-label">MOCK</span>
            </div>
            {scenario === "report" ? (
              <>
                <div className="detail-title">
                  <span className="code">{selected.code}</span>
                  <h2 ref={heading} tabIndex={-1}>
                    {selected.title}
                  </h2>
                  <span className={`status-pill ${selected.status}`}>
                    {statusLabels[selected.status]}
                  </span>
                </div>
                <section className="detail-section">
                  <h3>本次演示观察</h3>
                  <p>
                    {selected.status === "empty"
                      ? "本次未返回候选观察。此状态不代表正常。"
                      : selected.status === "unknown"
                        ? "当前演示条件不足，无法形成该部位的观察结论。"
                        : examples[selected.code] ||
                          `演示记录中，${selected.title}存在一处可辨的局部外观。具体表现需由实际分析结果提供。`}
                  </p>
                  {["observed", "partial"].includes(selected.status) && (
                    <button
                      className="evidence-button"
                      onClick={() => {
                        setActivePhoto(selected.photo);
                        setCompare(false);
                        setZoom(100);
                        setEvidence(true);
                      }}
                    >
                      ▧ 查看演示引用 P0{selected.photo + 1}
                      <span>↗</span>
                    </button>
                  )}
                  <small>演示引用只验证切换操作，与本地照片内容无关联。</small>
                </section>
                <section className="detail-section">
                  <h3>限制与不确定性</h3>
                  <p>
                    {selected.status === "partial"
                      ? "演示局部细节不足，已有候选仅覆盖部分范围。"
                      : selected.status === "unknown"
                        ? "所需视角或局部能力缺失，原因以实际报告为准。"
                        : "当前条目为固定示例，视觉准确性尚未验证。"}
                  </p>
                </section>
                <section className="retake">
                  <h3>补拍指导 · 演示</h3>
                  <p>
                    {["partial", "unknown"].includes(selected.status)
                      ? "在均匀光线下补充清楚的目标视角，保持表情放松并完整露出局部。"
                      : "此演示条目没有补拍要求。"}
                  </p>
                </section>
              </>
            ) : (
              <div className="detail-empty">
                <span>{scenario === "failure" ? "!" : "○"}</span>
                <h3>{scenario === "failure" ? "执行失败" : "等待报告"}</h3>
                <p>
                  {scenario === "failure"
                    ? "报告未发布。展开技术详情查看演示诊断。"
                    : "选择报告演示场景，体验部位与证据联动。"}
                </p>
              </div>
            )}
          </aside>
        </div>
        <section className="technical" hidden={live}>
          <button
            aria-expanded={technical}
            onClick={() => setTechnical(!technical)}
          >
            <span>技术详情与版本</span>
            <span>{technical ? "收起 −" : "展开 +"}</span>
          </button>
          {technical && (
            <dl>
              <dt>数据来源</dt>
              <dd>固定 Mock 演示</dd>
              <dt>参考契约</dt>
              <dd>meijian.vision.v28 · 34 部位名称快照</dd>
              <dt>真实模型调用</dt>
              <dd>0 次</dd>
              <dt>实际模型版本</dt>
              <dd>未知</dd>
              {scenario === "failure" && (
                <>
                  <dt>演示错误</dt>
                  <dd>MODEL_OUTPUT_INVALID · candidate_contract</dd>
                </>
              )}
            </dl>
          )}
        </section>
        <footer>
          <span>美见 · 本地交互原型</span>
          <span>观察为模型候选，不作医学诊断或治疗建议。</span>
        </footer>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
