import { useEffect, useRef, useState } from "react";

export type ExplainedObservation = {
  observation_id: string;
  region_code: string;
  subregion: string;
  side: string;
  feature: string;
  appearance: string;
  reference: string | null;
  evidence: { photo_id: string; view: string; subregion: string }[];
};
type Knowledge = {
  knowledge_id: string;
  revision: number;
  role: "position" | "term";
  text: string;
  citations: { source_id: string; locator: string }[];
};
type Explanation = ExplainedObservation & {
  request_id: string;
  status: "matched" | "unavailable";
  release_version: string | null;
  notice: string;
  uncertainty_codes: string[];
  limitations: string[];
  knowledge: Knowledge[];
  general_guidance?: {
    factors: string;
    improvement: string;
    personal_cause_confirmed: false;
    source_title: string;
    source_sha256: string;
    review_status: string;
    boundary: string;
  };
  plain_language?: {
    explanation_id: string;
    revision: number;
    meaning: string;
    scope: string;
    general_limitations: string[];
    binding: ExplainedObservation & {
      request_id: string;
      uncertainty_codes: string[];
      limitations: string[];
    };
  };
};
const evidenceViews: Record<string, string> = {
  front: "正面", left_oblique: "左斜侧", right_oblique: "右斜侧",
  left_profile: "左侧面", right_profile: "右侧面", unknown: "视角未知",
};
const uncertaintyLabels: Record<string, string> = {
  candidate_only: "仅为模型候选",
  light_sensitive: "受光照影响",
  perspective_sensitive: "受视角影响",
  occluded: "存在遮挡",
  low_detail: "局部细节不足",
  mirror_unknown: "镜像方向未知",
  conflicting_views: "视角证据存在冲突",
};
const limitationLabels: Record<string, string> = {
  assessment_incomplete: "本次候选评估未完成，保留有效局部观察",
  missing_view: "缺少所需视角或对应能力",
  occluded: "存在遮挡",
  low_detail: "局部细节不足",
  quality_limited: "照片质量受限",
  orientation_unknown: "方向未知",
  view_conflict: "视角声明冲突",
  conflicting_views: "视角证据存在冲突",
  face_unknown: "人脸可评估性未知",
};
function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
function strings(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(item => typeof item === "string");
}
function validPlainLanguage(value: Record<string, unknown>): boolean {
  if (!("plain_language" in value)) return true; // Legacy package, without prose.
  const plain = value.plain_language;
  if (!record(plain) || typeof plain.explanation_id !== "string" || !plain.explanation_id ||
    !Number.isInteger(plain.revision) || Number(plain.revision) < 1 ||
    ![plain.meaning, plain.scope].every(text => typeof text === "string" && text.trim().length > 0 && text.length <= 2000) ||
    !strings(plain.general_limitations) || plain.general_limitations.length === 0 || plain.general_limitations.length > 8 ||
    !plain.general_limitations.every(text => text.trim().length > 0 && text.length <= 2000) || !record(plain.binding)) return false;
  const binding = plain.binding;
  const fields = ["request_id", "observation_id", "region_code", "subregion", "side", "feature", "appearance", "reference"];
  return fields.every(key => binding[key] === value[key]) &&
    ["evidence", "uncertainty_codes", "limitations"].every(key => JSON.stringify(binding[key]) === JSON.stringify(value[key]));
}
function matches(value: unknown, observation: ExplainedObservation, requestId: string): value is Explanation {
  if (!record(value) || value.request_id !== requestId ||
    !["matched", "unavailable"].includes(String(value.status))) return false;
  const fields = ["observation_id", "region_code", "subregion", "side", "feature", "appearance", "reference"] as const;
  if (!fields.every(field => value[field] === observation[field])) return false;
  if (!Array.isArray(value.evidence) || value.evidence.length !== observation.evidence.length ||
    !value.evidence.every((item, index) => record(item) &&
      ["photo_id", "view", "subregion"].every(key => item[key] === observation.evidence[index][key as keyof ExplainedObservation["evidence"][number]]))) return false;
  if (typeof value.notice !== "string" || !strings(value.uncertainty_codes) || !strings(value.limitations) ||
    !(value.release_version === null || typeof value.release_version === "string") || !Array.isArray(value.knowledge)) return false;
  if (value.status === "unavailable") return value.knowledge.length === 0;
  if ('general_guidance' in value) {
    const guidance = value.general_guidance;
    if (!record(guidance) || guidance.personal_cause_confirmed !== false ||
      !['factors','improvement','source_title','source_sha256','review_status','boundary'].every(key =>
        typeof guidance[key] === 'string' && guidance[key].length > 0 && guidance[key].length <= 2000)) return false;
  }
  return validPlainLanguage(value) && typeof value.release_version === "string" && value.knowledge.length === 2 &&
    new Set(value.knowledge.map(item => record(item) ? item.role : null)).size === 2 &&
    value.knowledge.every(item => record(item) && ["position", "term"].includes(String(item.role)) &&
      typeof item.knowledge_id === "string" && Number.isInteger(item.revision) &&
      typeof item.text === "string" && item.text.length <= 500 && Array.isArray(item.citations) &&
      item.citations.length > 0 && item.citations.every(citation => record(citation) &&
        typeof citation.source_id === "string" && typeof citation.locator === "string"));
}

export default function ObservationExplanation({ session, requestId, observation }: {
  session: { id: string; token: string };
  requestId: string;
  observation: ExplainedObservation;
}) {
  const [state, setState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [data, setData] = useState<Explanation | null>(null);
  const pending = useRef<AbortController | null>(null);
  const generation = useRef(0);
  useEffect(() => {
    setState("idle");
    setData(null);
    return () => {
      generation.current += 1;
      pending.current?.abort();
    };
  }, [session.id, session.token, requestId, observation.observation_id]);

  async function read() {
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    const current = ++generation.current;
    setData(null);
    setState("loading");
    try {
      const response = await fetch(`/api/v1/live/sessions/${encodeURIComponent(session.id)}/explanations?` +
        new URLSearchParams({ observation_id: observation.observation_id }), {
        headers: { Authorization: "Bearer " + session.token }, cache: "no-store", signal: controller.signal,
      });
      if (!response.ok) throw new Error("EXPLANATION_UNAVAILABLE");
      const value: unknown = await response.json();
      if (controller.signal.aborted || current !== generation.current) return;
      if (!matches(value, observation, requestId)) throw new Error("EXPLANATION_UNAVAILABLE");
      setData(value);
      setState("ready");
    } catch {
      if (!controller.signal.aborted && current === generation.current) setState("error");
    }
  }

  return <div className="observation-explanation">
    <button onClick={read} disabled={state === "loading"}>
      {state === "idle" ? "查看解释" : state === "loading" ? "正在读取解释…" : "重新读取解释"}
    </button>
    {state !== "idle" && <section aria-label="本次观察的知识解释" aria-live="polite" aria-busy={state === "loading"}>
      <h4>知识解释</h4>
      {state === "loading" && <p>正在读取当前观察的本地解释…</p>}
      {state === "error" && <p>解释暂缺。本地解释暂时无法读取，可稍后重新读取。原观察保持不变。</p>}
      {data?.status === "unavailable" && <p>解释暂缺。当前观察尚无可用的获准解释，原观察保持不变。</p>}
      {data?.status === "matched" && <>
        <p>{data.general_guidance ? '以下是与本次候选观察对应的一般资料，不是个人病因判断或治疗方案。' : '以下仅解释本次候选观察的项目用语。'}</p>
        {data.plain_language ? <>
          <h5>什么意思</h5>
          <p>{data.plain_language.meaning}</p>
          {data.general_guidance && <>
            <h5>可能涉及哪些因素</h5><p>{data.general_guidance.factors}</p>
            <h5>可以怎样进一步改善或了解</h5><p>{data.general_guidance.improvement}</p>
          </>}
          <h5>依据哪里</h5>
          <p>本次候选观察引用了以下照片，视角按原报告记录显示。</p>
          <ul>{data.evidence.map(entry => <li key={entry.photo_id}>
            {entry.photo_id} · {evidenceViews[entry.view] ?? "视角详见原报告"}
          </li>)}</ul>
          <h5>有哪些局限</h5>
          <p>{data.plain_language.scope}</p>
          <ul>{data.plain_language.general_limitations.map((text, index) => <li key={index}>{text}</li>)}</ul>
        </> : <dl>{data.knowledge.map(item => <div key={item.knowledge_id}>
          <dt>{item.role === "position" ? "观察位置" : "外观术语"}</dt><dd>{item.text}</dd>
        </div>)}</dl>}
        <details><summary>知识版本与出处</summary>
          <p>知识版本：{data.release_version}</p>
          {data.general_guidance && <><p>来源：{data.general_guidance.source_title}</p><p>核查方式：AI编辑核查；仅限本地使用</p></>}
          {data.plain_language && <p>解释文案：{data.plain_language.explanation_id} · 修订 {data.plain_language.revision}</p>}
          {data.knowledge.map(item => <div key={item.knowledge_id}>
            <p>{item.knowledge_id} · 修订 {item.revision}</p>
            <ul>{item.citations.map((citation, index) => <li key={index}>
              {citation.source_id === "PROJ-B1-001" ? "美见项目词表" : citation.source_id === "PROJ-B1-002" ? "美见视觉契约" : citation.source_id === "DOC33-LOCAL" ? "面部缺陷清单补充文档" : "知识来源"}
              {" · "}{citation.locator}
            </li>)}</ul>
          </div>)}
        </details>
      </>}
      {data && <div className="explanation-limits">
        <p>不确定性：{data.uncertainty_codes.map(code => uncertaintyLabels[code] ?? "其他不确定性，详见原报告").join("、") || "详见原报告"}</p>
        {data.limitations.length > 0 && <p>局部限制：{data.limitations.map(code => limitationLabels[code] ?? "其他局部限制，详见原报告").join("、")}</p>}
        <p>{data.notice}</p>
      </div>}
    </section>}
  </div>;
}
