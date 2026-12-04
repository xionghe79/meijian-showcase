import { useEffect, useRef, useState } from 'react';

type Session = { id: string; token: string };
type Prepared = { revision: number; challenge: string };
export type MockReport = {
  source: 'mock'; remote_api_called: false; execution_count: number;
  regions: { code: string; title: string; status: 'observed' | 'partial' | 'empty' | 'unknown'; photo: number }[];
};

async function api(path: string, session?: Session, options: RequestInit = {}) {
  const response = await fetch('/api/v1/mock/sessions' + (session ? '/' + session.id : '') + path, {
    ...options,
    headers: { ...(session ? { Authorization: 'Bearer ' + session.token } : {}), ...options.headers },
    cache: 'no-store',
  });
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'LOCAL_REQUEST_FAILED');
  return body;
}

export default function MockFlow({ files, onReport }: { files: (File | undefined)[]; onReport: (report: MockReport | null) => void }) {
  const session = useRef<Session | undefined>(undefined);
  const generation = useRef(0);
  const [executeConsent, setExecuteConsent] = useState(false);
  const [prepared, setPrepared] = useState<Prepared>();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('选择两张照片后，可验证本机 Mock 接口流程。');

  useEffect(() => {
    generation.current += 1;
    setPrepared(undefined);
    setExecuteConsent(false);
    setBusy(false);
    setMessage('当前照片尚未提交至本机 Mock 接口。');
    onReport(null);
    const previous = session.current;
    session.current = undefined;
    if (previous) void api('', previous, { method: 'DELETE' }).catch(() => {});
    return () => {
      generation.current += 1;
      const current = session.current;
      session.current = undefined;
      if (current) void api('', current, { method: 'DELETE' }).catch(() => {});
    };
  }, [files]);

  async function prepare() {
    const current = generation.current;
    setBusy(true);
    let created: Session | undefined;
    try {
      if (session.current) await api('', session.current, { method: 'DELETE' });
      created = await api('', undefined, { method: 'POST' });
      if (!created) throw new Error('SESSION_CREATE_FAILED');
      if (current !== generation.current) {
        await api('', created, { method: 'DELETE' });
        return;
      }
      session.current = created;
      for (let slot = 0; slot < 2; slot += 1) {
        await api('/photos/' + slot, created, { method: 'PUT', body: files[slot] });
      }
      const result = await api('/prepare', created, { method: 'POST' });
      if (current !== generation.current) {
        await api('', created, { method: 'DELETE' });
        return;
      }
      setPrepared({ revision: result.revision, challenge: result.challenge });
      setExecuteConsent(false);
      setMessage('两张照片已在本机内存准备完成。服务为本机 Mock，用途为流程验证，费用为 0。');
    } catch (error) {
      if (created) void api('', created, { method: 'DELETE' }).catch(() => {});
      if (current === generation.current) setMessage(error instanceof Error ? error.message : 'LOCAL_REQUEST_FAILED');
    } finally {
      if (current === generation.current) setBusy(false);
    }
  }

  async function execute() {
    if (!prepared || !session.current) return;
    const current = generation.current;
    const active = session.current;
    setBusy(true);
    try {
      await api('/execute', active, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...prepared, confirmed: executeConsent }) });
      const report: MockReport = await api('/report', active);
      if (current !== generation.current) return;
      onReport(report);
      setExecuteConsent(false);
      setMessage(`本机 Mock 报告已读取，包含 ${report.regions.length} 个演示部位。本会话模拟执行 ${report.execution_count} 次，真实模型调用 0 次。`);
    } catch (error) {
      if (current === generation.current) setMessage(error instanceof Error ? error.message : 'LOCAL_REQUEST_FAILED');
    } finally {
      if (current === generation.current) setBusy(false);
    }
  }

  return <section className="mock-flow" aria-label="本地 Mock 接口流程">
    <h2>本地接口验证 · Mock</h2>
    <p>点击上传即按照片使用授权进行本机内存处理。</p>
    <button disabled={busy || files.some(file => !file)} onClick={prepare}>上传到本机并准备</button>
    {prepared && <><label><input type="checkbox" checked={executeConsent} disabled={busy} onChange={event => setExecuteConsent(event.target.checked)} />确认本次执行，本机 Mock／2 张照片／费用 0／固定演示结果。</label><button disabled={busy || !executeConsent} onClick={execute}>执行本次 Mock</button></>}
    <p role="status">{busy ? '正在处理本机请求…' : message}</p>
  </section>;
}
