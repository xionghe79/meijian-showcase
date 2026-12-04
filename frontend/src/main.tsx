import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import "./workspace.css";
import LiveFlow from "./LiveFlow";

type Photo = { url: string; name: string };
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
  const [files, setFiles] = useState<(File | undefined)[]>([undefined, undefined]);
  const [photos, setPhotos] = useState<(Photo | undefined)[]>([undefined, undefined]);
  const photoRefs = useRef(photos);
  const [activePhoto, setActivePhoto] = useState(0);
  const [compare, setCompare] = useState(false);
  const [zoom, setZoom] = useState(100);
  const [message, setMessage] = useState("");
  useEffect(() => () => {
    photoRefs.current.forEach(photo => photo && URL.revokeObjectURL(photo.url));
  }, []);
  function choosePhoto(file: File | undefined, slot: number) {
    if (!file) return;
    if (!["image/jpeg", "image/png"].includes(file.type) || file.size > 8 * 1024 * 1024) {
      setMessage("请选择 8 MiB 以内的 JPEG 或 PNG 照片。");
      return;
    }
    const previous = photoRefs.current[slot];
    if (previous) URL.revokeObjectURL(previous.url);
    const next = [...photoRefs.current];
    next[slot] = {url: URL.createObjectURL(file), name: file.name};
    photoRefs.current = next;
    setPhotos(next);
    setFiles(previous => previous.map((old, index) => index === slot ? file : old));
    setActivePhoto(slot);
    setZoom(100);
    setMessage("照片已在浏览器预览，分析前请核对照片信息。");
  }
  function clear() {
    photoRefs.current.forEach(photo => photo && URL.revokeObjectURL(photo.url));
    photoRefs.current = [undefined, undefined];
    setPhotos([undefined, undefined]);
    setFiles([undefined, undefined]);
    setActivePhoto(0);
    setCompare(false);
    setZoom(100);
    setMessage("本次照片与分析会话已清空。");
  }
  return (
    <div className="app showcase-app clean-app">
      <header className="topbar">
        <a className="brand" href="/">美见<span>MEIJIAN</span></a>
        <span className="workspace-name">面部分析助手</span>
        <button className="clear-photos" onClick={clear}>清空照片</button>
      </header>
      <main>
        <div className="workspace-hero"><div><h1>看见细节，理解自己。</h1>
          <p>选择两张照片，开始本次面部观察。</p></div></div>
        <div className="analysis-setup">
          <section className="viewer" aria-label="照片查看器">
            <div className="panel-header">
              <div>
                <h2>照片与依据</h2>
                <span>
                  本地预览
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

          <LiveFlow files={files} />
        </div>
        <footer className="workspace-footer"><span>美见 MEIJIAN</span><span>观察结果供了解与参考，不作医学诊断。</span></footer>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
