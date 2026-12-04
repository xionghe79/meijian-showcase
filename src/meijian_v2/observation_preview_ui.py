"""Local read-only display of existing observation results; no analysis or IO."""

import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
import weakref

from .face_observation_pilot import PILOT_REGIONS
from .observation_preview import NOTICE, ObservationPreviewError, project_observation_preview

STATUS = {"draft_available": "已取得未审阅草稿", "no_result": "未取得观察结果", "failed": "本次处理失败"}
VISIBILITY = {"clear": "清楚可见", "partial": "部分可见", "not_visible": "不可见",
    "unable_to_assess": "无法评估"}
ADDITIONAL_VIEW = {"needed": "模型认为需补充视角", "not_needed": "模型认为不需要（不构成无需补拍结论）",
    "unknown": "模型无法确定"}


def _format(preview):
    p = preview.provenance
    lines = ["证据状态：" + preview.evidence_status + "（未通过严格照片证据校验）",
        "关联匿名图号：" + (preview.photo_id or "未取得；不补造照片证据"),
        "稳定错误码：" + (preview.error_code or "无"), "失败阶段：" + (preview.failure_phase or "无"),
        "结果真实调用标记：" + ("是" if preview.remote_api_called else "否") + "；本次预览新增调用：0",
        "模型请求标识：" + (p.requested_model or "未知"), "实际模型版本：" + (p.resolved_model_revision or "未知"),
        "Prompt 版本：" + (p.prompt_version or "未知"), "预处理版本：" + (p.preprocess_version or "未知"),
        "校验器版本：" + (p.validator_version or "未知")]
    for item in preview.regions:
        lines.extend(["", item.region_code + " " + PILOT_REGIONS[item.region_code]])
        if item.status != "returned":
            lines.extend(["本次处理失败，未取得部位观察。" if item.status == "failed" else "未取得观察结果。",
                "未取得补充视角意见；不补造观察、限制或补拍要求。"])
            continue
        lines.append("模型可见性意见：" + VISIBILITY[item.visibility] + f"（{item.visibility}）")
        if item.text_status == "hidden":
            lines.append("外观草稿与局限/不确定性：文字未启用显示。")
        else:
            lines.extend(["外观草稿（未审阅）：" + (item.description or "模型未提供可见外观描述。"),
                "局限/不确定性（未审阅）：" + item.uncertainty])
        lines.append("补充视角意见：" + ADDITIONAL_VIEW[item.additional_view] + f"（{item.additional_view}）")
    return "\n".join(lines)


class ObservationPreviewWindow:
    """Only retain a projected snapshot, never the source result or secret strings."""

    def __init__(self, root):
        self.root, self.preview, self._closed = root, None, False
        self.output = self.status = self.notice = self.close_button = None
        owner = weakref.ref(self)
        def callback_error(*args):
            app = owner()
            if app is not None and not app._closed:
                app._fail("OBSERVATION_PREVIEW_DISPLAY_FAILED")
        def destroyed(event):
            app = owner()
            if app is not None and event.widget is app.root:
                app._closed, app.preview = True, None
                app.output = app.status = app.notice = app.close_button = None
        def resized(event):
            app = owner()
            if app is not None and not app._closed and event.widget is app.root and app.notice is not None:
                app.notice.configure(wraplength=max(200, event.width - 40))
        try:
            root.title("美见 V2 · 未审阅观察预览")
            root.geometry("1000x760")
            root.minsize(760, 560)
            root.protocol("WM_DELETE_WINDOW", self.close)
            root.report_callback_exception = callback_error
            root.bind("<Destroy>", destroyed, add="+")
            root.bind("<Configure>", resized, add="+")
            header = ttk.Frame(root, padding=(20, 16, 20, 8))
            header.pack(fill="x")
            ttk.Label(header, text="四部位观察 · 未审阅草稿", font=("Microsoft YaHei UI", 18, "bold")).pack(anchor="w")
            self.notice = ttk.Label(header, text="unreviewed_model_draft\n" + NOTICE,
                wraplength=940, foreground="#79552d", padding=(0, 8))
            self.notice.pack(fill="x")
            footer = ttk.Frame(root, padding=(20, 8, 20, 16))
            footer.pack(side="bottom", fill="x")
            self.close_button = ttk.Button(footer, text="关闭并清空", command=self.close)
            self.close_button.pack(side="right")
            ttk.Label(footer, text="仅本机只读预览；不保存结果，不新增模型调用。").pack(side="left")
            self.status = ttk.Label(root, text="等待已有结果", padding=(20, 0, 20, 8))
            self.status.pack(fill="x")
            self.output = ScrolledText(root, wrap="word", font=("Microsoft YaHei UI", 11),
                padx=14, pady=12, state="disabled", undo=False, exportselection=False)
            self.output.pack(fill="both", expand=True, padx=20, pady=(0, 4))
            self.output.tag_configure("region", font=("Microsoft YaHei UI", 13, "bold"),
                foreground="#243e60", spacing1=12, spacing3=6)
        except Exception:
            self.close()
            raise

    def _clear(self):
        self.preview = None
        if self.output is not None:
            self.output.configure(state="normal")
            self.output.delete("1.0", "end")
            self.output.configure(state="disabled")
        if self.status is not None:
            self.status.configure(text="")

    def _fail(self, code):
        self._clear()
        self.status.configure(text="当前结果不可展示；" + code)

    def show_result(self, result, *, include_model_text=False, hidden_text=()):
        if self._closed:
            return False
        self._clear()
        try:
            projected = project_observation_preview(result, include_model_text=include_model_text, hidden_text=hidden_text)
            text = _format(projected)
            self.output.configure(state="normal")
            try:
                self.output.insert("1.0", text)
                for number, line in enumerate(text.splitlines(), 1):
                    if line.partition(" ")[0] in PILOT_REGIONS:
                        self.output.tag_add("region", f"{number}.0", f"{number}.end")
            finally:
                self.output.configure(state="disabled")
            self.output.yview_moveto(0)
            self.status.configure(text=STATUS[projected.status])
            self.preview = projected
            return True
        except ObservationPreviewError:
            self._fail("OBSERVATION_PREVIEW_INVALID")
        except Exception:
            self._fail("OBSERVATION_PREVIEW_DISPLAY_FAILED")
        return False

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._clear()
        finally:
            self.root.destroy()


def show_observation_preview(result, *, hidden_text=()):
    """Blocking, explicitly requested text viewer; no result history or file input."""
    root = app = None
    try:
        root = tk.Tk()
        app = ObservationPreviewWindow(root)
        app.show_result(result, include_model_text=True, hidden_text=hidden_text)
        result = hidden_text = None
        root.mainloop()
        return True
    except Exception:
        return False
    finally:
        result = hidden_text = None
        if app is not None:
            app.close()
        elif root is not None:
            root.destroy()
