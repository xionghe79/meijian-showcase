"""Local single-photo experiment: user-confirmed wire, unreviewed comparison only."""

from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText
import weakref

from PIL import ImageTk

from .face_observation_pilot import PILOT_REGIONS
from .face_observation_remote import PROMPT_VERSION, RemoteObservationResult
from .face_pilot import PilotError
from .observation_experiment_session import _GuiObservationSession
from .observation_preview import NOTICE
from .observation_preview_ui import ADDITIONAL_VIEW, VISIBILITY
from .vision_contract import Declarations
from .vision_provider import ProviderError, load_local_config

LABELS = ("未标记", "正确", "部分正确", "错误", "无法核实")


def _write(widget, text):
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.configure(state="disabled")


def _execute(session, phrase, queue, stopped):
    """Worker owns only backend data, never a Tk widget or variable."""
    try:
        result = session.execute_once(phrase)
    except BaseException:
        result = RemoteObservationResult(error_code="PROVIDER_ERROR")
    if not stopped.is_set():
        queue.put(result)


class ObservationExperimentWindow:
    def __init__(self, root):
        self.root = root
        self._closed = self._running = self._used = False
        self._session = self._result = self._photo_image = self._poll_id = None
        self._selected = ""
        self._queue, self._stopped = Queue(), Event()
        self.outputs, self.labels, self.label_controls, self.consents = {}, {}, {}, {}
        self._region_names = []
        self.source = tk.StringVar(root, "unknown")
        self.view = tk.StringVar(root, "unknown")
        self.mirror = tk.StringVar(root, "unknown")
        owner = weakref.ref(self)
        def changed(*args):
            app = owner()
            if app is not None and not app._closed:
                app._invalidate()
        def failed(*args):
            app = owner()
            if app is not None:
                app.close()
        def destroyed(event):
            app = owner()
            if app is not None and event.widget is app.root:
                app._release()
        self._poll_callback = lambda: owner() is not None and owner()._poll()
        try:
            root.title("美见 V2 · 照片与 AI 草稿对照实验")
            root.geometry("1260x900")
            root.minsize(1000, 740)
            root.protocol("WM_DELETE_WINDOW", self.close)
            root.report_callback_exception = failed
            root.bind("<Destroy>", destroyed, add="+")
            top = ttk.Frame(root, padding=(16, 10))
            top.pack(fill="x")
            ttk.Label(top, text="照片与 AI 草稿对照", font=("Microsoft YaHei UI", 18, "bold")).pack(anchor="w")
            ttk.Label(top, text="仅本机实验 · 四部位 · 每次最多1笔收费请求 · 人工标记不保存、不代表准确率",
                      wraplength=1150).pack(anchor="w", pady=4)
            controls = ttk.Frame(top)
            controls.pack(fill="x", pady=4)
            ttk.Button(controls, text="1. 选择一张照片", command=self.select_photo).pack(side="left")
            self.selection = ttk.Label(controls, text="尚未选图", padding=(10, 0))
            self.selection.pack(side="left")
            ttk.Label(controls, text="来源").pack(side="left")
            ttk.Combobox(controls, textvariable=self.source, values=("unknown", "self", "authorized_subject"),
                         state="readonly", width=19).pack(side="left", padx=4)
            ttk.Label(controls, text="self=本人；authorized_subject=已授权他人").pack(side="left")
            declarations = ttk.Frame(top)
            declarations.pack(fill="x")
            for name, label in (("adult_confirmed", "被摄者成年"),
                ("same_person_same_session", "同次单人照片"), ("processing_consent", "同意本次本地处理"),
                ("transfer_consent", "核对服务后同意本次外传")):
                var = tk.BooleanVar(root, False)
                self.consents[name] = var
                ttk.Checkbutton(declarations, text=label, variable=var).pack(side="left", padx=(0, 12))
                var.trace_add("write", changed)
            angles = ttk.Frame(top)
            angles.pack(fill="x", pady=5)
            ttk.Label(angles, text="声明视角（不确定就保留 unknown）").pack(side="left")
            ttk.Combobox(angles, textvariable=self.view, width=16, state="readonly", values=("unknown", "front",
                "left_oblique", "right_oblique", "left_profile", "right_profile")).pack(side="left", padx=4)
            ttk.Label(angles, text="镜像").pack(side="left")
            ttk.Combobox(angles, textvariable=self.mirror, width=14, state="readonly",
                values=("unknown", "mirrored", "not_mirrored")).pack(side="left", padx=4)
            ttk.Button(angles, text="2. 准备本次发送", command=self.prepare).pack(side="left", padx=10)
            for var in (self.source, self.view, self.mirror):
                var.trace_add("write", changed)
            self.disclosure = ScrolledText(top, height=5, wrap="word", state="disabled", undo=False,
                                         exportselection=False, font=("Microsoft YaHei UI", 9))
            self.disclosure.pack(fill="x", pady=3)
            confirmation = ttk.Frame(top)
            confirmation.pack(fill="x", pady=4)
            ttk.Label(confirmation, text="3. 手动输入上方完整确认短语：").pack(side="left")
            self.challenge_entry = ttk.Entry(confirmation, width=58, exportselection=False)
            self.challenge_entry.pack(side="left", fill="x", expand=True, padx=5)
            self.send_button = ttk.Button(confirmation, text="确认并发送一次", command=self.send, state="disabled")
            self.send_button.pack(side="right")
            footer = ttk.Frame(root, padding=(16, 8))
            footer.pack(side="bottom", fill="x")
            ttk.Button(footer, text="关闭并清空", command=self.close).pack(side="right")
            ttk.Button(footer, text="清空本次", command=self.clear).pack(side="right", padx=8)
            self.reveal_button = ttk.Button(footer, text="查看未审阅文字", command=self.reveal, state="disabled")
            self.reveal_button.pack(side="left")
            self.status = ttk.Label(root, text="先选择照片并确认本次处理声明。", padding=(16, 4), wraplength=1150)
            self.status.pack(side="bottom", fill="x")
            body = ttk.Panedwindow(root, orient="horizontal")
            body.pack(fill="both", expand=True, padx=16)
            left, right = ttk.Frame(body, padding=6, width=600), ttk.Frame(body, padding=6, width=600)
            left.pack_propagate(False)
            right.pack_propagate(False)
            body.add(left, weight=1)
            body.add(right, weight=1)
            ttk.Label(left, text="本次照片 · 与发送图同方向的缩略预览").pack(anchor="w")
            self.photo_label = ttk.Label(left, text="准备后显示本次照片", anchor="center")
            self.photo_label.pack(fill="both", expand=True)
            def resized(event):
                app = owner()
                if app is not None and not app._closed:
                    app._resize_photo()
            self.photo_label.bind("<Configure>", resized, add="+")
            self.notice = ttk.Label(right, text=NOTICE, wraplength=560, foreground="#79552d")
            self.notice.pack(fill="x", pady=(0, 6))
            def wrapped(event):
                app = owner()
                if app is not None and not app._closed:
                    app.notice.configure(wraplength=max(200, event.width - 16))
                    for label in app._region_names:
                        label.configure(wraplength=max(180, event.width - 32))
            right.bind("<Configure>", wrapped, add="+")
            notebook = ttk.Notebook(right)
            notebook.pack(fill="both", expand=True)
            for code, name in PILOT_REGIONS.items():
                panel = ttk.Frame(notebook, padding=8)
                notebook.add(panel, text=code + " " + name.split("：")[0].split("、")[0])
                region_name = ttk.Label(panel, text=name, wraplength=520)
                region_name.pack(anchor="w", pady=4)
                self._region_names.append(region_name)
                out = ScrolledText(panel, height=10, wrap="word", state="disabled", undo=False,
                    exportselection=False, font=("Microsoft YaHei UI", 11))
                out.pack(fill="both", expand=True)
                self.outputs[code] = out
                label = tk.StringVar(root, LABELS[0])
                self.labels[code] = label
                ttk.Label(panel, text="对照照片后的个人判断（仅本次内存）：").pack(anchor="w", pady=(8, 2))
                combo = ttk.Combobox(panel, textvariable=label, values=LABELS, state="disabled")
                combo.pack(anchor="w")
                self.label_controls[code] = combo
            def root_resized(event):
                app = owner()
                if app is not None and not app._closed and event.widget is app.root:
                    app.status.configure(wraplength=max(300, event.width - 32))
            root.bind("<Configure>", root_resized, add="+")
        except BaseException:
            self.close()
            raise

    def _resize_photo(self):
        if self._closed or self._session is None:
            return
        image = self._session.preview_image()
        try:
            image.thumbnail((max(1, self.photo_label.winfo_width()), max(1, self.photo_label.winfo_height())))
            self._photo_image = ImageTk.PhotoImage(image, master=self.root)
            self.photo_label.configure(image=self._photo_image, text="")
        finally:
            image.close()

    def _invalidate(self):
        self._stopped.set()
        if self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
            self._poll_id = None
        if self._session is not None:
            self._session.close()
        self._session = self._result = self._photo_image = None
        self._running = self._used = False
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break
        self._queue, self._stopped = Queue(), Event()
        self.photo_label.configure(image="", text="准备后显示本次照片")
        self.send_button.configure(state="disabled")
        self.reveal_button.configure(state="disabled")
        self.challenge_entry.delete(0, "end")
        _write(self.disclosure, "")
        for code in self.outputs:
            _write(self.outputs[code], "")
            self.labels[code].set(LABELS[0])
            self.label_controls[code].configure(state="disabled")
        self.status.configure(text="尚未确认本次发送；更改照片或声明后需重新准备。发送后的取消不保证撤回或退款。")

    def select_photo(self):
        if self._closed:
            return
        self._invalidate()
        self._selected = filedialog.askopenfilename(parent=self.root, title="选择本次已授权的一张照片",
            filetypes=[("JPEG / PNG", "*.jpg *.jpeg *.png")]) or ""
        self.selection.configure(text="已选择1张本地照片" if self._selected else "尚未选图")

    def prepare(self):
        if self._closed:
            return
        self._invalidate()
        if not self._selected or self.source.get() not in {"self", "authorized_subject"} or not all(
                var.get() for var in self.consents.values()):
            self.status.configure(text="请先选图并确认来源、成年、同次单人及本次处理/外传声明；尚未读取配置或发送。")
            return
        try:
            declarations = Declarations(photo_source=self.source.get(), **{k: v.get() for k, v in self.consents.items()})
            session = _GuiObservationSession(self._selected, declarations=declarations,
                view=self.view.get(), mirror=self.mirror.get(), config=load_local_config())
            self._session = session
            self._resize_photo()
            c, m = session.confirmation, session.metadata
            disclosure = (f"接收服务：{c.endpoint}；模型请求标识：{c.model_id}；协议：{c.protocol}\n"
                f"用途：四部位未审阅外观观察；1张规范化PNG，{m.output_size[0]}×{m.output_size[1]}；"
                f"技术质量：{m.technical_quality}（不代表人脸可评估）；声明：{self.view.get()} / {self.mirror.get()}\n"
                f"最多1笔收费请求、零重试，失败也可能收费；第三方留存/训练/转交政策未知，发送后不保证撤回。\n"
                f"Prompt：{PROMPT_VERSION}；超时：{session._session._adapter.config.timeout_seconds}秒；实际模型版本未知。\n"
                f"本次确认短语（120秒内有效）：{session.challenge}")
            _write(self.disclosure, disclosure)
            self.send_button.configure(state="normal")
            self.status.configure(text="请核对左侧照片及具体接收服务，再手动输入确认短语发送一次。")
        except (ProviderError, PilotError) as error:
            self._invalidate()
            self.status.configure(text="准备失败；" + str(error))
        except Exception:
            self._invalidate()
            self.status.configure(text="准备失败；OBSERVATION_PREPARE_FAILED")

    def send(self):
        if self._closed or self._session is None or self._running or self._used:
            return
        self._used = self._running = True
        self.send_button.configure(state="disabled")
        self.status.configure(text="正在执行本次单次请求；关闭不保证上游撤回或退款。")
        phrase = self.challenge_entry.get()
        self.challenge_entry.delete(0, "end")
        Thread(target=_execute, args=(self._session, phrase, self._queue, self._stopped), daemon=True).start()
        self._poll_id = self.root.after(30, self._poll_callback)

    def _poll(self):
        self._poll_id = None
        if self._closed or not self._running:
            return
        try:
            self._result = self._queue.get_nowait()
        except Empty:
            self._poll_id = self.root.after(30, self._poll_callback)
            return
        self._running = False
        self._render(False)

    def _render(self, include_text):
        try:
            preview = self._session.project(self._result, include_model_text=include_text)
            p = preview.provenance
            self.status.configure(text=("已取得未审阅草稿" if preview.status == "draft_available" else
                "处理失败或未取得草稿") + f"；错误：{preview.error_code or '无'}；阶段：{preview.failure_phase or '无'}；"
                f"真实调用标记：{preview.remote_api_called}；模型：{p.requested_model or '未知'}；"
                f"Prompt：{p.prompt_version or '未知'}；预处理：{p.preprocess_version or '未知'}；"
                f"校验：{p.validator_version or '未知'}；实际版本：{p.resolved_model_revision or '未知'}")
            for item in preview.regions:
                if item.status == "returned":
                    lines = ["模型可见性意见：" + VISIBILITY[item.visibility],
                        "外观草稿（未审阅）：" + (item.description or "文字未显示或未提供描述"),
                        "局限 / 不确定性：" + (item.uncertainty or "文字尚未启用显示"),
                        "补角意见：" + ADDITIONAL_VIEW[item.additional_view],
                        "\n未通过严格照片证据校验；无结果不代表正常。"]
                else:
                    lines = ["处理失败，未取得观察。" if item.status == "failed" else "未取得观察结果。",
                             "不补造描述或补拍要求。"]
                _write(self.outputs[item.region_code], "\n\n".join(lines))
                self.label_controls[item.region_code].configure(state="readonly" if
                    include_text and item.status == "returned" else "disabled")
            self.reveal_button.configure(state="normal" if preview.status == "draft_available" else "disabled")
        except Exception:
            self._invalidate()
            self.status.configure(text="OBSERVATION_PREVIEW_DISPLAY_FAILED；本次不会重新发送。")

    def reveal(self):
        if not self._closed and self._result is not None and not self._running:
            self._render(True)

    def clear(self):
        if self._closed:
            return
        self._invalidate()
        self._selected = ""
        self.selection.configure(text="尚未选图")

    def _release(self):
        if self._closed:
            return
        self._closed = True
        self._stopped.set()
        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except tk.TclError:
                pass
        if self._session is not None:
            self._session.close()
        self._session = self._result = self._photo_image = None
        self._selected = ""
        self._running = False
        self._poll_id = None
        self._queue = Queue()
        self.outputs.clear()
        self.label_controls.clear()
        self._region_names.clear()
        self.labels.clear()
        self.consents.clear()
        self.source = self.view = self.mirror = None

    def close(self):
        if not self._closed:
            self._release()
            self.root.destroy()


def main():
    root = None
    try:
        root = tk.Tk()
        ObservationExperimentWindow(root)
        root.mainloop()
        return 0
    except Exception:
        if root is not None:
            root.destroy()
        print("OBSERVATION_EXPERIMENT_START_FAILED")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
