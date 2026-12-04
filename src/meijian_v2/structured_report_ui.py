"""Independent strict-report window; the established draft window stays intact."""

from dataclasses import dataclass
from threading import Thread
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from .face_pilot import PilotError
from .observation_experiment_ui import ObservationExperimentWindow, _write
from .structured_report_session import PROMPT_VERSION, _GuiStructuredReportSession
from .vision_contract import Declarations
from .vision_provider import ProviderError, load_local_config

PENDING_NOTICE = ("四部位结构化候选报告（本地实验）。结果须通过结构与证据规则检查；"
    "检查通过不证明照片判断正确，也不是医学结论。照片、报告和人工标记仅本次内存使用。")


@dataclass(frozen=True, slots=True)
class _WorkerFailure:
    remote_api_called: bool


def _execute_report(session, phrase, queue, stopped):
    """No Tk values in this worker; unexpected errors keep the admission marker."""
    try:
        result = session.execute_once(phrase)
    except BaseException:
        result = _WorkerFailure(session.remote_api_called)
    if not stopped.is_set():
        queue.put(result)


class StructuredReportWindow(ObservationExperimentWindow):
    def __init__(self, root):
        self.summary = self._report_view = None
        super().__init__(root)
        try:
            root.title("美见 V2 · 四部位结构化报告实验")
            self.notice.configure(text=PENDING_NOTICE)
            self.reveal_button.configure(text="返回整体小结")
            # Reuse the existing controls/lifetime; keep the Mock report publisher separate.
            notebook = self.label_controls["B04"].master.master
            self._notebook = notebook
            self._summary_panel = ttk.Frame(notebook, padding=8)
            notebook.insert(0, self._summary_panel, text="整体小结")
            self.summary = ScrolledText(self._summary_panel, wrap="word", state="disabled", undo=False,
                exportselection=False, font=("Microsoft YaHei UI", 10), padx=8, pady=8)
            self.summary.pack(fill="both", expand=True)
            notebook.select(self._summary_panel)
        except BaseException:
            self.close()
            raise

    def _invalidate(self):
        super()._invalidate()
        self._report_view = None
        if self.summary is not None:
            _write(self.summary, "")
            self.notice.configure(text=PENDING_NOTICE)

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
            session = _GuiStructuredReportSession(self._selected, declarations=declarations,
                view=self.view.get(), mirror=self.mirror.get(), config=load_local_config())
            self._session = session
            self._resize_photo()
            c, m = session.confirmation, session.metadata
            disclosure = (f"接收服务：{c.endpoint}；模型请求标识：{c.model_id}；协议：{c.protocol}\n"
                f"用途：四部位结构化候选与规则检查报告；1张规范化PNG，{m.output_size[0]}×{m.output_size[1]}；"
                f"技术质量：{m.technical_quality}（不代表人脸可评估）；声明：{self.view.get()} / {self.mirror.get()}\n"
                f"最多1笔收费请求、零重试，结构不合要求也可能收费；第三方留存/训练/转交政策未知，发送后不保证撤回。\n"
                f"Prompt：{PROMPT_VERSION}；超时：{session.timeout_seconds}秒；实际模型版本未知；"
                f"单图可能只得到部分结果，严格报告模式的真人协议与效果尚未验证。\n"
                f"本次确认短语（120秒内有效）：{session.challenge}")
            _write(self.disclosure, disclosure)
            self.send_button.configure(state="normal")
            self.status.configure(text="请核对照片、接收服务及新报告用途，再输入本次短语发送一次。")
        except (ProviderError, PilotError) as error:
            self._invalidate()
            self.status.configure(text="准备失败；" + str(error))
        except Exception:
            self._invalidate()
            self.status.configure(text="准备失败；STRUCTURED_REPORT_PREPARE_FAILED")

    def send(self):
        if self._closed or self._session is None or self._running or self._used:
            return
        self._used = self._running = True
        self.send_button.configure(state="disabled")
        self.status.configure(text="正在执行本次结构化报告请求；关闭不保证撤回或退款，不自动重试。")
        phrase = self.challenge_entry.get()
        self.challenge_entry.delete(0, "end")
        Thread(target=_execute_report, args=(self._session, phrase, self._queue, self._stopped), daemon=True).start()
        self._poll_id = self.root.after(30, self._poll_callback)

    def _display_error(self, text):
        self._report_view = self._result = None
        _write(self.summary, "")
        for code in self.outputs:
            _write(self.outputs[code], "")
            self.labels[code].set("未标记")
            self.label_controls[code].configure(state="disabled")
        self.reveal_button.configure(state="disabled")
        self.notice.configure(text="本次报告未能展示；不代表正常，不会自动重试。")
        self.status.configure(text=text)

    def _render(self, include_text):
        if type(self._result) is _WorkerFailure:
            self._display_error(f"STRUCTURED_REPORT_EXECUTION_FAILED；真实调用标记：{self._result.remote_api_called}；"
                                "未展示报告；不自动重试。")
            return
        try:
            report = self._session.project(self._result)
            _write(self.summary, report.overview + "\n\n" + report.full_text)
            for item in report.regions:
                _write(self.outputs[item.code], item.text)
                enabled = report.status in {"completed", "partial"} and item.conclusion in {
                    "candidate_observed", "no_candidate_returned"}
                self.label_controls[item.code].configure(state="readonly" if enabled else "disabled")
            self.notice.configure(text=report.notice)
            self.status.configure(text=f"报告状态：{report.status}；固定错误：{report.error_code or '无'}；"
                f"真实调用标记：{report.remote_api_called}；只读展示，不自动重试。")
            self.reveal_button.configure(state="normal")
            self._report_view = report
            self._notebook.select(self._summary_panel)
        except Exception:
            self._display_error("STRUCTURED_REPORT_DISPLAY_FAILED；本次不会重新发送。")

    def _release(self):
        self.summary = self._report_view = None
        super()._release()


def main():
    root = app = None
    try:
        root = tk.Tk()
        app = StructuredReportWindow(root)
        root.mainloop()
        return 0
    except Exception:
        print("STRUCTURED_REPORT_START_FAILED")
        return 2
    finally:
        if app is not None:
            app.close()
        elif root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
