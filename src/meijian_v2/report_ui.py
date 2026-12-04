"""Independent synthetic-only user report window; no Gold state or persistence."""

from io import BytesIO
import sys
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText
import weakref

from PIL import Image, ImageTk

from .face_pilot import PilotReport, format_summary
from .report_demo import SAMPLES, SyntheticReportSession
from .strict_report import ACTIONS, ASSESSMENT, CONCLUSION, REASONS, REGIONS, STATUS, SUBREGIONS, VIEWS
from .vision_validation import check


def _next_steps(report):
    """Internal projection, called only after format_summary validates the report."""
    if report.status == "failed":
        message = {
            "MODEL_OUTPUT_INVALID": "结果未通过格式或证据校验，不能作为有效分析结果。",
            "PROVIDER_ERROR": "模型服务或处理过程失败，当前没有有效分析结果。",
        }.get(report.error_code, "执行失败，当前没有有效分析结果。")
        return message + f"\n错误码：{report.error_code}。重新执行须另行确认；不自动重试。"
    lines = ["操作提示仅为通用建议，不代表新增照片缺陷；部位限制与动作不作逐条对应。"]
    # Do not use PilotReport.regions: that legacy projection is independently mutable.
    for code, name in REGIONS.items():
        region = report._response.regions[code]
        lines.append(f"{code} {name}：{ASSESSMENT[region.assessment]}；{CONCLUSION[region.conclusion]}。")
        if region.assessment == "not_requested":
            continue
        if region.conclusion == "no_candidate_returned":
            lines.append("  未返回候选不等于正常。")
        reasons = "、".join(REASONS[reason] for reason in region.limitations)
        lines.append("  部位限制：" + (reasons or "本次未记录，不代表不存在限制。"))
        for item in region.retake_requirements:
            action = ("重新拍摄时尽量保持画面清晰、拍摄设备稳定，并让目标部位保留足够细节。"
                if item.action_code == "increase_detail" else ACTIONS[item.action_code])
            view = ("所需视角：" + VIEWS[item.required_view] if item.required_view not in {None, "unknown"}
                else "所需视角尚未确定，需进一步确认")
            target = "；契约指定目标：" + SUBREGIONS[item.subregion] if item.subregion is not None else ""
            lines.append(f"  已有补拍动作：{action}；{view}{target}")
        if not region.retake_requirements:
            lines.append("  本次契约未提供补拍要求，不代表无需补拍。")
    return "\n".join(lines)


class ReportWindow:
    def __init__(self, root):
        self.root = root
        self.session = self.report = self.photo = None
        self._closed = self._busy = False
        self.region_targets, self.region_buttons = {}, {}
        try:
            root.title("美见 V2 · 本地 Mock 用户报告")
            root.geometry("1180x820")
            root.minsize(1000, 680)
            root.protocol("WM_DELETE_WINDOW", self.close)
            owner = weakref.ref(self)
            def fail_on_exception(*args):
                window = owner()
                if window is not None:
                    window._fail()
            root.report_callback_exception = fail_on_exception
            header = ttk.Frame(root, padding=(20, 16))
            header.pack(fill="x")
            ttk.Label(header, text="美见 V2 · 四部位中文报告", font=("Microsoft YaHei UI", 18, "bold")).pack(anchor="w")
            self.notice = tk.StringVar(root, "仅内置合成测试图片与本地 Mock · 真实调用 0 次 · 不保存照片或报告\n"
                "固定演示结果，不是图片识别；模型结果未经真人准确性验证。")
            ttk.Label(header, textvariable=self.notice, foreground="#79552d", padding=(0, 8)).pack(anchor="w")
            toolbar = ttk.Frame(root, padding=(20, 0, 20, 12))
            toolbar.pack(fill="x")
            self.sample = tk.StringVar(root, SAMPLES["partial"])
            self._sample_value = self.sample.get()
            self.samples = ttk.Combobox(toolbar, textvariable=self.sample, values=tuple(SAMPLES.values()),
                state="readonly", width=39)
            self.samples.bind("<<ComboboxSelected>>", self._sample_changed)
            self.samples.pack(side="left", padx=(0, 8))
            self.select_button = ttk.Button(toolbar, text="1. 选择合成测试图", command=self.select_sample)
            self.select_button.pack(side="left", padx=(0, 8))
            self.analyze_button = ttk.Button(toolbar, text="2. 确认本地 Mock 分析", command=self.analyze, state="disabled")
            self.analyze_button.pack(side="left")
            ttk.Button(toolbar, text="取消并清空", command=self.cancel).pack(side="right")
            ttk.Label(root, text="仅本地实验；关闭即释放当前图片、会话和报告。", padding=(20, 0, 20, 12),
                foreground="#566273").pack(side="bottom", anchor="w")
            body = ttk.Frame(root, padding=(20, 0, 20, 12))
            body.pack(fill="both", expand=True)
            left = ttk.Frame(body, width=300)
            left.pack(side="left", fill="y", padx=(0, 18))
            self.image_label = ttk.Label(left, text="请选择内置合成测试图", anchor="center")
            self.image_label.pack(fill="x", pady=(12, 8))
            for code, name in REGIONS.items():
                button = ttk.Button(left, text=f"{code}  {name}", state="disabled",
                    command=lambda code=code: self._jump_to_region(code))
                button.pack(fill="x", pady=(0, 6))
                self.region_buttons[code] = button
            ttk.Label(left, text="照片证据编号：P01\n\n快捷定位报告部位", font=("Microsoft YaHei UI", 11),
                padding=(0, 12)).pack(anchor="w")
            ttk.Label(left, text="报告中的原因、证据与补拍建议\n均来自现有严格中文报告。\n\n"
                "单图不保证完整评估。\n没有候选不等于正常。\n无法评估不等于没有问题。", foreground="#566273").pack(anchor="w")
            right = ttk.Frame(body)
            right.pack(side="left", fill="both", expand=True)
            self.status = tk.StringVar(root, "尚未选择图片")
            ttk.Label(right, textvariable=self.status, font=("Microsoft YaHei UI", 11, "bold"),
                wraplength=650, padding=(0, 8)).pack(fill="x")
            summary = ttk.LabelFrame(right, text="下一步操作摘要", padding=8)
            summary.pack(fill="x", pady=(0, 8))
            self.next_steps = ScrolledText(summary, wrap="word", font=("Microsoft YaHei UI", 10),
                height=11, width=65, padx=8, pady=6, state="disabled")
            self.next_steps.pack(fill="x")
            ttk.Label(right, text="完整严格报告").pack(anchor="w")
            self.output = ScrolledText(right, wrap="word", font=("Microsoft YaHei UI", 11),
                relief="solid", borderwidth=1, padx=14, pady=12, state="disabled", width=65)
            bold = ("Microsoft YaHei UI", 11, "bold")
            self.output.tag_configure("status", font=bold, spacing3=8)
            self.output.tag_configure("disclaimer", foreground="#79552d", background="#fff4df", spacing3=8)
            self.output.tag_configure("region", font=("Microsoft YaHei UI", 13, "bold"),
                foreground="#243e60", background="#edf2f7", spacing1=16, spacing3=8)
            self.output.tag_configure("candidate", foreground="#244b60", lmargin1=12, lmargin2=12, spacing3=6)
            self.output.tag_configure("evidence", foreground="#244b60", lmargin1=12, lmargin2=12, spacing3=4)
            self.output.tag_configure("limitation", foreground="#79552d", lmargin1=12, lmargin2=12, spacing3=4)
            self.output.tag_configure("retake", foreground="#79552d", font=bold,
                lmargin1=12, lmargin2=12, spacing3=8)
            self.output.tag_configure("provenance", foreground="#566273", font=("Microsoft YaHei UI", 10),
                spacing1=6, spacing3=4)
            self.output.tag_configure("error", foreground="#982f2f", font=bold, spacing3=8)
            self.output.pack(fill="both", expand=True)
        except BaseException:
            self.close()
            raise

    def _next_text(self, value):
        self.next_steps.configure(state="normal")
        self.next_steps.delete("1.0", "end")
        self.next_steps.insert("1.0", value)
        self.next_steps.yview_moveto(0)
        self.next_steps.configure(state="disabled")

    def _text(self, value):
        self._next_text("")
        self.region_targets.clear()
        for button in self.region_buttons.values():
            button.configure(state="disabled")
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", value)
        # Match only the strict report's line structure; never rewrite its text.
        for number, line in enumerate(value.splitlines(), 1):
            start, end = f"{number}.0", f"{number}.end"
            for code, name in REGIONS.items():
                if line.startswith(f"{code} {name}："):
                    self.output.tag_add("region", start, end)
                    self.region_targets[code] = start
                    self.region_buttons[code].configure(state="normal")
            for tag, prefixes in (
                ("status", ("状态：",)),
                ("disclaimer", ("美见面部先导：", "无观察不等于正常；", "技术质量不等于", "本次真实调用：")),
                ("candidate", ("  候选观察：",)),
                ("evidence", ("  证据：",)),
                ("limitation", ("  无法判断原因：", "  逐图部位 ")),
                ("retake", ("  补拍：", "  逐图补拍：", "  本次契约未提供补拍要求，")),
                ("provenance", ("请求编号：", "模型请求标识：", "实际模型版本：", "配置版本：")),
                ("error", ("稳定错误码：", "请先处理错误，")),
            ):
                if line.startswith(prefixes):
                    if line == "稳定错误码：none":
                        tag = "provenance"
                    self.output.tag_add(tag, start, end)
        self.output.yview_moveto(0)
        self.output.configure(state="disabled")

    def _jump_to_region(self, code):
        if not self._closed and code in self.region_targets:
            self.output.yview(self.region_targets[code])

    def _clear(self):
        if self.session is not None:
            self.session.close()
        self.session = self.report = None
        if self.photo is not None:
            self.root.tk.call("image", "delete", str(self.photo))
            self.photo = None
        if hasattr(self, "output"):
            self._text("")
            self.image_label.configure(image="", text="请选择内置合成测试图")
            self.analyze_button.configure(state="disabled")

    def _fail(self):
        if not self._closed:
            self._clear()
            self.status.set("failed · 严格结果校验或界面处理失败，未展示分析结果（REPORT_UI_FAILED）")

    def _sample_changed(self, event):
        if self._closed or self._busy or self.sample.get() == self._sample_value:
            return
        self._sample_value = self.sample.get()
        self._clear()
        self.status.set("新场景尚未加载，请点击选择合成测试图")

    def select_sample(self):
        if self._closed or self._busy:
            return
        self._clear()
        try:
            sample = next(key for key, title in SAMPLES.items() if title == self.sample.get())
            self._sample_value = self.sample.get()
            self.session = SyntheticReportSession(sample)
            with BytesIO(self.session.photo.read_bytes()) as source, Image.open(source) as image:
                image.thumbnail((300, 300))
                self.photo = ImageTk.PhotoImage(image, master=self.root)
            self.image_label.configure(image=self.photo, text="")
            self.status.set("已选择内置合成图 P01；请确认本次本地 Mock 分析")
            self.analyze_button.configure(state="normal")
        except Exception:
            self._fail()

    def analyze(self):
        if self._closed or self._busy or self.session is None:
            return
        self._busy = True
        self.select_button.configure(state="disabled")
        self.samples.configure(state="disabled")
        self.analyze_button.configure(state="disabled")
        session = self.session
        try:
            approved = messagebox.askokcancel("确认本地 Mock 分析", "仅处理刚选中的内置合成图 P01。\n"
                "本次最多执行 1 次本地 Mock，真实 API 调用 0 次，费用 0，不外传图片。\n"
                "固定演示结果不证明视觉准确性；不保存照片或报告。", parent=self.root)
            if self._closed or self.session is not session:
                return
            if approved is not True:
                self.cancel()
                return
            report = session.analyze(confirmed=True)
            if not self._closed:
                self.show_report(report)
        except Exception:
            self._fail()
        finally:
            session.close()
            self.session = None
            self._busy = False
            if not self._closed:
                self.select_button.configure(state="normal")
                self.samples.configure(state="readonly")

    def show_report(self, report):
        if self._closed:
            return
        self.report = None
        self._text("")
        try:
            check(type(report) is PilotReport and report.data_kind == "offline_mock"
                  and report.remote_api_called is False)
            check(report._response is None or report._response.remote_api_called is False)
            text = format_summary(report)
            summary = _next_steps(report)
            self.report = report
            self._text(text)
            self._next_text(summary)
            self.status.set(report.status + " · " + STATUS[report.status])
        except Exception:
            self._fail()

    def cancel(self):
        if not self._closed:
            self._clear()
            self.status.set("已取消；图片、会话与报告已释放")

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._clear()
        finally:
            # Drop Tk variables on their creation thread while the window is live.
            self.notice = self.sample = self.status = None
            self.root.destroy()


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv):
        return 2
    root = tk.Tk()
    app = None
    try:
        app = ReportWindow(root)
        root.mainloop()
    finally:
        if app is not None:
            app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
