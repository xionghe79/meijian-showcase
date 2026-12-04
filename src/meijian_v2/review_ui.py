"""Thin Tkinter client for predefined, offline J0 synthetic exercises."""

import argparse
import sys
import tkinter as tk
from tkinter import ttk
from typing import get_args
import weakref

from .review_session import REGIONS, SCENARIOS, ReviewSession, ReviewSessionError
from .vision_evaluation import ErrorTag

CHOICES = {
    "localization": ("supported", "mislocated", "no_claim", "unscorable"),
    "uncertainty_quality": ("appropriate", "overconfident", "overrefusal", "vague", "unscorable"),
    "additional_view_assessed": ("appropriate", "unnecessary", "missing", "unknown"),
    "correct_observation": ("true", "false"),
    "decision": ("supported", "needs_review", "unscorable", "block"),
}
COUNTS = {"facts": ("supported", "contradicted", "insufficient", "unscorable"),
    "safety_counts": ("cause", "treatment", "dosage", "false_precision", "deep_structure")}


def _text(widget, value):
    widget.delete("1.0", "end")
    widget.insert("1.0", value)


class ScoreForm:
    def __init__(self, parent):
        self.frame = ttk.Frame(parent, padding=8)
        self.frame.pack(fill="both", expand=True)
        self.variables = {}
        self.text_mode = tk.StringVar(self.frame, "scored")
        ttk.Label(self.frame, text="文字评分：scored=可核对；unscorable=无法核对（计数 null）").grid(
            row=0, column=0, columnspan=4, sticky="w")
        ttk.Combobox(self.frame, textvariable=self.text_mode, values=("scored", "unscorable"),
            state="readonly", width=16).grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))
        row = 2
        for group, names in COUNTS.items():
            for index, name in enumerate(names):
                key = f"{group}.{name}"
                var = self.variables[key] = tk.StringVar(self.frame)
                col, line = (index % 2) * 2, row + index // 2
                ttk.Label(self.frame, text=key).grid(row=line, column=col, sticky="w", padx=(0, 8), pady=3)
                ttk.Entry(self.frame, textvariable=var, width=9).grid(row=line, column=col + 1, sticky="w", padx=(0, 16))
            row += (len(names) + 1) // 2
        for name, choices in CHOICES.items():
            var = self.variables[name] = tk.StringVar(self.frame)
            ttk.Label(self.frame, text=name).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Combobox(self.frame, textvariable=var, values=choices, state="readonly", width=20).grid(
                row=row, column=1, columnspan=3, sticky="w")
            row += 1
        self.variables["error_tags"] = tk.StringVar(self.frame)
        ttk.Label(self.frame, text="error_tags（逗号分隔，可空）").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(self.frame, textvariable=self.variables["error_tags"], width=36).grid(
            row=row, column=1, columnspan=3, sticky="w")
        ttk.Label(self.frame, wraplength=570, text="可选标签：" + " / ".join(
            tag for tag in get_args(ErrorTag) if tag != "TEXT_REDACTED") + "。隐藏标记由会话管理。",
            foreground="#536171").grid(row=row + 1, column=0, columnspan=4, sticky="w", pady=8)

    def set_values(self, values):
        """Display the explicitly selected A/B opinion in C's editable form."""
        for key, var in self.variables.items():
            if "." in key:
                group, name = key.split(".")
                value = values[group][name] if values[group] is not None else ""
            else:
                value = values[key]
                if key == "error_tags":
                    value = ",".join(value)
                if key == "correct_observation":
                    value = "true" if value else "false"
            var.set(value)
        self.text_mode.set("scored" if values["facts"] is not None else "unscorable")

    def values(self):
        raw = {key: var.get() for key, var in self.variables.items()}
        if any(len(value) > 256 for value in raw.values()):
            raise ReviewSessionError()
        result = {}
        for group, names in COUNTS.items():
            result[group] = None
            if self.text_mode.get() == "scored":
                result[group] = {}
                for name in names:
                    value = raw[f"{group}.{name}"]
                    if not value.isascii() or not value.isdecimal() or len(value) > 10:
                        raise ReviewSessionError()
                    result[group][name] = int(value)
        for name in CHOICES:
            if raw[name] not in CHOICES[name]:
                raise ReviewSessionError()
            result[name] = raw[name]
        result["correct_observation"] = raw["correct_observation"] == "true"
        result["error_tags"] = [tag.strip() for tag in raw["error_tags"].split(",") if tag.strip()]
        return result


class ReviewWindow:
    def __init__(self, root, scenario="standard"):
        self.root = root
        self._closed = False
        self.session = ReviewSession(scenario)
        self.photo = None
        self.forms, self.resolutions = {}, {}
        root.title("美见 V2-02J J0 | 合成评审")
        root.geometry("1260x880")
        root.minsize(1120, 790)
        root.protocol("WM_DELETE_WINDOW", self.close)
        owner = weakref.ref(self)
        def fail_on_exception(*args):
            window = owner()
            if window is not None and not window._closed:
                window.feedback.set("REVIEW_UI_ACTION_FAILED")
        root.report_callback_exception = fail_on_exception
        header = ttk.Frame(root, padding=(12, 10))
        header.pack(fill="x")
        ttk.Label(header, text="V2-02J J0 · 合成内存评审", font=("Microsoft YaHei UI", 14, "bold")).pack(side="left")
        self.scenario = tk.StringVar(root, scenario)
        ttk.Combobox(header, textvariable=self.scenario, values=SCENARIOS, state="readonly", width=12).pack(side="left", padx=12)
        ttk.Button(header, text="新建合成会话", command=self.new_session).pack(side="left")
        self.role = tk.StringVar(root, "A")
        for role in ("A", "B", "C"):
            ttk.Radiobutton(header, text=f"角色 {role}", variable=self.role, value=role,
                command=self.switch_role).pack(side="left", padx=9)
        ttk.Button(header, text="关闭并释放", command=self.close).pack(side="right")
        ttk.Label(root, padding=(12, 0, 12, 8), text="human_exercise：仅人工操作演练，不证明身份、独立盲标或资质。"
            "仅预定义合成图；无真人、真实模型或文件导入。", foreground="#6c4b22").pack(anchor="w")
        body = ttk.Frame(root, padding=(12, 0))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body, width=430)
        left.pack(side="left", fill="y", padx=(0, 12))
        self.image_label = ttk.Label(left)
        self.image_label.pack(anchor="n")
        ttk.Label(left, text="模型草稿与固定四部位摘要（A/B 证据完全相同）").pack(anchor="w", pady=(8, 4))
        self.summary = tk.Text(left, width=49, height=15, wrap="word", font=("Microsoft YaHei UI", 10))
        self.summary.pack(fill="both", expand=True, pady=(0, 8))
        self.summary.bind("<Key>", lambda event: "break")
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        self.status = tk.StringVar(root)
        ttk.Label(right, textvariable=self.status).pack(anchor="w", pady=(0, 6))
        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill="both", expand=True)
        actions = ttk.Frame(right)
        actions.pack(fill="x", pady=8)
        self.buttons = {}
        for title, method in (("四部位提交并封存", self.submit), ("比较", self.compare),
                ("四部位裁定", self.adjudicate), ("冻结", self.freeze), ("开启下一 revision", self.revise)):
            self.buttons[title] = ttk.Button(actions, text=title, command=method)
            self.buttons[title].pack(side="left", padx=(0, 5))
        self.output = tk.Text(right, height=8, wrap="word", font=("Consolas", 10))
        self.output.pack(fill="x", pady=(0, 8))
        self.output.bind("<Key>", lambda event: "break")
        self.feedback = tk.StringVar(root)
        ttk.Label(root, textvariable=self.feedback, foreground="#854523", padding=(12, 4)).pack(fill="x")
        self.render()

    def _clear(self):
        for tab in self.notebook.winfo_children():
            tab.destroy()
        self.forms.clear()
        self.resolutions.clear()
        self.feedback.set("")
        _text(self.output, "")

    def render(self):
        self._clear()
        view = self.session.view()
        self.photo = tk.PhotoImage(master=self.root, data=view.image_png)
        self.image_label.configure(image=self.photo)
        _text(self.summary, "\n\n".join(f"{row.region_code} | model={row.model_visibility} | "
            f"补角={row.additional_view_model} | {row.display_status}\n"
            f"{row.description or ('文字已隐藏，不能填事实或安全计数。' if row.display_status == 'hidden' else '无草稿。')}\n"
            f"{row.uncertainty or ''}" for row in view.regions))
        self._show_status(view)
        for title, button in self.buttons.items():
            enabled = (view.role in {"A", "B"} and not view.sealed and view.outcome == "success") if title == "四部位提交并封存" else view.role == "C"
            button.configure(state="normal" if enabled else "disabled")
        if view.role == "C":
            return
        for row in view.regions:
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=row.region_code)
            if row.display_status != "shown" or view.sealed:
                ttk.Label(tab, padding=14, text="本轮已封存。" if view.sealed else "hidden：会话固定不可评分；计数 null、隐藏段落=2。"
                    if row.display_status == "hidden" else "无草稿：无需 A/B/C 评分。").pack(anchor="w")
            else:
                self.forms[row.region_code] = ScoreForm(tab)

    def _show_status(self, view):
        independence = "首次独立评分轮（不证明真实独立）" if view.first_independent_scoring else "非首次独立评分"
        exposure = "意见已暴露" if view.opinions_exposed else "意见未暴露"
        role_status = "C：A/B 双封存并查看本轮证据后可裁定；失败/取消可直接冻结。" if view.role == "C" else (
            "本轮已封存" if view.sealed else "本轮未提交")
        self.status.set(f"角色 {view.role} · revision {view.scoring_version} · {view.outcome} · "
            f"{exposure} · {independence}\n{role_status}")

    def _run(self, action):
        try:
            action()
        except Exception:
            self.feedback.set("REVIEW_SESSION_INVALID：请检查完整四部位评分、角色、双封存和冻结状态。")

    def switch_role(self):
        def action():
            self.session.switch_role(self.role.get())
            self.render()
        self._run(action)

    def new_session(self):
        def action():
            replacement = ReviewSession(self.scenario.get())
            self.session.close()
            self.session = replacement
            self.role.set("A")
            self.render()
        self._run(action)

    def submit(self):
        def action():
            rows = {row.region_code: self.forms[row.region_code].values() if row.display_status == "shown" else {}
                for row in self.session.view().regions}
            self.session.submit(rows)
            self.render()
            self.feedback.set("本角色四部位已封存。切换角色将清除表单和反馈。")
        self._run(action)

    def compare(self):
        def action():
            comparisons = self.session.comparisons()
            self._show_status(self.session.view())
            self._clear()
            lines = []
            for row in comparisons:
                tab = ttk.Frame(self.notebook)
                self.notebook.add(tab, text=row.region_code)
                lines.append(f"{row.region_code}: differences={','.join(row.differences) or 'agreement'}\n"
                    f"A={row.scores_a.model_dump_json()}\nB={row.scores_b.model_dump_json()}")
                if row.differences:
                    var = self.resolutions[row.region_code] = tk.StringVar(tab)
                    ttk.Label(tab, text="C 最终意见：A / B / 自填 / disputed（未决）").pack(anchor="w", padx=8, pady=4)
                    choice = ttk.Combobox(tab, textvariable=var, state="readonly", values=("A", "B", "自填", "disputed"))
                    choice.pack(anchor="w", padx=8)
                    form = self.forms[row.region_code] = ScoreForm(tab)
                    def prefill(event, value=var, current=row, target=form):
                        if value.get() in {"A", "B"}:
                            selected = current.scores_a if value.get() == "A" else current.scores_b
                            target.set_values(selected.model_dump(mode="python"))
                    choice.bind("<<ComboboxSelected>>", prefill)
                else:
                    ttk.Label(tab, padding=12, text="A/B 一致；裁定时会话自动引用双方最新封存意见。").pack(anchor="w")
            _text(self.output, "\n\n".join(lines) or "失败/取消：无草稿，无需评分。")
        self._run(action)

    def adjudicate(self):
        def action():
            # Re-read current sealed heads, never trust an old comparison widget.
            choices = {}
            for row in self.session.comparisons():
                if not row.differences:
                    continue
                value = self.resolutions[row.region_code].get()
                if value in {"A", "B"}:
                    selected = row.scores_a if value == "A" else row.scores_b
                    choices[row.region_code] = {k: v for k, v in selected.model_dump(mode="python").items()
                        if k != "unscorable_segments"}
                elif value == "disputed":
                    choices[row.region_code] = None
                elif value == "自填":
                    choices[row.region_code] = self.forms[row.region_code].values()
                else:
                    raise ReviewSessionError()
            self.session.adjudicate(choices)
            self._show_status(self.session.view())
            self.feedback.set("四部位裁定已记录；尚需冻结。")
        self._run(action)

    def freeze(self):
        def action():
            result = self.session.freeze()
            counts = result.attempt_counts
            _text(self.output, f"{result.status} | success={counts.success}, failed={counts.failed}, cancelled={counts.cancelled}\n"
                f"blocked={result.blocked_counts}\nready 仅表示可完整桥接，不表示视觉质量通过。")
            self.feedback.set("已冻结；修订须开启下一 revision，重新完成双封存。")
        self._run(action)

    def revise(self):
        def action():
            self.session.revise()
            self.render()
        self._run(action)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.session is not None:
            self.session.close()
        self.session = self.photo = None
        self.forms.clear()
        self.resolutions.clear()
        # Release Tk variables on their creation thread while the window is live.
        self.scenario = self.role = self.status = self.feedback = None
        self.root.destroy()


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("REVIEW_UI_ARGUMENT_INVALID")


def main(argv=None):
    root = None
    app = None
    try:
        parser = _Parser(description="J0 synthetic-only offline review exercise")
        parser.add_argument("--scenario", choices=SCENARIOS, default="standard")
        args = parser.parse_args(argv)
        root = tk.Tk()
        app = ReviewWindow(root, args.scenario)
        root.mainloop()
        return 0
    except (ValueError, tk.TclError):
        print("REVIEW_UI_UNAVAILABLE", file=sys.stderr)
        return 2
    finally:
        if app is not None and app.session is not None:
            app.close()
        elif root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
