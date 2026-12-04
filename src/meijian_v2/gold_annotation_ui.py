"""Thin local Tk interface for J1. No export, model calls or configuration IO."""

import argparse
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import uuid4
import weakref

from PIL import Image, ImageTk

from .annotation_contract import REGIONS, SUBREGIONS, SEMANTIC_FIELDS
from .gold_annotation_session import CONSENT_FLAGS, GoldAnnotationSession, GoldSessionError
from .gold_record_store import GoldRecordError, GoldRecordStore

REGION_NAMES = {"B04": "鼻基底", "B07": "鼻根、鼻梁、鼻背", "B08": "鼻头、鼻翼、鼻小柱", "C08": "下巴"}
QUALITY = ("blur", "exposure", "low_resolution", "low_detail", "missing_view")


def _text(widget, text):
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.configure(state="disabled")


class GoldForm:
    def __init__(self, parent, region):
        self.frame = ttk.Frame(parent, padding=10)
        self.frame.pack(fill="both", expand=True)
        self.visibility = tk.StringVar(self.frame)
        ttk.Label(self.frame, text="visibility（可见性）").pack(anchor="w")
        ttk.Combobox(self.frame, textvariable=self.visibility, state="readonly", width=25,
            values=("clear", "partial", "not_visible", "unable_to_assess")).pack(anchor="w", pady=(2, 8))
        self.groups = {}
        for name, title in (("visible_subregions", "可见亚区"), ("occlusion", "遮挡亚区"),
                ("quality_limitations", "质量限制"), ("observation_scope", "可靠观察范围")):
            ttk.Label(self.frame, text=f"{name}（{title}；空选表示空集合）").pack(anchor="w", pady=(5, 0))
            box = ttk.Frame(self.frame)
            box.pack(anchor="w")
            self.groups[name] = {}
            for index, value in enumerate(QUALITY if name == "quality_limitations" else sorted(SUBREGIONS[region])):
                var = self.groups[name][value] = tk.BooleanVar(box)
                ttk.Checkbutton(box, text=value, variable=var).grid(row=index // 3, column=index % 3, sticky="w", padx=(0, 8))

    def values(self):
        return dict(visibility=self.visibility.get(), **{name: [key for key, v in group.items() if v.get()]
            for name, group in self.groups.items()})

    def set_values(self, values):
        self.visibility.set(values["visibility"])
        for name, group in self.groups.items():
            for key, var in group.items():
                var.set(key in values[name])


class GoldWindow:
    def __init__(self, root, session=None):
        self.root = root
        self.session = session
        self.photo = None
        self.forms, self.resolutions, self.reasons = {}, {}, {}
        self._closed = False
        self._saved_record = self._loaded_record = self._record_store = None
        try:
            root.title("美见 J1 · 本地 Gold 标注 · 默认仅内存")
            root.geometry("1300x900")
            root.minsize(1180, 820)
            root.protocol("WM_DELETE_WINDOW", self.close)
            owner = weakref.ref(self)
            def close_on_exception(*args):
                window = owner()
                if window is not None:
                    window.close()
            root.report_callback_exception = close_on_exception
            header = ttk.Frame(root, padding=12)
            header.pack(fill="x")
            ttk.Label(header, text="V2-02J J1 · 单照片 Gold 标注", font=("Microsoft YaHei UI", 14, "bold")).pack(side="left")
            self.role = tk.StringVar(root, "A")
            for role in "ABC":
                ttk.Radiobutton(header, text=f"角色 {role}", variable=self.role, value=role,
                    command=self.switch_role).pack(side="left", padx=8)
            ttk.Button(header, text="撤回授权并释放", command=self.revoke).pack(side="right", padx=8)
            ttk.Button(header, text="关闭并释放", command=self.close).pack(side="right")
            ttk.Button(header, text="只读导入标签", command=self.import_record).pack(side="left", padx=8)
            ttk.Button(header, text="删除标签", command=self.delete_record).pack(side="left")
            ttk.Button(header, text="到期清理", command=self.cleanup_records).pack(side="left", padx=8)
            self.notice = tk.StringVar(root, "照片始终仅在内存处理；Gold 标签默认仅内存，未单独授权并保存成功的标签关闭即丢失。无模型调用；真实独立标注未验证。\n"
                "只能响应本会话收到的撤回；不能自动监控外部变化。无法识别全部同步目录；释放不承诺物理擦除、swap 或转储清除。")
            ttk.Label(root, textvariable=self.notice, padding=(12, 0), foreground="#6c4b22").pack(anchor="w")
            body = ttk.Frame(root, padding=12)
            body.pack(fill="both", expand=True)
            left = ttk.Frame(body, width=430)
            left.pack(side="left", fill="y", padx=(0, 12))
            self.image_label = ttk.Label(left)
            self.image_label.pack(anchor="n")
            ttk.Label(left, text="本轮固定原图证据；仅缩放展示，不生成候选标签。\n"
                "五项标签描述可见范围，不作医学判断。\n"
                "A/B 封存前互不可见；C 双封存且看图后裁定。",
                padding=(0, 12)).pack(anchor="w")
            right = ttk.Frame(body)
            right.pack(side="left", fill="both", expand=True)
            self.status = tk.StringVar(root, "尚未读取照片")
            ttk.Label(right, textvariable=self.status).pack(anchor="w", pady=(0, 8))
            self.notebook = ttk.Notebook(right)
            self.notebook.pack(fill="both", expand=True)
            actions = ttk.Frame(right)
            actions.pack(fill="x", pady=8)
            self.buttons = {}
            for title, method in (("四部位封存", self.submit), ("比较", self.compare), ("四部位裁定", self.adjudicate),
                    ("内存冻结", self.freeze), ("追加 revision", self.revise), ("保存标签", self.save_record)):
                button = self.buttons[title] = ttk.Button(actions, text=title, command=method)
                button.pack(side="left", padx=(0, 5))
            self.output = tk.Text(right, height=7, width=65, wrap="word")
            self.output.pack(fill="x")
            self.feedback = tk.StringVar(root)
            ttk.Label(root, textvariable=self.feedback, foreground="#854523", padding=(12, 4)).pack(fill="x")
            if session is None:
                self._admission()
            else:
                session.attach_display_cleanup(self._release)
                self.render()
        except Exception:
            self.close()
            raise

    def _clear(self):
        self._comparison_ready = False
        for widget in self.notebook.winfo_children():
            widget.destroy()
        self.forms.clear()
        self.resolutions.clear()
        self.reasons.clear()
        _text(self.output, "")
        self.feedback.set("")

    def _admission(self):
        self._clear()
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="读取前确认")
        labels = ("成年人授权已核对", "仅一名已授权主体", "本次选择原始 JPEG/PNG",
            "允许本地查看", "允许结构化标签处理", "允许结构化标签在内存保存（磁盘持久化需单独授权）",
            "已确认 A/B/C 查看范围及本地 Gold 标注用途", "已核对待选照片的匿名授权引用；选图后须再次确认")
        self.consent_flags = {}
        for flag, label in zip(CONSENT_FLAGS, labels):
            var = self.consent_flags[flag] = tk.BooleanVar(tab)
            ttk.Checkbutton(tab, text=label, variable=var).pack(anchor="w")
        self.photo_source = tk.StringVar(tab)
        ttk.Label(tab, text="照片来源 self / authorized_subject").pack(anchor="w")
        ttk.Combobox(tab, textvariable=self.photo_source, values=("self", "authorized_subject"), state="readonly").pack(anchor="w")
        self.authorization_ref = tk.StringVar(tab)
        self.person_refs = {role: tk.StringVar(tab) for role in "ABC"}
        for title, var in [("匿名授权引用（32位小写十六进制）", self.authorization_ref),
                *[(f"人员 {role} 匿名引用（须互异；C须是不同实际人员）", var) for role, var in self.person_refs.items()]]:
            ttk.Label(tab, text=title).pack(anchor="w", pady=(4, 0))
            ttk.Entry(tab, textvariable=var, width=38).pack(anchor="w")
        self.simulation = tk.BooleanVar(tab)
        ttk.Checkbutton(tab, text="单人模拟操作（不能冒充真实独立标注）", variable=self.simulation).pack(anchor="w", pady=6)
        ttk.Button(tab, text="选择一张照片，随后确认授权（仅本地；禁止外传）", command=self.load_selected).pack(anchor="w")
        for button in self.buttons.values():
            button.configure(state="disabled")

    def load_selected(self):
        def action():
            if self.session is not None:
                raise GoldSessionError()
            consent = {key: var.get() for key, var in self.consent_flags.items()}
            consent.update(photo_source=self.photo_source.get(), authorization_ref=self.authorization_ref.get())
            people = {role: var.get() for role, var in self.person_refs.items()}
            # UI preflight before picker; authoritative admission repeats in the backend.
            from .gold_annotation_session import _anonymous
            if (not all(consent[key] is True for key in CONSENT_FLAGS)
                    or consent["photo_source"] not in {"self", "authorized_subject"}
                    or not _anonymous(consent["authorization_ref"])):
                raise GoldSessionError()
            GoldAnnotationSession._check_people(people)
            selected = filedialog.askopenfilename(parent=self.root, title="明确选择本次已授权原始照片",
                filetypes=[("JPEG/PNG", "*.jpg *.jpeg *.png")])
            if not selected:
                self.feedback.set("已取消；未读取照片。")
                return
            try:
                if messagebox.askyesnocancel(parent=self.root, title="选图后再次确认授权", default=messagebox.CANCEL,
                        message="请再次确认：刚刚在选择器中选中的唯一原始照片，与填写的匿名授权引用及成年主体授权对应。\n"
                        "本次用途仅为本地 Gold 标注，允许所声明的 A/B/C 人员查看及结构化标签处理、保存。\n"
                        "照片始终仅在内存处理；Gold 标签默认仅内存，磁盘持久化须另行单独授权，不自动保存或导出。\n"
                        "不外传、不调用模型。是否确认后读取？") is not True:
                    self.feedback.set("未确认本次选图授权；未读取照片。")
                    return
                self.session = GoldAnnotationSession(selected, consent=consent, people=people,
                    single_person_simulation=self.simulation.get())
            finally:
                selected = consent = people = None
            self.session.attach_display_cleanup(self._release)
            self.authorization_ref.set("")
            for value in self.person_refs.values():
                value.set("")
            self.render()
        self._run(action)

    def _show_status(self, view):
        self.status.set(f"{view.data_kind} · {'单人模拟' if view.single_person_simulation else '人员声明待人工核验'} · "
            f"{view.role} · Gold {view.gold_version} / {view.status}\n"
            f"{'已暴露' if view.opinions_exposed else '未暴露'} · "
            f"{'首次标注流程（不证明真实独立）' if view.first_independent_annotation else '非首次独立标注'} · "
            f"{'本轮已封存' if view.sealed else '本轮未封存'}")

    def render(self):
        self._clear()
        view = self.session.view()
        with BytesIO(view.photo.read_bytes()) as source, Image.open(source) as image:
            image.thumbnail((420, 500))
            self.photo = ImageTk.PhotoImage(image, master=self.root)
        self.image_label.configure(image=self.photo)
        self._show_status(view)
        for title, button in self.buttons.items():
            enabled = view.role in {"A", "B"} and not view.sealed and view.status == "draft" if title == "四部位封存" else view.role == "C"
            button.configure(state="normal" if enabled else "disabled")
        if view.role in {"A", "B"} and not view.sealed:
            for region in REGIONS:
                tab = ttk.Frame(self.notebook)
                self.notebook.add(tab, text=f"{region} {REGION_NAMES[region]}")
                self.forms[region] = GoldForm(tab, region)

    def _run(self, action):
        try:
            action()
        except GoldSessionError:
            self.feedback.set("GOLD_SESSION_INVALID：检查五项完整性、证据查看、A/B 双封存、角色、理由及版本状态。")
        except GoldRecordError as error:
            self.feedback.set(f"GOLD_RECORD_INVALID / {error.reason}：操作未确认成功；内存 Gold 保留。状态或清理异常须人工核查。")
        except Exception:
            self.close()

    def switch_role(self):
        def action():
            self.session.switch_role(self.role.get())
            self.render()
        if self.session is not None:
            self._run(action)

    def submit(self):
        def action():
            self.session.submit({r: form.values() for r, form in self.forms.items()})
            self.render()
            self.feedback.set("四部位已原子封存；修改需冻结后追加 revision。")
        self._run(action)

    def compare(self):
        def action():
            comparisons = self.session.comparisons()
            self._clear()
            self._show_status(self.session.view())
            lines = []
            for row in comparisons:
                tab = ttk.Frame(self.notebook)
                self.notebook.add(tab, text=f"{row.region_code} {REGION_NAMES[row.region_code]}")
                a = {name: getattr(row.annotation_a, name) for name in SEMANTIC_FIELDS}
                b = {name: getattr(row.annotation_b, name) for name in SEMANTIC_FIELDS}
                lines.append(f"{row.region_code}: {','.join(row.differences) or 'agreement'}\nA={a}\nB={b}")
                if not row.differences:
                    ttk.Label(tab, text="五项一致：自动 agreement，不允许 disputed。", padding=12).pack(anchor="w")
                    continue
                self.resolutions[row.region_code] = tk.StringVar(tab)
                self.reasons[row.region_code] = tk.StringVar(tab)
                ttk.Label(tab, text="C 最终五项：选 A / B，或 custom 自填，或 disputed 未决").pack(anchor="w")
                ttk.Combobox(tab, textvariable=self.resolutions[row.region_code], state="readonly",
                    values=("A", "B", "custom", "disputed")).pack(anchor="w")
                ttk.Label(tab, text="必须选择对应的裁定理由").pack(anchor="w")
                reasons = tuple(name + "_difference" for name in row.differences)
                if len(row.differences) > 1:
                    reasons += ("multiple_differences",)
                ttk.Combobox(tab, textvariable=self.reasons[row.region_code], state="readonly", width=36,
                    values=(*reasons, "insufficient_evidence")).pack(anchor="w")
                self.forms[row.region_code] = GoldForm(tab, row.region_code)
            _text(self.output, "\n\n".join(lines))
            self._comparison_ready = True
        self._run(action)

    def adjudicate(self):
        def action():
            if not self._comparison_ready:
                raise GoldSessionError()
            comparisons = self.session.comparisons()
            changed = {row.region_code for row in comparisons if row.differences}
            if any(set(group) != changed for group in (self.resolutions, self.reasons, self.forms)):
                raise GoldSessionError()
            choices = {}
            for row in comparisons:
                if not row.differences:
                    continue
                value = self.resolutions[row.region_code].get()
                if value in {"A", "B"}:
                    record = row.annotation_a if value == "A" else row.annotation_b
                    final = {name: getattr(record, name) for name in SEMANTIC_FIELDS}
                elif value == "custom":
                    final = self.forms[row.region_code].values()
                elif value == "disputed":
                    final = None
                else:
                    raise GoldSessionError()
                choices[row.region_code] = dict(final=final, reason_code=self.reasons[row.region_code].get())
            self.session.adjudicate(choices)
            self.feedback.set("四部位裁定已追加；尚未冻结。")
        self._run(action)

    def freeze(self):
        def action():
            result = self.session.freeze()
            self._show_status(self.session.view())
            _text(self.output, f"Gold {result.gold_version} 已在当前内存冻结；未决区域：{result.unresolved_regions}\n"
                "仅固定记录；未决区域仍未解决。真实独立标注与真人准确性未验证。\n"
                "照片始终仅在内存处理；未单独授权并保存成功的标签关闭即丢失，已保存快照按保留期限保留。")
        self._run(action)

    def revise(self):
        def action():
            self.session.revise()
            self.render()
        self._run(action)

    def _select_record_store(self):
        selected = filedialog.askdirectory(parent=self.root, title="选择仓库外本地 NTFS 父目录；将使用其中 MeijianGoldRecords 专用目录")
        if not selected:
            return None
        return GoldRecordStore(Path(selected) / "MeijianGoldRecords")

    def save_record(self):
        def action():
            if self.session is None:
                raise GoldSessionError()
            preview = self.session.prepare_persistence()
            store = self._select_record_store()
            if store is None:
                self.feedback.set("本次保存已取消；本次未写入标签、密钥或目录；此前已保存的快照不变。")
                return
            days = simpledialog.askinteger("保留期限", "确认保留天数（1—30；下一步展示具体到期时间）", parent=self.root,
                minvalue=1, maxvalue=30, initialvalue=30)
            if days is None:
                self.feedback.set("本次保存已取消；本次未写入标签、密钥或目录；此前已保存的快照不变。")
                return
            if type(days) is not int or not 1 <= days <= 30:
                raise GoldRecordError()
            expires = datetime.now(timezone.utc) + timedelta(days=days)
            if messagebox.askyesnocancel(parent=self.root, title="单次磁盘持久化授权", default=messagebox.CANCEL,
                    message=f"仅保存 Gold {preview.gold_version} 的结构化标签、匿名关联及完整历史；不含任何图片或照片路径。\n"
                    f"未决区域：{preview.unresolved_regions}；单人模拟：{preview.single_person_simulation}。\n"
                    f"目标目录：{store.directory.path}\n到期：{expires.astimezone(timezone(timedelta(hours=8))).isoformat()}\n"
                    "将创建受限目录、当前用户 DPAPI 校验密钥和独立撤回锚点。JSON 为明文，HMAC 不代表加密、人员签名或准确性。\n"
                    "为拒绝旧备份重放，最小匿名撤回/删除状态独立保留，不随标签文件到期自动清除。\n"
                    "这不同于此前仅内存许可。是否确认本次标签写入？") is not True:
                self.feedback.set("未确认磁盘保存；本次未写入标签、密钥或目录；此前已保存的快照不变。")
                return
            permission = self.session.authorize_persistence(preview, directory=store.directory.path,
                approved=True, permission_ref=uuid4().hex, expires_at=expires)
            try:
                self._saved_record = store.save(self.session, permission)
            except GoldRecordError as error:
                self.feedback.set(f"GOLD_RECORD_INVALID / {error.reason}：本次保存未确认成功；内存 Gold 保留。磁盘状态或清理异常须人工核查，此前已保存快照须重新导入核验。")
                return
            self._record_store = store
            _text(self.output, f"Gold {preview.gold_version} 标签快照已单独授权保存；未决区域：{preview.unresolved_regions}\n"
                "关闭后按保留期限保留，使用前须重新导入核验。照片始终仅在内存处理；真实独立性与准确性未验证。")
            self.feedback.set(f"结构化标签已保存：{self._saved_record.record_id}；照片始终仅在内存处理。仅本地完整性，不证明标签准确或真实独立。")
        self._run(action)

    def import_record(self):
        def action():
            if self.session is not None:
                raise GoldSessionError()  # Do not expose historical answers to an active A/B session.
            selected = filedialog.askopenfilename(parent=self.root, title="明确选择已发布的 Gold 标签 JSON（只读）",
                filetypes=[("Gold JSON", "*.json")])
            if not selected:
                return
            try:
                store = GoldRecordStore(Path(selected).parent)
                record = store.load(Path(selected))
                view = record.read()
            finally:
                selected = None
            self._clear()
            self._loaded_record, self._record_store = record, store
            self.status.set(f"只读标签 · Gold {view.gold_version} · 未决区域：{view.unresolved_regions}\n"
                "结构/本地完整性通过；是否最新、授权现状、真实独立性及标签准确性仍待人工核实。")
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text="只读结构化历史（无照片）")
            text = tk.Text(tab, wrap="word")
            text.pack(fill="both", expand=True)
            _text(text, view.bundle.model_dump_json(indent=2))
            for button in self.buttons.values():
                button.configure(state="disabled")
        self._run(action)

    def _record_action(self, operation):
        def action():
            record = self._loaded_record or self._saved_record
            if operation == "cleanup_expired" and self._record_store is None:
                self._record_store = self._select_record_store()
                if self._record_store is None:
                    return
            if self._record_store is None or (record is None and operation != "cleanup_expired"):
                raise GoldRecordError()
            if messagebox.askyesnocancel(parent=self.root, title="确认标签管理操作", default=messagebox.CANCEL,
                    message="撤回将使相同授权范围的全部已知受管理副本失效；删除/清理不可恢复，不承诺物理擦除。是否执行本次操作？") is not True:
                return
            if self._loaded_record is not None:
                self._clear()
                self._loaded_record = None
                self.status.set("只读记录已释放；再次使用须重新导入核验。")
            if operation == "cleanup_expired":
                result = self._record_store.cleanup_expired(approved=True)
            else:
                result = getattr(self._record_store, operation)(record.record_id, approved=True)
            self.feedback.set(f"管理操作完成：删除 {result.deleted}；清理失败 {result.failed}。失败项未宣称已删除。")
        self._run(action)

    def delete_record(self):
        self._record_action("delete")

    def cleanup_records(self):
        self._record_action("cleanup_expired")

    def _release(self):
        if self._closed:
            return
        self._closed = True
        self._comparison_ready = False
        self.session = self.photo = None
        self._loaded_record = self._saved_record = self._record_store = None
        self.forms.clear()
        self.resolutions.clear()
        self.reasons.clear()
        # UI teardown runs on the Tk creation thread. Drop variables while the
        # window/interpreter are still live, rather than leaving them for GC.
        self.role = self.notice = self.status = self.feedback = None
        self.photo_source = self.authorization_ref = self.simulation = None
        for name in ("consent_flags", "person_refs"):
            getattr(self, name, {}).clear()
        try:
            self.image_label.configure(image="")
        except (tk.TclError, AttributeError):
            pass
        try:
            self.root.destroy()
        except (tk.TclError, AttributeError):
            pass

    def close(self):
        try:
            if self.session is not None:
                self.session.close()
        finally:
            self._release()

    def revoke(self):
        if self.session is not None:
            try:
                result = self.session.revoke()
                if result is not None and result.failed:
                    messagebox.showwarning(title="清理未完成", message="授权已撤回；部分受管理文件清理失败，需人工核查。")
            except GoldRecordError:
                messagebox.showerror(title="撤回状态无法确认", message="会话已关闭。持久撤回或清理未确认成功，禁止继续使用该存储，需人工核查。")
        elif self._loaded_record is not None:
            self._record_action("revoke")
        else:
            self.close()


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("GOLD_UI_ARGUMENT_INVALID")


def main(argv=None):
    root = app = session = None
    try:
        parser = _Parser(description="J1 local memory-only Gold annotation")
        parser.add_argument("--synthetic", action="store_true")
        args = parser.parse_args(argv)
        root = tk.Tk()
        if args.synthetic:
            session = GoldAnnotationSession.synthetic()
        app = GoldWindow(root, session=session)
        root.mainloop()
        return 0
    except Exception:
        print("GOLD_UI_UNAVAILABLE", file=sys.stderr)
        return 2
    finally:
        if app is not None:
            app.close()
        else:
            if session is not None:
                session.close()
            if root is not None:
                try:
                    root.destroy()
                except tk.TclError:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
