"""Independent paired-photo window, sharing Core-03 rendering and worker only."""

from argparse import ArgumentParser
from queue import Empty, Queue
from threading import Event
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText
import weakref

from PIL import ImageTk

from .evidence_viewer import EvidenceViewer
from .face_pilot import PilotError
from .media import PreprocessConfig
from .observation_experiment_ui import LABELS, _write
from .paired_report_session import _GuiPairedReportSession, paired_schema_version
from .structured_report_ui import PENDING_NOTICE, StructuredReportWindow, _WorkerFailure
from .structured_report import StructuredReportError, skin_texture_status
from .skin_texture_region import REGION as SKIN_TEXTURE_REGION
from . import strict_report as report_labels
from .candidate_diagnostics import GRAPH_RULES
from .strict_report import LABELS_BY_VERSION, REGIONS
from .vision_contract import Declarations
from .vision_provider import ProviderError, load_local_config

VIEWS = ("unknown", "front", "left_oblique", "right_oblique", "left_profile", "right_profile")
MIRRORS = ("unknown", "mirrored", "not_mirrored")


class PairedReportWindow(StructuredReportWindow):
    def __init__(self, root, *, oral=False, jawline=False, midface=False, upper_lid=False, brow=False,
                 forehead=False, glabella=False, lateral_canthus=False, under_eye=False, brow_tail=False,
                 eye_shape=False, tear_trough=False, mentolabial=False, mouth_corner=False, perioral_lines=False, marionette_lines=False, pericommissural_fullness=False, cheek_hollow=False, malar_crease=False, malar_profile=False, forehead_profile=False, brow_ridge=False, mandibular_angle=False, preauricular_transition=False, temple_contour=False, skin_texture=False, inner_c=False):
        # Own both input slots; inherited send/poll/render operate only on session/results.
        self.root = root
        self._oral, self._jawline, self._midface, self._upper_lid = oral, jawline, midface, upper_lid
        self._brow, self._forehead = brow, forehead
        self._glabella = glabella
        self._lateral_canthus = lateral_canthus
        self._under_eye = under_eye
        self._brow_tail = brow_tail
        self._eye_shape = eye_shape
        self._tear_trough = tear_trough
        self._mentolabial = mentolabial
        self._mouth_corner = mouth_corner
        self._preauricular_transition = preauricular_transition
        self._temple_contour = temple_contour
        self._skin_texture = skin_texture
        self._inner_c = inner_c
        self._mandibular_angle = mandibular_angle
        self._brow_ridge = brow_ridge
        self._forehead_profile = forehead_profile
        self._malar_profile = malar_profile
        self._malar_crease = malar_crease
        self._cheek_hollow = cheek_hollow
        self._pericommissural_fullness = pericommissural_fullness
        self._marionette_lines = marionette_lines
        self._perioral_lines = perioral_lines
        self._fixed_image_size = mouth_corner or perioral_lines or marionette_lines or pericommissural_fullness or cheek_hollow or malar_crease or malar_profile or forehead_profile or brow_ridge or mandibular_angle or preauricular_transition or temple_contour or skin_texture or inner_c
        version = paired_schema_version(oral=oral, jawline=jawline, midface=midface,
                                        upper_lid=upper_lid, brow=brow, forehead=forehead, glabella=glabella,
                                        lateral_canthus=lateral_canthus, under_eye=under_eye, brow_tail=brow_tail,
                                        eye_shape=eye_shape, tear_trough=tear_trough, mentolabial=mentolabial,
                                        mouth_corner=mouth_corner, perioral_lines=perioral_lines, marionette_lines=marionette_lines, pericommissural_fullness=pericommissural_fullness, cheek_hollow=cheek_hollow, malar_crease=malar_crease, malar_profile=malar_profile, forehead_profile=forehead_profile, brow_ridge=brow_ridge, mandibular_angle=mandibular_angle, preauricular_transition=preauricular_transition, temple_contour=temple_contour, skin_texture=skin_texture, inner_c=inner_c)
        self._schema_version = version
        self._region_names = LABELS_BY_VERSION[version]
        self._scope = {
            4: "四部位", 6: "六部位（含人中、唇红）", 7: "七部位（含人中、唇红、下颌缘）",
            9: "九部位（含颊部、鼻唇沟）",
            10: "十部位（含上睑）",
            11: "十一部位（含眉部）",
            12: "十二部位（含额部横线）",
            13: "十三部位（含眉间线条）",
            14: "十四部位（含外眼角细线）",
            15: "十五部位（含眼下明暗）",
            16: "十六部位（含眉尾）",
            18: "十八部位（含眼裂上缘和下睑邻缘）",
            19: "十九部位（含眼下内侧折线）",
            20: "二十部位（含下唇至颏部过渡）",
            21: "二十一部位（含口角形态）",
            22: "二十二部位（含口周纹）",
            23: "二十三部位（含木偶纹）",
            24: "二十四部位（含口角囊袋）",
            25: "二十五部位（含颊凹）",
            26: "二十六部位（含颧颊斜向折线）",
            27: "二十七部位（含颧颊侧面轮廓）",
            28: "二十八部位（含额部侧面轮廓）",
            29: "二十九部位（含眉上局部轮廓）",
            30: "三十部位（含下颌后部局部转折）",
            31: "三十一部位（含耳前侧颊衔接）",
            32: "三十二部位（含太阳穴轮廓）",
            33: "三十三部位（含面颊粗略纹理）",
            34: "三十四部位（含内 C 单段）",
        }[len(self._region_names)]
        self._closed = self._running = self._used = False
        self._session = self._result = self._report_view = self._poll_id = self.summary = None
        self.details = self._viewer = self._fullness_evidence = None
        self._setup_toggle = None
        self.observation_lists, self.evidence_buttons, self._evidence_frames = {}, {}, {}
        self._observation_bindings = {}
        self.evidence_captions = []
        self._selected = ["", ""]
        self._photo_images = {}
        self._queue, self._stopped = Queue(), Event()
        self.outputs, self.labels, self.label_controls, self.consents = {}, {}, {}, {}
        self.photo_labels, self.selections = [], []
        self.source = tk.StringVar(root, "unknown")
        self.reduce_images = None if self._fixed_image_size else tk.BooleanVar(root, False)
        self.views = [tk.StringVar(root, "unknown") for _ in range(2)]
        self.mirrors = [tk.StringVar(root, "unknown") for _ in range(2)]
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
        def resized(event):
            app = owner()
            if app is not None and not app._closed:
                app._resize_photo()
        self._poll_callback = lambda: owner() is not None and owner()._poll()
        try:
            root.title(f"美见 V2 · 双图{self._scope}结构化报告实验")
            root.geometry("1260x900")
            root.minsize(1000, 740)
            root.protocol("WM_DELETE_WINDOW", self.close)
            root.report_callback_exception = failed
            root.bind("<Destroy>", destroyed, add="+")
            self._header = ttk.Frame(root, padding=(16, 8, 16, 0))
            self._header.pack(fill="x")
            ttk.Label(self._header, text="双图联合报告" if self._inner_c else "正面＋侧面 · 双图联合报告",
                      font=("Microsoft YaHei UI", 18, "bold")).pack(anchor="w")
            ttk.Label(self._header, text="仅本机实验 · 同一人同次拍摄 · 两图一起最多1笔收费请求 · 零自动重试").pack(anchor="w")
            self._setup_panel = top = ttk.Frame(root, padding=(16, 0, 16, 8))
            top.pack(fill="x")
            if self._midface:
                ttk.Label(top, text="拍摄颊部、鼻唇沟时请保持自然放松的表情，使用均匀光线。").pack(anchor="w")
            if self._upper_lid:
                ttk.Label(top, text="正面拍摄时请自然睁眼、使用均匀光线，并避开镜片反光。").pack(anchor="w")
            if self._brow:
                ttk.Label(top, text="正面拍摄时请使用均匀光线，露出眉毛外缘，避免刘海遮挡。").pack(anchor="w")
            if self._forehead:
                ttk.Label(top, text="正面拍摄时放松表情、避免抬眉，露出额部并使用均匀光线。").pack(anchor="w")
            if self._glabella:
                ttk.Label(top, text="正面拍摄时放松表情、避免皱眉和抬眉，露出两眉之间并使用均匀光线。").pack(anchor="w")
            if self._lateral_canthus:
                ttk.Label(top, text="正面拍摄时放松表情、自然睁眼，露出外眼角，避免镜框遮挡和反光。").pack(anchor="w")
            if self._under_eye:
                ttk.Label(top, text="正面拍摄时请使用均匀光线，露出眼下和邻近皮肤，避免镜片反光。").pack(anchor="w")
            if self._brow_tail:
                ttk.Label(top, text="正面拍摄时请露出相邻眉身和眉尾端点，避免刘海遮挡，并使用均匀光线。").pack(anchor="w")
            if self._eye_shape:
                ttk.Label(top, text="正面拍摄时请自然睁眼、视线朝前、表情放松，使用均匀光线，避免遮挡和镜片反光。").pack(anchor="w")
            if self._tear_trough:
                ttk.Label(top, text="正面拍摄时请自然睁眼、表情放松，露出内眼角、下睑和相邻上颊，并使用均匀光线。").pack(anchor="w")
            if self._mentolabial or self._fixed_image_size:
                ttk.Label(top, text="拍摄下唇至颏部过渡时，请自然闭唇、保持放松，用近90°侧面露出下唇和下巴。").pack(anchor="w")
            if self._fixed_image_size:
                ttk.Label(top, text="拍摄口角时请自然闭唇、放松表情，保持正面并露出上下唇外缘交会处。").pack(anchor="w")
            if self._perioral_lines or self._marionette_lines or self._pericommissural_fullness or self._cheek_hollow or self._malar_crease or self._malar_profile or self._forehead_profile or self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="拍摄口周纹时请保持正面、自然闭唇、放松表情，露出上唇红缘和上方皮肤。").pack(anchor="w")
            if self._marionette_lines or self._pericommissural_fullness or self._cheek_hollow or self._malar_crease or self._malar_profile or self._forehead_profile or self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="拍摄木偶纹时请保持正面、自然闭唇、放松表情，露出口角和下方皮肤。").pack(anchor="w")
            if self._pericommissural_fullness or self._cheek_hollow or self._malar_crease or self._malar_profile or self._forehead_profile or self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="拍摄口角囊袋时请正面自然闭唇，放松表情，均匀照亮口角外下方。").pack(anchor="w")
            if self._cheek_hollow or self._malar_crease or self._malar_profile or self._forehead_profile or self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="拍摄颊部时请保持正面、放松表情，以均匀柔光照亮两颊。").pack(anchor="w")
            if self._malar_crease or self._malar_profile or self._forehead_profile or self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="拍摄颧颊斜向折线时请露出眼下与颧颊区域，避开镜框遮挡。").pack(anchor="w")
            if self._malar_profile or self._forehead_profile or self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="颧颊侧面轮廓请用近90°侧面拍摄，露出眼外侧至上颊并避开头发遮挡。").pack(anchor="w")
            if self._forehead_profile or self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="额部侧面轮廓请用近90°侧面拍摄，放松眉部并露出眉上额部外缘。").pack(anchor="w")
            if self._brow_ridge or self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="眉上局部轮廓请用近90°侧面拍摄，放松眉部并露出眉上至眼眶上方。").pack(anchor="w")
            if self._mandibular_angle or self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="下颌后部请用近90°侧面拍摄，放松表情并露出下颌后下缘。").pack(anchor="w")
            if self._preauricular_transition or self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="耳前侧颊衔接请用近90°侧面拍摄，露出耳前和相邻侧颊，避开头发和镜腿遮挡。").pack(anchor="w")
            if self._temple_contour or self._skin_texture or self._inner_c:
                ttk.Label(top, text="太阳穴轮廓请用近90°侧面拍摄，露出眉尾外上方颞侧皮肤，避开头发和镜腿遮挡。").pack(anchor="w")
            if self._inner_c:
                ttk.Label(top, text="内 C 需一张能看清眉弓鼻侧至鼻根路径的斜侧图；另一张按需选正面或近90°侧面。").pack(anchor="w")
            for index, target in enumerate(("声明对应角度", "声明对应角度") if self._inner_c else ("正面", "近90°侧面")):
                row = ttk.Frame(top)
                row.pack(fill="x", pady=3)
                ttk.Button(row, text=f"选择/补拍 P0{index + 1}（{target}）",
                    command=lambda i=index: self.select_photo(i)).pack(side="left")
                selected = ttk.Label(row, text="尚未选图", width=10, padding=(5, 0))
                selected.pack(side="left")
                self.selections.append(selected)
                ttk.Label(row, text="声明视角").pack(side="left")
                ttk.Combobox(row, textvariable=self.views[index], values=VIEWS, state="readonly", width=16).pack(
                    side="left", padx=4)
                ttk.Label(row, text="镜像").pack(side="left")
                ttk.Combobox(row, textvariable=self.mirrors[index], values=MIRRORS, state="readonly", width=14).pack(
                    side="left", padx=4)
            row = ttk.Frame(top)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text="来源").pack(side="left")
            ttk.Combobox(row, textvariable=self.source, values=("unknown", "self", "authorized_subject"),
                state="readonly", width=19).pack(side="left", padx=4)
            ttk.Label(row, text="self=本人；authorized_subject=已授权他人；视角/镜像不确定保留unknown").pack(side="left")
            row = ttk.Frame(top)
            row.pack(fill="x", pady=3)
            if self._fixed_image_size:
                ttk.Label(row, text="两张照片固定最长边 1280 像素，小图不放大。缩图可能减少细节。").pack(side="left")
            else:
                ttk.Checkbutton(row, text="本次两图缩至最长边2048像素（可能减少细节；更改后需重新确认）",
                    variable=self.reduce_images).pack(side="left")
            row = ttk.Frame(top)
            row.pack(fill="x", pady=3)
            for name, label in (("adult_confirmed", "被摄者成年"), ("same_person_same_session", "同一人同次拍摄"),
                ("processing_consent", "同意整组本地处理"), ("transfer_consent", "核对服务后同意整组外传")):
                var = tk.BooleanVar(root, False)
                self.consents[name] = var
                ttk.Checkbutton(row, text=label, variable=var).pack(side="left", padx=(0, 10))
            ttk.Button(row, text="准备整组发送", command=self.prepare).pack(side="right")
            self.disclosure = ScrolledText(top, height=6, wrap="word", state="disabled", undo=False,
                exportselection=False, font=("Microsoft YaHei UI", 9))
            self.disclosure.pack(fill="x", pady=3)
            row = ttk.Frame(top)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text="输入本次整组确认短语：").pack(side="left")
            self.challenge_entry = ttk.Entry(row, width=58, exportselection=False)
            self.challenge_entry.pack(side="left", fill="x", expand=True, padx=4)
            self.send_button = ttk.Button(row, text="确认两图并发送一次", command=self.send, state="disabled")
            self.send_button.pack(side="right")
            footer = ttk.Frame(root, padding=(16, 8))
            footer.pack(side="bottom", fill="x")
            ttk.Button(footer, text="关闭并清空", command=self.close).pack(side="right")
            ttk.Button(footer, text="清空本次", command=self.clear).pack(side="right", padx=8)
            self.reveal_button = ttk.Button(footer, text="返回整体小结", command=self.reveal, state="disabled")
            self.reveal_button.pack(side="left")
            self.status = ttk.Label(root, text="选择两张照片，逐图声明未知可保留；补拍后必须重新确认整组。",
                padding=(16, 4), wraplength=1150)
            self.status.pack(side="bottom", fill="x")
            body = ttk.Panedwindow(root, orient="horizontal")
            body.pack(fill="both", expand=True, padx=16)
            left, right = ttk.Frame(body, width=600, padding=6), ttk.Frame(body, width=600, padding=6)
            left.grid_propagate(False)
            right.pack_propagate(False)
            body.add(left, weight=1)
            body.add(right, weight=1)
            left.columnconfigure(0, weight=1)
            for index, target in enumerate(("声明对应角度", "声明对应角度") if self._inner_c else ("正面", "近90°侧面")):
                left.rowconfigure(index, weight=1, uniform="photos")
                frame = ttk.Frame(left)
                frame.grid(row=index, column=0, sticky="nsew", pady=3)
                frame.grid_propagate(False)
                frame.columnconfigure(0, weight=1)
                frame.rowconfigure(1, weight=1)
                ttk.Label(frame, text=f"P0{index + 1} · 拍摄目标：{target}（不代替实际视角）").grid(row=0, sticky="w")
                label = ttk.Label(frame, text="准备整组后显示同方向缩略预览", anchor="center")
                label.grid(row=1, column=0, sticky="nsew")
                label.bind("<Configure>", resized, add="+")
                self.photo_labels.append(label)
                caption = ttk.Label(frame, text=f"P0{index + 1} · 本次输入预览（非结论依据）")
                caption.grid(row=2, column=0, sticky="w")
                self.evidence_captions.append(caption)
            self.notice = ttk.Label(right, text=PENDING_NOTICE, wraplength=560, foreground="#79552d")
            self.notice.pack(fill="x", pady=(0, 6))
            self._notebook = ttk.Notebook(right)
            self._notebook.pack(fill="both", expand=True)
            self._summary_panel = ttk.Frame(self._notebook, padding=8)
            self._notebook.add(self._summary_panel, text="整体小结")
            self.summary = ScrolledText(self._summary_panel, wrap="word", state="disabled", undo=False,
                exportselection=False, font=("Microsoft YaHei UI", 10), padx=8, pady=8)
            self.summary.pack(fill="both", expand=True)
            self._fullness_evidence = ttk.Frame(self._summary_panel)
            for code, name in self._region_names.items():
                panel = ttk.Frame(self._notebook, padding=8)
                short_tabs = len(self._region_names) >= 7
                title = name.split("/")[0]
                tab_text = title if short_tabs or code not in REGIONS else code + " " + title
                self._notebook.add(panel, text=tab_text)
                tree = ttk.Treeview(panel, show="tree", selectmode="browse", height=2)
                tree.pack(fill="x", pady=(0, 3))
                self.observation_lists[code] = tree
                buttons = ttk.Frame(panel)
                buttons.pack(fill="x", pady=3)
                self._evidence_frames[code] = buttons
                self.evidence_buttons[code] = {}
                out = ScrolledText(panel, height=4, wrap="word", state="disabled", undo=False,
                    exportselection=False, font=("Microsoft YaHei UI", 11))
                self.outputs[code] = out
                self.labels[code] = tk.StringVar(root, LABELS[0])
                feedback = ttk.Frame(panel)
                feedback.pack(side="bottom", fill="x")
                ttk.Label(feedback, text="对照照片后的个人判断（仅本次内存，不代表准确率）：").pack(anchor="w", pady=4)
                control = ttk.Combobox(feedback, textvariable=self.labels[code], values=LABELS, state="disabled")
                control.pack(anchor="w")
                self.label_controls[code] = control
                out.pack(fill="both", expand=True)
            detail_panel = ttk.Frame(self._notebook, padding=8)
            self._notebook.add(detail_panel, text="技术详情")
            self.details = ScrolledText(detail_panel, wrap="word", state="disabled", undo=False,
                exportselection=False, font=("Microsoft YaHei UI", 9))
            self.details.pack(fill="both", expand=True)
            self._notebook.bind("<<NotebookTabChanged>>", lambda event: owner() is not None and
                not owner()._closed and owner()._reset_choice())
            if self._eye_shape or self._tear_trough or self._mentolabial or self._fixed_image_size:
                notebook = self._notebook
                ttk.Style(notebook).layout("Report.TNotebook.Tab", [])
                notebook.configure(style="Report.TNotebook")
                sections = tuple(notebook.tab(tab, "text") for tab in notebook.tabs())
                self._report_section = ttk.Combobox(right, values=sections, state="readonly")
                selector = self._report_section
                selector.current(0)
                selector.pack(fill="x", before=notebook, pady=(0, 4))
                selector.bind("<<ComboboxSelected>>", lambda event: notebook.select(selector.current()))
                notebook.bind("<<NotebookTabChanged>>",
                    lambda event: selector.current(notebook.index("current")), add="+")
                self._setup_toggle = ttk.Button(footer, text="展开照片与发送设置",
                    command=lambda: self._show_setup(not self._setup_panel.winfo_manager()))
            def wrapped(event):
                app = owner()
                if app is not None and not app._closed:
                    app.notice.configure(wraplength=max(200, event.width - 16))
            right.bind("<Configure>", wrapped, add="+")
            def root_resized(event):
                app = owner()
                if app is not None and not app._closed and event.widget is app.root:
                    app.status.configure(wraplength=max(300, event.width - 32))
            root.bind("<Configure>", root_resized, add="+")
            for var in [self.source, *self.views, *self.mirrors, *self.consents.values()]:
                var.trace_add("write", changed)
            if self.reduce_images is not None:
                self.reduce_images.trace_add("write", changed)
        except BaseException:
            self.close()
            raise

    def _resize_photo(self):
        if self._closed or self._session is None:
            return
        for pid, label in zip(("P01", "P02"), self.photo_labels):
            image = self._session.preview_image(pid)
            try:
                image.thumbnail((max(1, label.winfo_width()), max(1, label.winfo_height())))
                label.configure(image="")
                self._photo_images.pop(pid, None)
                self._photo_images[pid] = ImageTk.PhotoImage(image, master=self.root)
                label.configure(image=self._photo_images[pid], text="")
            finally:
                image.close()

    def _show_setup(self, visible):
        if visible:
            self._setup_panel.pack(fill="x", after=self._header)
        else:
            self._setup_panel.pack_forget()
        self._setup_toggle.configure(text="收起照片与发送设置" if visible else "展开照片与发送设置")

    def _invalidate(self):
        self._clear_evidence()
        if self._setup_toggle is not None:
            self._show_setup(True)
            self._setup_toggle.pack_forget()
        self._stopped.set()
        if self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
            self._poll_id = None
        if self._session is not None:
            self._session.close()
        self._session = self._result = self._report_view = None
        self._running = self._used = False
        self._photo_images.clear()
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break
        self._queue, self._stopped = Queue(), Event()
        for label in self.photo_labels:
            label.configure(image="", text="准备整组后显示同方向缩略预览")
        self.send_button.configure(state="disabled")
        self.reveal_button.configure(state="disabled")
        self.challenge_entry.delete(0, "end")
        _write(self.disclosure, "")
        _write(self.summary, "")
        for code in self.outputs:
            _write(self.outputs[code], "")
            self.labels[code].set(LABELS[0])
            self.label_controls[code].configure(state="disabled")
        self.notice.configure(text=PENDING_NOTICE)
        self.status.configure(text="整组确认已失效；照片或声明改变后重新准备。发送后取消不保证撤回或退款。")

    def select_photo(self, index):
        if self._closed:
            return
        self._invalidate()
        self._selected[index] = filedialog.askopenfilename(parent=self.root,
            title=f"选择本次授权的 P0{index + 1} 照片", filetypes=[("JPEG / PNG", "*.jpg *.jpeg *.png")]) or ""
        self.selections[index].configure(text="已选本地图" if self._selected[index] else "尚未选图")

    def prepare(self):
        if self._closed:
            return
        self._invalidate()
        if not all(self._selected) or self.source.get() not in {"self", "authorized_subject"} or not all(
                var.get() for var in self.consents.values()):
            self.status.configure(text="请先选择两张照片并确认整组来源、成年、同人同次及处理/外传声明；尚未读取配置或发送。")
            return
        try:
            mode = ("max_edge_1280" if self._fixed_image_size
                    else "max_edge_2048" if self.reduce_images.get() else "preserve")
            preprocessing = PreprocessConfig(mode)
            declarations = Declarations(photo_source=self.source.get(), **{k: v.get() for k, v in self.consents.items()})
            session = _GuiPairedReportSession(tuple(self._selected), declarations=declarations,
                views=tuple(v.get() for v in self.views), mirrors=tuple(v.get() for v in self.mirrors),
                config=load_local_config(),
                oral=self._oral, jawline=self._jawline, midface=self._midface, upper_lid=self._upper_lid, brow=self._brow,
                forehead=self._forehead, glabella=self._glabella, lateral_canthus=self._lateral_canthus,
                under_eye=self._under_eye, brow_tail=self._brow_tail, eye_shape=self._eye_shape,
                tear_trough=self._tear_trough, mentolabial=self._mentolabial, mouth_corner=self._mouth_corner,
                perioral_lines=self._perioral_lines, marionette_lines=self._marionette_lines,
                pericommissural_fullness=self._pericommissural_fullness, cheek_hollow=self._cheek_hollow, malar_crease=self._malar_crease, malar_profile=self._malar_profile, forehead_profile=self._forehead_profile, brow_ridge=self._brow_ridge, mandibular_angle=self._mandibular_angle, preauricular_transition=self._preauricular_transition, temple_contour=self._temple_contour, skin_texture=self._skin_texture, inner_c=self._inner_c,
                preprocess_config=preprocessing)
            self._session = session
            self._resize_photo()
            c = session.confirmation
            scope = self._scope
            lines = [f"接收服务/中转地址：{c.endpoint}；模型请求标识：{c.model_id}；协议：{c.protocol}",
                f"用途：同人同次双图联合{scope}结构化候选报告；2张规范化PNG在同一请求发送。",
                "本次内存预览最长边至多2048像素，小图不放大；结束本次、换图或关闭后清除；不保存照片或报告。"]
            if self._fixed_image_size:
                processing = "固定最长边1280像素，小图不放大，可能减少细节"
            else:
                processing = ("已主动选择最长边2048像素，可能减少细节"
                    if preprocessing.max_edge else "保留原尺寸，不自动缩图")
            lines.append(f"图片处理：{processing}；版本：{session.metadata[0].preprocess_version}；"
                f"完整请求体：{session.request_bytes / (1024 * 1024):.2f} MiB（本地上限16 MiB）。")
            for i, m in enumerate(session.metadata):
                lines.append(f"{m.photo_id}：{m.output_size[0]}×{m.output_size[1]}；技术质量：{m.technical_quality}；"
                    f"声明：{self.views[i].get()} / {self.mirrors[i].get()}（方向仍未知，不代表独立核验）。")
            if self._inner_c:
                lines.append(f"本次请求输出上限：{session.max_output_tokens} token；上游实际限制和费用未知。")
            lines.extend(["最多1笔收费请求、零重试，失败也可能收费；两图费用未知。第三方留存/训练/转交政策未知，发送后不保证撤回。",
                f"Prompt：{session.prompt_version}；超时：{session.timeout_seconds}秒；实际模型版本及上游身份未知；双图协议与真人效果未验证。",
                f"本次整组确认短语（120秒内有效）：{session.challenge}"])
            _write(self.disclosure, "\n".join(lines))
            self.send_button.configure(state="normal")
            self.status.configure(text=f"核对P01/P02两张照片、逐图声明和接收服务，再输入整组短语发送一次；不保证{scope}完整。")
        except (ProviderError, PilotError) as error:
            self._invalidate()
            code = str(error)
            if code in {"REQUEST_TOO_LARGE", "MODEL_INPUT_LIMIT"}:
                if self._fixed_image_size:
                    action = "已固定最长边 1280，请重新选择请求体更小的照片。"
                else:
                    action = ("可主动勾选最长边2048像素后重新准备、核对预览并确认整组。"
                        if not self.reduce_images.get() else "缩图后仍超限，请重新选择像素更小的照片。")
                self.status.configure(text=f"准备失败；{code}：规范化PNG或完整请求体超出本地发送上限；"
                    f"尚未外传。{action}"
                    + ("不会进一步缩图、拆单或重试。" if self._fixed_image_size else "不会自动缩图、拆单或重试。"))
            else:
                self.status.configure(text="准备失败；" + code)
        except Exception:
            self._invalidate()
            self.status.configure(text="准备失败；PAIRED_REPORT_PREPARE_FAILED")

    def _reset_choice(self, restore=True):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        for tree in self.observation_lists.values():
            if tree.selection():
                tree.selection_remove(*tree.selection())
        for i, caption in enumerate(self.evidence_captions):
            caption.configure(text=f"P0{i + 1} · 本次输入预览（非结论依据）")
        if restore and self._report_view is not None:
            try:
                report = self._session.project(self._result)
                for region in report.regions:
                    _write(self.outputs[region.code], self._region_text(report, region))
                    if report.status in {"completed", "partial"} and region.conclusion in {
                            "candidate_observed", "no_candidate_returned"}:
                        self._buttons(region, self._session, self._result)
            except Exception:
                self._display_error("STRUCTURED_REPORT_DISPLAY_FAILED；本次不会重新发送。")

    def _clear_evidence(self):
        try:
            self._reset_choice(restore=False)
            if self._fullness_evidence is not None:
                for button in self._fullness_evidence.winfo_children():
                    button.destroy()
                self._fullness_evidence.pack_forget()
            for code, tree in self.observation_lists.items():
                binding = self._observation_bindings.pop(code, None)
                if binding is not None:
                    tree.unbind("<<TreeviewSelect>>", binding)
                tree.delete(*tree.get_children())
            for code, buttons in self.evidence_buttons.items():
                for button in buttons.values():
                    button.destroy()
                buttons.clear()
            if self.details is not None:
                _write(self.details, "")
        except tk.TclError:
            # Destroy may already have removed descendants; Python references
            # must still be dropped without touching the late worker.
            if self._viewer is not None:
                self._viewer.close()
                self._viewer = None

    def _region_text(self, report, region, observation=None, *, guidance=None):
        if guidance is None:
            guidance = self._session.project_guidance(self._result)
        if report.status == "failed":
            return region.text
        lines = [f"{report_labels.ASSESSMENT[region.assessment]}；{report_labels.CONCLUSION[region.conclusion]}。"]
        if region.conclusion == "no_candidate_returned":
            lines.append("本次未返回候选观察，不代表正常。可查看部位评估依据。")
        for obs in (region.observations if observation is None else (observation,)):
            lines.append(obs.text + "\n依据：" + "、".join(
                f"{e.photo_id} / 模型观察视角：{report_labels.VIEWS[e.view]} / {report_labels.SUBREGIONS[e.subregion]}"
                for e in obs.evidence))
        if region.code == SKIN_TEXTURE_REGION:
            lines.extend(skin_texture_status(obs.subregion for obs in region.observations))
        reason_labels = report_labels.REASONS | {"missing_view": "本次缺少目标的可用支持记录，不代表物理上没有该角度照片"}
        if (self._tear_trough or self._mentolabial or self._fixed_image_size) and region.code in {"B04", "B07", "B08", "C08"}:
            specific = report_labels.region_reason_labels(region.code, self._schema_version)
            field = "missing_view" if region.code in {"B04", "B08"} else "assessment_incomplete"
            reason_labels[field] = specific[field]
        lines.append("局限：" + ("、".join(reason_labels[c] for c in region.limitations) or "本次未记录该类限制"))
        direction_note = report_labels.region_direction_note(
            region.code, region.assessment, report.photos, self._schema_version)
        if direction_note:
            lines.append(direction_note)
        for item in guidance.items:
            if item.basis.region_code != region.code:
                continue
            target = region.title + (" / " + report_labels.SUBREGIONS[item.basis.subregion] if item.basis.subregion else "")
            kind = {"capture": "拍摄指导", "metadata_check": "方向核对", "scope_check": "范围检查"}[item.kind]
            lines.append(f"{kind}：{target}\n为什么：{item.why_text}\n怎么做：{item.action_text}"
                f"\n角度：{item.view_text}\n限制：{item.limitation_text}")
        for photo in report.photos:
            part = next(p for p in photo.region_checks if p.code == region.code)
            visibility = {"complete": "全部目标子部位可见", "partial": "部分可见", "none": "不可见", "unknown": "可见性未知"}
            visible = "、".join(report_labels.SUBREGIONS[s] for s in part.visible_subregions) or "未记录可见子部位"
            features = {"texture": "粗略纹理", "contour": "轮廓", "transition": "衔接", "shadow": "光影", "asymmetry": "两侧差异",
                        "relative_projection": "相对下唇位置", "crease": "折线"}
            supported = "；".join(report_labels.SUBREGIONS[sub] + "：" + "、".join(features[f] for f in fs)
                                 for sub, fs in part.supported_features) or "未记录支持属性"
            reasons = "、".join(reason_labels[c] for c in part.reason_codes) or "本次未记录该类限制"
            if not part.reason_codes and part.visibility != "complete":
                reasons = report_labels.MISSING_REGION_REASON_TEXT
            lines.append(f"{photo.photo_id}逐图记录（模型候选，非独立核验/结论依据）：{visibility[part.visibility]}；{visible}；{supported}；{reasons}。")
        return "\n\n".join(lines)

    def _buttons(self, region, session, result, observation=None):
        buttons = self.evidence_buttons[region.code]
        for button in buttons.values():
            button.destroy()
        buttons.clear()
        ids = tuple(e.photo_id for e in observation.evidence) if observation else region.evidence_photo_ids
        oid = observation.observation_id if observation else None
        owner = weakref.ref(self)
        for pid in ids:
            def show(p=pid):
                app = owner()
                if app is not None:
                    app._show_evidence(session, result, region.code, oid, p)
            button = ttk.Button(self._evidence_frames[region.code],
                text=f"查看{pid}" + ("依据" if observation else "部位评估依据"), command=show)
            button.pack(side="left", padx=(0, 5))
            buttons[pid] = button

    def _select_observation(self, code, session, result):
        if self._closed or self._session is not session or self._result is not result:
            return
        selected = self.observation_lists[code].selection()
        if not selected:
            return
        try:
            report = session.project(result)
            region = next(r for r in report.regions if r.code == code)
            obs = next(o for o in region.observations if o.observation_id == selected[0])
            ids = tuple(e.photo_id for e in obs.evidence)
            for i, caption in enumerate(self.evidence_captions):
                pid = f"P0{i + 1}"
                caption.configure(text=pid + (" · 当前观察依据" if pid in ids else " · 未被当前观察引用"))
            self._buttons(region, session, result, obs)
            _write(self.outputs[code], self._region_text(report, region, obs))
            if self._viewer is not None:
                self._show_evidence(session, result, code, obs.observation_id, ids[0])
        except Exception:
            self._evidence_failed(session, result)

    def _evidence_failed(self, session, result):
        if self._closed or self._session is not session or self._result is not result:
            return
        self._reset_choice()
        if self._report_view is None:
            return  # Reset already failed closed; preserve its display error.
        try:
            session.project(result)
        except Exception:
            self._display_error("STRUCTURED_REPORT_DISPLAY_FAILED；本次不会重新发送。")
            return
        self.status.configure(text="当前依据不可用，请返回本次报告；不会重新发送。")

    def _show_evidence(self, session, result, code, oid, pid, *, show_source=False):
        if self._closed or self._session is not session or self._result is not result:
            return
        try:
            report = session.project(result)
            with session.evidence_image(result, region_code=code, observation_id=oid, photo_id=pid) as image:
                size = image.size
            photo = next(p for p in report.photos if p.photo_id == pid)
            description = (f"{pid}；{'观察依据' if oid is not None else '部位评估依据'}；"
                f"声明视角：{report_labels.VIEWS[photo.declared_view]}；模型观察视角：{report_labels.VIEWS[photo.observed_view]}"
                f"（非独立核验）；本地预览{size[0]}×{size[1]}；缩小预览可能减少细节，1:1不代表原图全部细节。")
            if show_source:
                region = next(r for r in report.regions if r.code == code)
                observation = next(o for o in region.observations if o.observation_id == oid)
                description += f"\n来源部位：{region.title}。{observation.text}"
            owner = weakref.ref(self)
            def fetch():
                app = owner()
                if app is None or app._closed or app._session is not session or app._result is not result:
                    raise StructuredReportError()
                return session.evidence_image(result, region_code=code, observation_id=oid, photo_id=pid)
            def closed():
                app = owner()
                if app is not None:
                    app._viewer = None
            def failed():
                app = owner()
                if app is not None:
                    app._evidence_failed(session, result)
            if self._viewer is None:
                self._viewer = EvidenceViewer(self.root, on_close=closed, on_error=failed)
            self._viewer.show(fetch, description)
        except Exception:
            self._evidence_failed(session, result)

    def _display_error(self, text):
        self._clear_evidence()
        super()._display_error(text)

    def _render(self, include_text):
        if type(self._result) is _WorkerFailure:
            super()._render(include_text)
            return
        try:
            report = self._session.project(self._result)
            guidance = self._session.project_guidance(self._result)
            self._clear_evidence()
            quality = {"accepted": "通过已实现的技术检查", "limited": "技术质量受限", "rejected": "技术检查未通过"}
            checks = "\n".join(f"{p.photo_id}：{quality[p.technical_quality]}；" +
                ("、".join(report_labels.QUALITY_REASONS[c] for c in p.quality_reasons) or "本次未记录质量限制")
                for p in report.photos)
            failure_reason = ""
            if report.status == "failed" and self._result.contract_diagnostic is not None:
                diagnostic = self._result.contract_diagnostic
                if diagnostic.category == "graph_rule" and diagnostic.location in GRAPH_RULES:
                    failure_reason = "\n\n失败原因：" + GRAPH_RULES[diagnostic.location] + "。具体项见技术详情。"
            if report.status == "failed" and self._result.http_status == 413 and self._fixed_image_size:
                action = "已使用最长边 1280，请核对接收服务的大小限制或选择更小的照片。"
                failure_reason = (f"\n\n远端报告请求内容过大（HTTP 413）。"
                    f"本次完整请求体：{self._session.request_bytes:,} 字节。{action}不会自动重试。")
            if (self._temple_contour or self._skin_texture or self._inner_c) and report.error_code == "PROVIDER_TIMEOUT":
                failure_reason = (f"\n\n本次读取超时预算为 {self._session.timeout_seconds} 秒。"
                    f"发送后超过 {self._session.timeout_seconds} 秒返回的结果不会发布。"
                    "超时阶段见技术详情；重新发送须重新确认。")
            _write(self.summary, report.overview + failure_reason + ("\n\n本地技术质量检查（不等于部位可评估）：\n" + checks
                if report.photos else "") + "\n\n" + guidance.notice_text)
            _write(self.details, "本地显示版本：" + report.display_version + "；指导显示版本：" + guidance.display_version
                + "\n\n" + report.full_text + (failure_reason if self._result.http_status == 413
                    or (self._temple_contour or self._skin_texture or self._inner_c) and report.error_code == "PROVIDER_TIMEOUT" else ""))
            owner, session, result = weakref.ref(self), self._session, self._result
            summary_groups = (report.fullness_summary or ()) + (report.contour_overview or ())
            if summary_groups:
                self._fullness_evidence.pack(fill="x", before=self.summary.frame, pady=(0, 4))
                for row, group in enumerate(summary_groups):
                    for column, item in enumerate(group.items):
                        def show(item=item):
                            app = owner()
                            if app is not None:
                                app._show_evidence(session, result, item.region_code, item.observation_id,
                                                   item.photo_id, show_source=True)
                        ttk.Button(self._fullness_evidence, text=f"{item.photo_id} · {item.title}依据",
                                   command=show).grid(row=row, column=column, sticky="w", padx=(0, 4))
            for region in report.regions:
                code = region.code
                _write(self.outputs[code], self._region_text(report, region, guidance=guidance))
                enabled = report.status in {"completed", "partial"} and region.conclusion in {
                    "candidate_observed", "no_candidate_returned"}
                self.label_controls[code].configure(state="readonly" if enabled else "disabled")
                tree = self.observation_lists[code]
                for obs in region.observations:
                    tree.insert("", "end", iid=obs.observation_id, text=report_labels.SUBREGIONS[obs.subregion] + " · " +
                        report_labels.appearance_text(obs) + " · " + "、".join(e.photo_id for e in obs.evidence))
                def selected(event, c=code):
                    app = owner()
                    if app is not None:
                        app._select_observation(c, session, result)
                self._observation_bindings[code] = tree.bind("<<TreeviewSelect>>", selected)
                if enabled:
                    self._buttons(region, session, result)
            self.notice.configure(text=report.notice)
            self.status.configure(text=f"报告状态：{report.status}；固定错误：{report.error_code or '无'}；"
                f"真实调用标记：{report.remote_api_called}；只读展示，不自动重试。")
            self.reveal_button.configure(state="normal")
            self._report_view = report
            self._notebook.select(self._summary_panel)
            if self._setup_toggle is not None:
                self._show_setup(False)
                self._setup_toggle.pack(side="left", padx=8)
        except Exception:
            self._display_error("STRUCTURED_REPORT_DISPLAY_FAILED；本次不会重新发送。")

    def reveal(self):
        if not self._closed and self._report_view is not None:
            self._reset_choice()
            self._notebook.select(self._summary_panel)
            if self._setup_toggle is not None:
                self._show_setup(False)

    def clear(self):
        if not self._closed:
            self._invalidate()
            self._selected = ["", ""]
            for label in self.selections:
                label.configure(text="尚未选图")

    def _release(self):
        if self._closed:
            return
        self._clear_evidence()
        self._closed = True
        self._stopped.set()
        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except tk.TclError:
                pass
        if self._session is not None:
            self._session.close()
        self._session = self._result = self._report_view = self.summary = self._poll_id = None
        self._selected = []
        self._running = False
        self._photo_images.clear()
        self._queue = Queue()
        self.photo_labels.clear()
        self.selections.clear()
        self.outputs.clear()
        self.label_controls.clear()
        self.labels.clear()
        self.consents.clear()
        self.source = self.reduce_images = None
        self.views.clear()
        self.mirrors.clear()
        self.details = None
        self.observation_lists.clear()
        self.evidence_buttons.clear()
        self._evidence_frames.clear()
        self._observation_bindings.clear()
        self.evidence_captions.clear()


def main(*, oral=False, jawline=False, midface=False, upper_lid=False, brow=False, forehead=False, glabella=False,
         lateral_canthus=False, under_eye=False, brow_tail=False, eye_shape=False, tear_trough=False,
         mentolabial=False, mouth_corner=False, perioral_lines=False, marionette_lines=False, pericommissural_fullness=False, cheek_hollow=False, malar_crease=False, malar_profile=False, forehead_profile=False, brow_ridge=False, mandibular_angle=False, preauricular_transition=False, temple_contour=False, skin_texture=False, inner_c=False):
    root = app = None
    try:
        root = tk.Tk()
        app = PairedReportWindow(root, oral=oral, jawline=jawline, midface=midface,
                                 upper_lid=upper_lid, brow=brow, forehead=forehead, glabella=glabella,
                                 lateral_canthus=lateral_canthus, under_eye=under_eye, brow_tail=brow_tail,
                                 eye_shape=eye_shape, tear_trough=tear_trough, mentolabial=mentolabial,
                                 mouth_corner=mouth_corner, perioral_lines=perioral_lines, marionette_lines=marionette_lines, pericommissural_fullness=pericommissural_fullness, cheek_hollow=cheek_hollow, malar_crease=malar_crease, malar_profile=malar_profile, forehead_profile=forehead_profile, brow_ridge=brow_ridge, mandibular_angle=mandibular_angle, preauricular_transition=preauricular_transition, temple_contour=temple_contour, skin_texture=skin_texture, inner_c=inner_c)
        root.mainloop()
        return 0
    except Exception:
        print("PAIRED_REPORT_START_FAILED")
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
    parser = ArgumentParser(description="美见 V2 本地双图报告实验")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oral", action="store_true", help="选择含人中、唇红的六部位实验")
    mode.add_argument("--jawline", action="store_true", help="选择含下颌缘的七部位实验")
    mode.add_argument("--midface", action="store_true", help="选择含颊部、鼻唇沟的九部位实验")
    mode.add_argument("--upper-lid", action="store_true", help="选择含上睑折线的十部位实验")
    mode.add_argument("--brow", action="store_true", help="选择含眉缘的十一部位实验")
    mode.add_argument("--forehead", action="store_true", help="选择含额部横线的十二部位实验")
    mode.add_argument("--glabella", action="store_true", help="选择含眉间线条的十三部位实验")
    mode.add_argument("--lateral-canthus", action="store_true", help="选择含外眼角细线的十四部位实验")
    mode.add_argument("--under-eye", action="store_true", help="选择含眼下明暗的十五部位实验")
    mode.add_argument("--brow-tail", action="store_true", help="选择含眉尾外缘的十六部位实验")
    mode.add_argument("--eye-shape", action="store_true", help="选择含眼裂上缘和下睑邻缘的十八部位实验")
    mode.add_argument("--tear-trough", action="store_true", help="选择含眼下内侧折线的十九部位实验")
    mode.add_argument("--mentolabial", action="store_true", help="选择含下唇至颏部过渡的二十部位实验")
    mode.add_argument("--mouth-corner", action="store_true", help="选择含口角形态的二十一部位实验")
    mode.add_argument("--preauricular-transition", action="store_true", help="选择含耳前侧颊衔接的三十一部位实验")
    mode.add_argument("--temple-contour", action="store_true", help="选择含太阳穴轮廓的三十二部位实验")
    mode.add_argument("--skin-texture", action="store_true", help="选择含面颊粗略纹理的三十三部位实验")
    mode.add_argument("--inner-c", action="store_true", help="选择含内 C 单段的三十四部位实验")
    mode.add_argument("--mandibular-angle", action="store_true", help="选择含下颌后部局部转折的三十部位实验")
    mode.add_argument("--brow-ridge", action="store_true", help="选择含眉上局部轮廓的二十九部位实验")
    mode.add_argument("--forehead-profile", action="store_true", help="选择含额部侧面轮廓的二十八部位实验")
    mode.add_argument("--malar-profile", action="store_true", help="选择含颧颊侧面轮廓的二十七部位实验")
    mode.add_argument("--malar-crease", action="store_true", help="选择含颧颊斜向折线的二十六部位实验")
    mode.add_argument("--cheek-hollow", action="store_true", help="选择含颊凹的二十五部位实验")
    mode.add_argument("--pericommissural-fullness", action="store_true", help="选择含口角囊袋的二十四部位实验")
    mode.add_argument("--marionette-lines", action="store_true", help="选择含木偶纹的二十三部位实验")
    mode.add_argument("--perioral-lines", action="store_true", help="选择含口周纹的二十二部位实验")
    args = parser.parse_args()
    raise SystemExit(main(oral=args.oral, jawline=args.jawline, midface=args.midface,
                          upper_lid=args.upper_lid, brow=args.brow, forehead=args.forehead, glabella=args.glabella,
                          lateral_canthus=args.lateral_canthus, under_eye=args.under_eye, brow_tail=args.brow_tail,
                          eye_shape=args.eye_shape, tear_trough=args.tear_trough, mentolabial=args.mentolabial,
                          mouth_corner=args.mouth_corner, perioral_lines=args.perioral_lines, marionette_lines=args.marionette_lines,
                          pericommissural_fullness=args.pericommissural_fullness, cheek_hollow=args.cheek_hollow, malar_crease=args.malar_crease, malar_profile=args.malar_profile, forehead_profile=args.forehead_profile, brow_ridge=args.brow_ridge, mandibular_angle=args.mandibular_angle, preauricular_transition=args.preauricular_transition, temple_contour=args.temple_contour, skin_texture=args.skin_texture, inner_c=args.inner_c))
