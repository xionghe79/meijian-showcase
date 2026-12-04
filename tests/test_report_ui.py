"""Actual Tk widgets; generated samples and strict synthetic reports only."""

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import gc
from importlib import import_module
from threading import get_ident
from types import SimpleNamespace
import tkinter as tk
import weakref

import pytest

from meijian_v2.face_pilot import _report, format_summary
from meijian_v2.face_observation_pilot import ObservationDraft
from meijian_v2.media import MediaError
from meijian_v2.vision_validation import validate_candidate
from test_vision_validation import all_regions_case


def api():
    return import_module("meijian_v2.report_ui")


@pytest.fixture(scope="module")
def tk_runtime():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def window(tk_runtime, monkeypatch):
    module = api()
    def forbidden(*args, **kwargs):
        pytest.fail("report window must not read files/config or connect")
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.getaddrinfo", forbidden)
    monkeypatch.setattr("meijian_v2.vision_provider.load_local_config", forbidden)
    monkeypatch.setattr("meijian_v2.face_pilot.load_selected_photo", forbidden)
    app = module.ReportWindow(tk.Toplevel(tk_runtime))
    app.root.update()
    yield app
    app.close()


def select(app, sample="partial"):
    app.sample.set(api().SAMPLES[sample])
    app.select_button.invoke()
    app.root.update()


def confirm(monkeypatch, value=True):
    monkeypatch.setattr(api().messagebox, "askokcancel", lambda *a, **k: value)


def output(app):
    return app.output.get("1.0", "end-1c")


def next_steps(app):
    assert hasattr(app, "next_steps"), "missing independent next-steps summary"
    return app.next_steps.get("1.0", "end-1c")


def tagged_lines(app, tag):
    ranges = app.output.tag_ranges(tag)
    return [app.output.get(start, end) for start, end in zip(ranges[::2], ranges[1::2])]


def assert_navigation_cleared(app):
    assert not next_steps(app)
    assert app.region_targets == {}
    assert all(button.instate(["disabled"]) for button in app.region_buttons.values())
    assert all(not app.output.tag_ranges(tag) for tag in
        ("status", "disclaimer", "region", "candidate", "evidence", "limitation", "retake", "provenance", "error"))


def assert_inside_window(app, widget):
    assert widget.winfo_ismapped(), str(widget)
    x = widget.winfo_rootx() - app.root.winfo_rootx()
    y = widget.winfo_rooty() - app.root.winfo_rooty()
    width, height = widget.winfo_width(), widget.winfo_height()
    assert width > 1 and height > 1
    assert 0 <= x and x + width <= app.root.winfo_width()
    assert 0 <= y and y + height <= app.root.winfo_height()


def assert_footer_visible(app):
    app.root.update()
    footer, = [widget for widget in app.root.winfo_children()
        if isinstance(widget, api().ttk.Label)
        and widget.cget("text") == "仅本地实验；关闭即释放当前图片、会话和报告。"]
    assert_inside_window(app, footer)
    assert footer.winfo_width() >= footer.winfo_reqwidth()
    assert footer.winfo_height() >= footer.winfo_reqheight()
    return footer


def assert_scrollable(app, widget):
    assert_inside_window(app, widget)
    assert_inside_window(app, widget.vbar)
    widget.yview_moveto(0)
    app.root.update()
    start = widget.yview()
    # Exercise the actual scrollbar command wired by ScrolledText.
    widget.vbar.tk.call(widget.vbar.cget("command"), "moveto", 1)
    app.root.update()
    end = widget.yview()
    assert start[0] == 0 and start[1] < 1
    assert end[0] > 0 and end[1] == 1
    widget.yview_moveto(0)


@pytest.mark.parametrize("size", ["1180x820", "1000x680", "zoomed"])
def test_footer_layout_survives_mock_scenes_and_cleanup(window, monkeypatch, size):
    if size == "zoomed":
        try:
            window.root.state("zoomed")
        except tk.TclError:
            pytest.skip("window manager does not support maximization")
    elif size == "1000x680":
        assert window.root.minsize() == (1000, 680)
        window.root.geometry(size)
    window.root.update()
    if size == "zoomed":
        assert window.root.state() == "zoomed"
    else:
        assert (window.root.winfo_width(), window.root.winfo_height()) == tuple(map(int, size.split("x")))
    assert_footer_visible(window)
    confirm(monkeypatch)
    for sample in ("partial", "needs_input", "invalid", "failed"):
        window.sample.set(api().SAMPLES[sample])
        window.samples.event_generate("<<ComboboxSelected>>")
        window.root.update()
        assert_navigation_cleared(window)
        assert_footer_visible(window)
        window.select_button.invoke()
        window.root.update()
        assert_inside_window(window, window.image_label)
        assert window.image_label.winfo_width() >= window.photo.width()
        assert window.image_label.winfo_height() >= window.photo.height()
        assert_footer_visible(window)
        window.analyze_button.invoke()
        window.root.update()
        assert output(window) == format_summary(window.report)
        assert next_steps(window) and "仅内置合成测试图片与本地 Mock" in window.notice.get()
        assert_inside_window(window, window.next_steps)
        if sample in {"partial", "needs_input"}:
            assert_scrollable(window, window.next_steps)
        assert_scrollable(window, window.output)
        for code, button in window.region_buttons.items():
            assert_inside_window(window, button)
            button.invoke()
            window.root.update()
            assert window.output.dlineinfo(window.region_targets[code]) is not None
        footer = assert_footer_visible(window)
        print(f"{size} {sample}: client={window.root.winfo_width()}x{window.root.winfo_height()} "
            f"footer=({footer.winfo_x()},{footer.winfo_y()},"
            f"{footer.winfo_width()},{footer.winfo_height()}) mapped={footer.winfo_ismapped()}")
    window.cancel()
    assert_navigation_cleared(window)
    assert window.photo is window.report is window.session is None
    assert_footer_visible(window)
    select(window)
    confirm(monkeypatch, False)
    window.analyze_button.invoke()
    assert window.photo is window.report is window.session is None
    assert_footer_visible(window)
    window.root.tk.call(window.root.protocol("WM_DELETE_WINDOW"))
    assert not window.root.winfo_exists()


def test_window_starts_empty_and_requires_selection(window, monkeypatch):
    confirm(monkeypatch)
    assert window.session is None and window.report is None and window.photo is None
    assert not output(window) and str(window.output.cget("state")) == "disabled"
    assert not next_steps(window) and str(window.next_steps.cget("state")) == "disabled"
    assert window.next_steps is not window.output and window.next_steps.winfo_ismapped()
    assert "未经真人准确性验证" in window.notice.get()
    window.analyze()
    assert window.session is None and not output(window)
    assert_navigation_cleared(window)


def test_exception_callback_does_not_retain_closed_window(tk_runtime):
    app = api().ReportWindow(tk.Toplevel(tk_runtime))
    callback = app.root.report_callback_exception
    owner = weakref.ref(app)
    app.close()
    callback(RuntimeError, RuntimeError("PRIVATE"), None)
    del app
    # Retaining the callback must not require GC to release its former owner.
    assert owner() is None
    callback(RuntimeError, RuntimeError("PRIVATE"), None)


@pytest.mark.parametrize("created_count", [0, 1, 2, 3])
def test_initialization_failure_releases_tk_variables(tk_runtime, monkeypatch, created_count):
    module = api()
    root = tk.Toplevel(tk_runtime)
    created = []
    constructor = tk.StringVar
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic initialization failure")
    def create(*args, **kwargs):
        if len(created) == created_count:
            fail()
        variable = constructor(*args, **kwargs)
        created.append(weakref.ref(variable))
        return variable
    monkeypatch.setattr(tk, "StringVar", create)
    if created_count == 3:
        monkeypatch.setattr(module, "ScrolledText", fail)
    try:
        with pytest.raises(RuntimeError, match="^synthetic initialization failure$"):
            module.ReportWindow(root)
        assert len(created) == created_count
        assert all(reference() is None for reference in created)
        assert not root.winfo_exists()
    finally:
        if root.winfo_exists():
            root.destroy()


@pytest.mark.parametrize("phase", ["empty", "loaded", "reported", "cancelled", "exception"])
def test_close_releases_tk_variables_before_destroy_and_later_worker_gc(tk_runtime, monkeypatch, phase):
    app = api().ReportWindow(tk.Toplevel(tk_runtime))
    if phase != "empty":
        select(app)
        confirm(monkeypatch)
        if phase == "reported":
            app.analyze()
        elif phase == "cancelled":
            app.cancel()
        elif phase == "exception":
            app.root.report_callback_exception(RuntimeError, RuntimeError("PRIVATE"), None)
    references = [(weakref.ref(value), str(value)) for value in vars(app).values()
        if isinstance(value, tk.Variable)]
    names = {name for _, name in references}
    assert len(names) == 3
    creator, disposed = get_ident(), []
    destructor = tk.Variable.__del__
    def track_disposal(variable):
        if str(variable) in names:
            disposed.append((str(variable), get_ident(), bool(app.root.winfo_exists())))
        destructor(variable)
    monkeypatch.setattr(tk.Variable, "__del__", track_disposal)
    app.close()
    app.close()
    assert all(reference() is None for reference, _ in references)
    assert {name for name, _, _ in disposed} == names
    assert len(disposed) == 3 and all(thread == creator and alive for _, thread, alive in disposed)
    assert all(not app.root.tk.call("info", "exists", name) for name in names)
    assert not any(isinstance(value, tk.Variable) for value in vars(app).values())
    assert not app.root.winfo_exists()

    # Only the test collects on a worker; production teardown must finish first.
    owner = weakref.ref(app)
    app._test_cycle = app
    app = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker, _ = pool.submit(lambda: (get_ident(), gc.collect())).result(timeout=10)
    assert worker != creator and len(disposed) == 3
    assert owner() is None


@pytest.mark.parametrize("sample,status", [("partial", "partial"), ("needs_input", "needs_input"),
    ("invalid", "failed"), ("failed", "failed")])
def test_real_controls_show_exact_strict_chinese_report(window, monkeypatch, sample, status):
    select(window, sample)
    assert window.photo.width() > 0 and window.image_label.winfo_ismapped()
    media = window.session.photo
    confirm(monkeypatch)
    window.analyze_button.invoke()
    assert window.report.status == status
    assert output(window) == format_summary(window.report)
    assert status in window.status.get()
    assert all(code in output(window) for code in ("B04", "B07", "B08", "C08"))
    assert set(window.region_buttons) == {"B04", "B07", "B08", "C08"}
    headings = tagged_lines(window, "region")
    assert len(headings) == 4
    assert tagged_lines(window, "status")[0].startswith("状态：")
    assert any("无观察不等于正常" in line for line in tagged_lines(window, "disclaimer"))
    assert any(line.startswith("配置版本：") for line in tagged_lines(window, "provenance"))
    assert any(line.startswith("请求编号：") for line in tagged_lines(window, "provenance"))
    assert all(not window.output.tag_cget(tag, "elide") for tag in window.output.tag_names())
    for code, button in window.region_buttons.items():
        assert code in button.cget("text") and not button.instate(["disabled"])
        index = window.region_targets[code]
        assert window.output.get(index, f"{index} lineend") in headings
        assert window.output.get(index, f"{index} lineend").startswith(code + " ")
        window.output.yview_moveto(0)
        button.invoke()
        window.root.update()
        assert window.output.dlineinfo(index) is not None
    assert output(window) == format_summary(window.report)
    assert window.session is None and window.analyze_button.instate(["disabled"])
    with pytest.raises(MediaError):
        media.read_bytes()
    if status == "partial":
        assert "候选观察：" in output(window) and "证据：P01" in output(window) and "补拍：" in output(window)
        assert len(tagged_lines(window, "candidate")) == 4
        assert all(line.startswith("  候选观察：") and "证据：P01" in line
            and "不确定因素：" in line for line in tagged_lines(window, "candidate"))
        assert len(tagged_lines(window, "evidence")) == 4
    else:
        assert "候选观察：" not in output(window)
        assert not tagged_lines(window, "candidate")
    if status == "failed":
        assert not tagged_lines(window, "evidence") and not tagged_lines(window, "retake")
        assert any(window.report.error_code in line for line in tagged_lines(window, "error"))
    else:
        assert len(tagged_lines(window, "limitation")) >= 4
        assert len(tagged_lines(window, "retake")) == 4
        assert not tagged_lines(window, "error")


def test_completed_empty_candidate_keeps_existing_meaning(window):
    context, draft = all_regions_case.__wrapped__()
    response = validate_candidate(draft, context)
    report = _report(SimpleNamespace(response=response, error_code=None), context)
    window.show_report(report)
    assert "completed" in window.status.get()
    assert output(window) == format_summary(report)
    assert "本次未返回候选观察" in output(window)
    assert "不表示正常" in output(window) and "未见异常" not in output(window)
    assert not tagged_lines(window, "candidate")
    assert all("本次未返回候选观察" in line for line in tagged_lines(window, "region"))
    assert len(window.region_targets) == 4
    assert next_steps(window).count("本次未返回候选观察") == 4
    assert "不等于正常" in next_steps(window) and "未见异常" not in next_steps(window)
    assert next_steps(window).count("未提供补拍要求，不代表无需补拍") == 4


@pytest.mark.parametrize("action", ["change", "cancel", "reload", "invalid_report"])
def test_report_navigation_and_styles_reset_before_next_result(window, monkeypatch, action):
    select(window)
    confirm(monkeypatch)
    window.analyze_button.invoke()
    assert "左侧面" in next_steps(window)
    window.region_buttons["C08"].invoke()
    window.root.update()
    assert window.output.yview()[0] > 0
    if action == "change":
        window.samples.current(1)
        window.samples.event_generate("<<ComboboxSelected>>")
    elif action == "cancel":
        window.cancel()
    elif action == "reload":
        select(window)
    else:
        window.show_report(ObservationDraft("P01", ()))
    window.root.update()
    assert not output(window) and window.report is None
    assert_navigation_cleared(window)
    for button in window.region_buttons.values():
        button.invoke()
    select(window, "needs_input")
    window.analyze_button.invoke()
    window.root.update()
    assert output(window) == format_summary(window.report)
    assert window.output.yview()[0] == 0
    assert len(window.region_targets) == 4 and not tagged_lines(window, "candidate")
    assert "左侧面" not in next_steps(window) and "局部细节不足" in next_steps(window)


def test_cancel_confirmation_releases_without_execute(window, monkeypatch):
    select(window)
    owner, media = window.session, window.session.photo
    confirm(monkeypatch, False)
    monkeypatch.setattr(owner._adapter, "execute", lambda *a: pytest.fail("cancelled"))
    window.analyze_button.invoke()
    assert window.session is None and window.report is None and window.photo is None
    assert not output(window) and "取消" in window.status.get()
    with pytest.raises(MediaError):
        media.read_bytes()


def test_repeat_analysis_and_modal_reentry_cannot_execute_twice(window, monkeypatch):
    select(window)
    owner = window.session
    real_execute, calls = owner._adapter.execute, []
    def execute(*args):
        calls.append(True)
        return real_execute(*args)
    monkeypatch.setattr(owner._adapter, "execute", execute)
    def modal(*args, **kwargs):
        window.analyze()
        window.select_sample()
        return True
    monkeypatch.setattr(api().messagebox, "askokcancel", modal)
    window.analyze()
    text = output(window)
    summary = next_steps(window)
    window.analyze()
    assert calls == [True] and output(window) == text
    assert next_steps(window) == summary


def test_reselection_and_cancel_clear_old_report_and_images(window, monkeypatch):
    select(window)
    first, image_name = window.session.photo, str(window.photo)
    select(window, "needs_input")
    assert image_name not in window.root.tk.call("image", "names")
    with pytest.raises(MediaError):
        first.read_bytes()
    confirm(monkeypatch)
    window.analyze()
    assert output(window)
    window.cancel()
    assert window.report is None and window.photo is None and not output(window)


@pytest.mark.parametrize("analyzed", [False, True], ids=["loaded", "reported"])
def test_dropdown_change_requires_loading_new_scene(window, monkeypatch, analyzed):
    select(window)
    owner, media, image_name = window.session, window.session.photo, str(window.photo)
    confirm(monkeypatch)
    if analyzed:
        window.analyze_button.invoke()
        assert window.report.status == "partial" and output(window)

    window.samples.current(1)
    window.samples.event_generate("<<ComboboxSelected>>")
    window.root.update()

    assert window.session is None and window.report is None and window.photo is None
    assert not output(window) and not window.image_label.cget("image")
    assert image_name not in window.root.tk.call("image", "names")
    assert window.analyze_button.instate(["disabled"])
    assert window.status.get() == "新场景尚未加载，请点击选择合成测试图"
    with pytest.raises(MediaError):
        media.read_bytes()
    with pytest.raises(ValueError, match="^REPORT_DEMO_INVALID$"):
        owner.analyze(confirmed=True)
    with monkeypatch.context() as pending:
        pending.setattr(api().messagebox, "askokcancel", lambda *a, **k: pytest.fail("not loaded"))
        window.analyze_button.invoke()
        window.analyze()
    assert window.report is None and not output(window)

    window.select_button.invoke()
    assert window.session is not None and not window.analyze_button.instate(["disabled"])
    window.analyze_button.invoke()
    assert window.report.status == "needs_input"
    assert output(window) == format_summary(window.report)


def test_dropdown_same_scene_keeps_loaded_session(window):
    select(window)
    owner, image_name, status = window.session, str(window.photo), window.status.get()
    window.samples.event_generate("<<ComboboxSelected>>")
    window.root.update()
    assert window.session is owner and str(window.photo) == image_name
    assert owner.photo.read_bytes().startswith(b"\x89PNG")
    assert not window.analyze_button.instate(["disabled"]) and window.status.get() == status


@pytest.mark.parametrize("invalid", ["light", "evidence", "remote"])
def test_unreviewed_or_invalid_result_erases_previous_candidates(window, monkeypatch, invalid):
    select(window)
    confirm(monkeypatch)
    window.analyze()
    report = window.report
    assert "候选观察：" in output(window)
    if invalid == "light":
        report = ObservationDraft("P01", ())
    elif invalid == "remote":
        report = replace(report, data_kind="remote_face_pilot", remote_api_called=True)
    else:
        report._response.observations[0].evidence[0].photo_id = "PRIVATE"
    window.show_report(report)
    assert window.report is None and not output(window) and "failed" in window.status.get()
    assert not next_steps(window)
    assert "PRIVATE" not in window.status.get()


def test_close_during_modal_does_not_execute_or_publish(window, monkeypatch):
    select(window)
    owner, media = window.session, window.session.photo
    monkeypatch.setattr(owner._adapter, "execute", lambda *a: pytest.fail("window closed"))
    def modal(*args, **kwargs):
        window.close()
        return True
    monkeypatch.setattr(api().messagebox, "askokcancel", modal)
    window.analyze()
    assert window.session is None and window.report is None and window.photo is None
    with pytest.raises(MediaError):
        media.read_bytes()


def test_cancel_during_modal_remains_cancelled(window, monkeypatch):
    select(window)
    owner = window.session
    monkeypatch.setattr(owner._adapter, "execute", lambda *a: pytest.fail("cancelled"))
    def modal(*args, **kwargs):
        window.cancel()
        return True
    monkeypatch.setattr(api().messagebox, "askokcancel", modal)
    window.analyze()
    assert window.session is None and not output(window) and "已取消" in window.status.get()


def test_preview_failure_releases_loaded_session(window, monkeypatch):
    module = api()
    real_session, owners = module.SyntheticReportSession, []
    def create(sample):
        session = real_session(sample)
        owners.append((session, session.photo))
        return session
    def fail(*args, **kwargs):
        raise ValueError("PRIVATE")
    monkeypatch.setattr(module, "SyntheticReportSession", create)
    monkeypatch.setattr(module.ImageTk, "PhotoImage", fail)
    select(window)
    assert window.session is None and "failed" in window.status.get()
    assert "PRIVATE" not in window.status.get()
    assert owners[0][0]._photos is None
    with pytest.raises(MediaError):
        owners[0][1].read_bytes()


def test_window_close_protocol_and_callback_failure_release(window):
    select(window)
    media, image_name = window.session.photo, str(window.photo)
    window.root.report_callback_exception(RuntimeError, RuntimeError("PRIVATE"), None)
    assert window.report is None and not output(window) and "PRIVATE" not in window.status.get()
    assert image_name not in window.root.tk.call("image", "names")
    with pytest.raises(MediaError):
        media.read_bytes()
    protocol = window.root.protocol("WM_DELETE_WINDOW")
    window.root.tk.call(protocol)
    assert not window.root.winfo_exists()


def test_bad_selection_clears_previous_resources(window):
    select(window)
    media = window.session.photo
    window.sample.set("PRIVATE.png")
    window.select_sample()
    assert window.session is None and window.photo is None and not output(window)
    assert "PRIVATE" not in window.status.get()
    with pytest.raises(MediaError):
        media.read_bytes()


@pytest.mark.parametrize("sample", ["partial", "needs_input", "invalid", "failed"])
def test_next_steps_uses_validated_fields_for_each_scene(window, monkeypatch, sample):
    select(window, sample)
    confirm(monkeypatch)
    window.analyze_button.invoke()
    text = next_steps(window)
    assert output(window) == format_summary(window.report)
    assert str(window.next_steps.cget("state")) == "disabled"
    if sample in {"invalid", "failed"}:
        expected = ("结果未通过格式或证据校验，不能作为有效分析结果。" if sample == "invalid"
            else "模型服务或处理过程失败，当前没有有效分析结果。")
        assert expected in text and window.report.error_code in text
        assert "不自动重试" in text and "另行确认" in text
        assert all(word not in text for word in ("补拍", "补充拍摄", "清晰", "左侧面", "B04", "B07", "B08", "C08"))
        return
    headings = [text.index(label) for label in
        ("B04 鼻基底", "B07 鼻根/鼻梁/鼻背", "B08 鼻头鼻翼（含鼻小柱）", "C08 下巴/颏部")]
    assert headings == sorted(headings)
    assert "不代表新增照片缺陷" in text and "不作逐条对应" in text
    if sample == "partial":
        assert text.count("缺少所需视角") == 4
        assert text.count("补充拍摄") == 4 and text.count("所需视角：左侧面") == 4
        assert all(word not in text for word in ("鼻翼根部", "鼻尖", "鼻与上唇连接处", "90", "45"))
    else:
        assert text.count("局部细节不足") == 4
        assert text.count("重新拍摄时尽量保持画面清晰、拍摄设备稳定，并让目标部位保留足够细节。") == 4
        assert text.count("所需视角尚未确定，需进一步确认") == 4
        assert all(word not in text for word in ("左侧面", "右侧面", "正面", "检测出模糊", "设备问题"))


@pytest.mark.parametrize("view", [None, "unknown"])
def test_next_steps_never_infers_add_view_from_declared_front(window, view):
    session = api().SyntheticReportSession("partial")
    report = session.analyze(confirmed=True)
    for region in report._response.regions.values():
        region.retake_requirements[0].required_view = view
    # The legacy projection is mutable and is not the validated source.
    report.regions["B04"]["limitations"] = ["PRIVATE"]
    report.regions["B04"]["retake_requirements"][0]["required_view"] = "right_profile"
    window.show_report(report)
    text = next_steps(window)
    assert text.count("补充拍摄") == 4
    assert text.count("所需视角尚未确定，需进一步确认") == 4
    assert all(word not in text for word in ("正面", "左侧面", "右侧面", "PRIVATE"))
    assert output(window) == format_summary(report)


@pytest.mark.parametrize("action,expected", [("even_lighting", "使用均匀光线"),
    ("remove_occlusion", "移除遮挡"), ("confirm_orientation", "确认拍摄方向及是否镜像"),
    ("single_person", "拍摄时仅一人入镜")])
def test_next_steps_keeps_other_actions_separate_from_limitations(window, action, expected):
    session = api().SyntheticReportSession("needs_input")
    report = session.analyze(confirmed=True)
    for region in report._response.regions.values():
        region.retake_requirements[0].action_code = action
    window.show_report(report)
    text = next_steps(window)
    assert text.count(expected) == 4 and text.count("局部细节不足") == 4
    assert "不作逐条对应" in text and "因为" not in text
    assert "重新拍摄时尽量保持画面清晰" not in text
    assert "局部受到遮挡" not in text and "存在多个人脸" not in text
    assert output(window) == format_summary(report)


def test_next_steps_other_failure_is_generic_even_with_retake_metadata(window):
    session = api().SyntheticReportSession("partial")
    report = session.analyze(confirmed=True)
    response = report._response
    response.status, response.observations = "failed", []
    from meijian_v2.vision_contract import ResponseError, RetakeRequirement
    response.error = ResponseError(code="PROVIDER_TIMEOUT", retryable=True)
    for region in response.regions.values():
        region.assessment, region.conclusion = "unassessable", "undetermined"
        region.observation_ids, region.evidence_photo_ids = [], []
        region.limitations, region.retake_requirements = ["provider_failure"], []
    response.photos[0].retake_requirements = [RetakeRequirement(region_code="B04",
        subregion=None, required_view="left_profile", action_code="add_view")]
    report = replace(report, status="failed", error_code="PROVIDER_TIMEOUT")
    window.show_report(report)
    text = next_steps(window)
    assert "执行失败，当前没有有效分析结果。" in text and "PROVIDER_TIMEOUT" in text
    assert all(word not in text for word in ("超时", "补拍", "补充拍摄", "左侧面"))
    assert "不自动重试" in text and output(window) == format_summary(report)


def test_next_steps_and_full_report_are_cleared_before_close(window, monkeypatch):
    select(window)
    confirm(monkeypatch)
    window.analyze()
    assert next_steps(window) and output(window)
    real_destroy, cleared = window.root.destroy, []
    def destroy():
        cleared.append((next_steps(window), output(window), window.report, window.session, window.photo))
        real_destroy()
    monkeypatch.setattr(window.root, "destroy", destroy)
    window.close()
    assert cleared == [("", "", None, None, None)]
