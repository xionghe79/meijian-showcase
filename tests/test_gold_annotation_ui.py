"""Real Tk windows using only the J1 program-generated synthetic session."""

from importlib import import_module
from concurrent.futures import ThreadPoolExecutor
import gc
from threading import get_ident
import tkinter as tk
from tkinter import messagebox
import weakref

import pytest

from test_gold_annotation_session import api as session_api, rows, seal
from meijian_v2.annotation_contract import REGIONS


def api():
    try:
        return import_module("meijian_v2.gold_annotation_ui")
    except ModuleNotFoundError:
        pytest.fail("J1 Gold Tk window is not implemented")


@pytest.fixture(scope="module")
def tk_runtime():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def window(tk_runtime):
    s = session_api().GoldAnnotationSession.synthetic()
    app = api().GoldWindow(tk.Toplevel(tk_runtime), session=s)
    app.root.update()
    yield app
    app.close()


def fill(app, values=None):
    for r, value in (rows() if values is None else values).items():
        app.forms[r].set_values(value)


def test_actual_window_shows_evidence_empty_five_field_forms_and_limits(window):
    assert window.root.winfo_ismapped() and window.image_label.winfo_ismapped()
    assert window.photo.width() == window.photo.height() == 420
    assert tuple(window.forms) == REGIONS
    assert len(window.notebook.tabs()) == 4
    assert all(form.values()["visibility"] == "" for form in window.forms.values())
    assert "synthetic" in window.status.get() and "单人模拟" in window.status.get()
    assert "仅内存" in window.notice.get() and "真实独立" in window.notice.get()


def test_role_switch_destroys_private_widgets_feedback_and_outputs(window):
    old = window.forms["B04"].frame
    fill(window)
    window.feedback.set("private feedback")
    window.output.insert("1.0", "private comparison")
    window.role.set("B")
    window.switch_role()
    assert not old.winfo_exists()
    assert not window.feedback.get() and not window.output.get("1.0", "end").strip()
    assert all(form.values()["visibility"] == "" for form in window.forms.values())


def test_actual_widgets_seal_adjudicate_freeze_and_revise(window):
    for role in "AB":
        window.role.set(role)
        window.switch_role()
        fill(window)
        window.submit()
        assert window.session.view().sealed
    window.role.set("C")
    window.switch_role()
    window.compare()
    assert "agreement" in window.output.get("1.0", "end")
    window.adjudicate()
    window.freeze()
    assert "未决区域：0" in window.output.get("1.0", "end")
    assert "质量通过" not in window.output.get("1.0", "end")
    window.revise()
    assert "非首次" in window.status.get() and "已暴露" in window.status.get()
    assert window.forms == {} and not window.output.get("1.0", "end").strip()


def test_c_cannot_compare_before_seals_and_invalid_form_is_sanitized(window):
    window.forms["C08"].visibility.set("PRIVATE")
    window.submit()
    assert not window.session.view().sealed and "PRIVATE" not in window.feedback.get()
    window.role.set("C")
    window.switch_role()
    window.compare()
    assert window.forms == {} and not window.output.get("1.0", "end").strip()
    assert window.feedback.get()


@pytest.mark.parametrize("mode", ["A", "B", "custom", "disputed"])
def test_c_difference_choice_and_reason_through_widgets(window, mode):
    seal(window.session, b=rows("partial"))
    window.role.set("C")
    window.switch_role()
    window.compare()
    for r in REGIONS:
        window.resolutions[r].set(mode)
        window.reasons[r].set("insufficient_evidence" if mode == "disputed" else "visibility_difference")
        if mode == "custom":
            window.forms[r].set_values(rows()[r])
    window.adjudicate()
    window.freeze()
    assert f"未决区域：{4 if mode == 'disputed' else 0}" in window.output.get("1.0", "end")


@pytest.mark.parametrize("action", ["close", "revoke", "cancel", "exception"])
def test_all_termination_paths_release_tk_and_media(window, action):
    s = window.session
    prepared = s.view().photo
    photo_name = str(window.photo)
    if action == "exception":
        window.root.report_callback_exception(RuntimeError, RuntimeError("PRIVATE"), None)
    else:
        getattr(s, action)()
    assert s._photos is s._state is None
    assert window.photo is window.session is None and window.forms == {}
    assert photo_name not in window.root.tk.call("image", "names")
    assert not window.root.winfo_exists()
    with pytest.raises(ValueError):
        prepared.read_bytes()


def test_exception_callback_does_not_retain_closed_window(tk_runtime):
    app = api().GoldWindow(tk.Toplevel(tk_runtime))
    callback = app.root.report_callback_exception
    owner = weakref.ref(app)
    app.close()
    del app
    # No explicit GC: the callback must not keep its former owner alive.
    assert owner() is None
    callback(RuntimeError, RuntimeError("PRIVATE"), None)


def test_initialization_failure_releases_variables_and_destroys_window(tk_runtime, monkeypatch):
    root = tk.Toplevel(tk_runtime)
    created = []
    constructor = tk.StringVar

    def fail_after_first_variable(*args, **kwargs):
        if created:
            raise RuntimeError("synthetic initialization failure")
        variable = constructor(*args, **kwargs)
        created.append(weakref.ref(variable))
        return variable

    monkeypatch.setattr(tk, "StringVar", fail_after_first_variable)
    try:
        with pytest.raises(RuntimeError, match="synthetic initialization failure"):
            api().GoldWindow(root)
        assert all(reference() is None for reference in created)
        assert not root.winfo_exists()
    finally:
        if root.winfo_exists():
            root.destroy()


@pytest.mark.parametrize("page", ["admission", "annotation", "comparison"])
@pytest.mark.parametrize("action", ["close", "revoke", "cancel", "exception"])
def test_close_releases_variables_before_destroy_on_tk_thread(tk_runtime, monkeypatch, page, action):
    session = None if page == "admission" else session_api().GoldAnnotationSession.synthetic()
    app = api().GoldWindow(tk.Toplevel(tk_runtime), session=session)
    if page == "comparison":
        seal(session, b=rows("partial"))
        app.role.set("C")
        app.switch_role()
        app.compare()

    def variable_refs(value):
        if isinstance(value, tk.Variable):
            return [(weakref.ref(value), str(value))]
        if isinstance(value, dict):
            return [item for child in value.values() for item in variable_refs(child)]
        if isinstance(value, api().GoldForm):
            return variable_refs(vars(value))
        return []

    references = variable_refs(vars(app))
    names = {name for _, name in references}
    assert len(names) >= 4
    creator = get_ident()
    disposed = []
    destructor = tk.Variable.__del__

    def track_disposal(variable):
        if str(variable) in names:
            disposed.append((str(variable), get_ident(), bool(app.root.winfo_exists())))
        destructor(variable)

    monkeypatch.setattr(tk.Variable, "__del__", track_disposal)
    try:
        if action == "exception":
            app.root.report_callback_exception(RuntimeError, RuntimeError("PRIVATE"), None)
        elif session is not None and action == "cancel":
            session.cancel()
        else:
            getattr(app, "close" if action == "cancel" else action)()
        app.close()
        app.close()
        assert all(reference() is None for reference, _ in references)
        assert {name for name, _, _ in disposed} == names
        assert all(thread == creator and alive for _, thread, alive in disposed)
        assert all(not app.root.tk.call("info", "exists", name) for name in names)
        assert not variable_refs(vars(app))
        assert app.session is app.photo is None and app.forms == app.resolutions == app.reasons == {}
        assert not app.root.winfo_exists()
        if session is not None:
            assert session._photos is session._state is None

        # Even if a caller retains the closed window in a synthetic cycle,
        # collecting it later on a worker must not dispose any Tk variables.
        closed_window = weakref.ref(app)
        app._test_cycle = app
        app = None
        count = len(disposed)
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker, _ = pool.submit(lambda: (get_ident(), gc.collect())).result(timeout=10)
        assert worker != creator and len(disposed) == count
        assert closed_window() is None
    finally:
        if app is not None:
            app.close()


def test_default_admission_has_no_photo_and_invalid_consent_never_opens_picker(tk_runtime, monkeypatch):
    mod = api()
    app = mod.GoldWindow(tk.Toplevel(tk_runtime))
    try:
        monkeypatch.setattr(mod.filedialog, "askopenfilename", lambda **kw: pytest.fail("admission first"))
        assert app.session is app.photo is None and app.forms == {}
        app.load_selected()
        assert app.session is None and app.feedback.get()
    finally:
        app.close()


def test_cancelled_picker_reads_nothing_and_exception_clears_partial_session(tk_runtime, monkeypatch):
    mod = api()
    app = mod.GoldWindow(tk.Toplevel(tk_runtime))
    try:
        for v in app.consent_flags.values():
            v.set(True)
        app.photo_source.set("authorized_subject")
        app.authorization_ref.set("4" * 32)
        for i, v in enumerate(app.person_refs.values(), 1):
            v.set(str(i) * 32)
        monkeypatch.setattr(mod.filedialog, "askopenfilename", lambda **kw: "")
        monkeypatch.setattr(mod, "GoldAnnotationSession", lambda *a, **kw: pytest.fail("cancelled must not read"))
        app.load_selected()
        assert app.session is app.photo is None
    finally:
        app.close()


@pytest.mark.parametrize("missing", ["never_compared", "role_switch", "forms", "resolutions", "reasons"])
def test_p101_incomplete_adjudication_keeps_sealed_session_and_can_recover(window, missing):
    s = window.session
    seal(s, b=rows("partial"))
    window.role.set("C")
    window.switch_role()
    old = s.snapshot()
    if missing != "never_compared":
        window.compare()
        for r in REGIONS:
            window.resolutions[r].set("custom")
            window.reasons[r].set("visibility_difference")
            window.forms[r].set_values(rows()[r])
        if missing == "role_switch":
            window.role.set("B")
            window.switch_role()
            window.role.set("C")
            window.switch_role()
        else:
            getattr(window, missing).pop("C08")
    window.adjudicate()
    assert window.session is s and window.root.winfo_exists()
    assert window.feedback.get().startswith("GOLD_SESSION_INVALID")
    assert s.snapshot() == old and s.view().photo.read_bytes()
    for role in "AB":
        s.switch_role(role)
        assert s.view().sealed
    s.switch_role("C")
    window.compare()
    for r in REGIONS:
        window.resolutions[r].set("A")
        window.reasons[r].set("visibility_difference")
    window.adjudicate()
    assert len(s.snapshot().adjudications) == 4


def test_p101_unknown_runtime_error_still_closes_and_releases(window, monkeypatch):
    s = window.session
    seal(s, b=rows("partial"))
    window.role.set("C")
    window.switch_role()
    window.compare()
    for r in REGIONS:
        window.resolutions[r].set("custom")
        window.reasons[r].set("visibility_difference")
    prepared = s.view().photo
    def broken():
        raise RuntimeError("PRIVATE-runtime-error")
    monkeypatch.setattr(window.forms["B04"], "values", broken)
    window.adjudicate()
    assert window.session is window.photo is None
    assert not window.root.winfo_exists()
    with pytest.raises(ValueError):
        prepared.read_bytes()


@pytest.fixture
def admission(tk_runtime):
    app = api().GoldWindow(tk.Toplevel(tk_runtime))
    for value in app.consent_flags.values():
        value.set(True)
    app.photo_source.set("authorized_subject")
    app.authorization_ref.set("4" * 32)
    for i, value in enumerate(app.person_refs.values(), 1):
        value.set(str(i) * 32)
    yield app
    app.close()


@pytest.mark.parametrize("decision", [False, None, True, "yes"])
def test_p201_selected_photo_requires_fresh_confirmation_before_read(admission, tmp_path, monkeypatch, decision, capsys, caplog):
    from PIL import Image
    path = tmp_path / "PRIVATE-SYNTHETIC.png"
    with Image.new("RGB", (320, 320), "orange") as image:
        image.save(path, format="PNG")
    mod = api()
    session_mod = session_api()
    loader = session_mod.load_selected_photo
    events = []
    def choose(**kwargs):
        events.append("selected")
        return str(path)
    def confirm(**kwargs):
        assert admission.session is admission.photo is None
        assert events == ["selected"]
        assert str(path) not in str(kwargs)
        assert "授权" in kwargs["message"] and "Gold" in kwargs["message"]
        events.append("confirmed")
        return decision
    def read(selected):
        events.append("read")
        return loader(selected)
    monkeypatch.setattr(mod.filedialog, "askopenfilename", choose)
    monkeypatch.setattr(messagebox, "askyesnocancel", confirm)
    monkeypatch.setattr(session_mod, "load_selected_photo", read)
    admission.load_selected()
    assert events == ["selected", "confirmed"] + (["read"] if decision is True else [])
    assert admission.root.winfo_exists()
    if decision is True:
        assert admission.session.view().data_kind == "real_authorized"
    else:
        assert admission.session is admission.photo is None
        assert "未读取" in admission.feedback.get()
    output = capsys.readouterr()
    assert not output.out and not output.err and not caplog.text
    assert "PRIVATE" not in admission.feedback.get()


def test_p201_picker_cancel_does_not_confirm_or_read(admission, monkeypatch):
    monkeypatch.setattr(api().filedialog, "askopenfilename", lambda **kw: "")
    def forbidden(*a, **kw):
        pytest.fail("cancelled selection must not confirm or read")
    monkeypatch.setattr(messagebox, "askyesnocancel", forbidden)
    monkeypatch.setattr(session_api(), "load_selected_photo", forbidden)
    admission.load_selected()
    assert admission.session is admission.photo is None
    assert admission.root.winfo_exists() and "未读取" in admission.feedback.get()
