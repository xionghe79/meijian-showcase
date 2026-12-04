"""Actual Tk widgets on synthetic data; never a mocked window."""

import importlib
from concurrent.futures import ThreadPoolExecutor
import gc
from threading import get_ident
import tkinter as tk
import weakref

import pytest

from test_review_session import REGIONS, scores, seal


def api():
    try:
        return importlib.import_module("meijian_v2.review_ui")
    except ModuleNotFoundError:
        pytest.fail("J0 Tkinter exercise window is not implemented")


@pytest.fixture(scope="module")
def tk_runtime():
    # Keep one interpreter; each test still gets its own real, visible window.
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.fail(f"Actual Tk display/runtime unavailable: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def window(tk_runtime):
    mod = api()
    root = tk.Toplevel(tk_runtime)
    app = mod.ReviewWindow(root)
    root.update()
    yield app
    if app.session is not None:
        app.close()


def fill(app, rows=None):
    rows = scores() if rows is None else rows
    for region, values in rows.items():
        app.forms[region].set_values(values)


def test_actual_window_displays_image_four_region_forms_and_summary(window):
    app = window
    assert app.root.winfo_ismapped() and app.image_label.winfo_ismapped()
    assert app.photo.width() == app.photo.height() == 420
    assert tuple(app.forms) == REGIONS
    assert len(app.notebook.tabs()) == 4
    summary = app.summary.get("1.0", "end")
    assert all(r in summary for r in REGIONS)
    assert "clear" in summary and "轮廓" in summary and "Gold" not in summary
    assert all(value.get() == "" for form in app.forms.values() for value in form.variables.values())


def test_role_switch_destroys_previous_form_feedback_and_comparison(window):
    app = window
    old = app.forms["B04"]
    fill(app)
    app.feedback.set("A private feedback")
    app.output.insert("1.0", "A private comparison")
    app.role.set("B")
    app.switch_role()
    app.root.update()
    assert not old.frame.winfo_exists()
    assert app.feedback.get() == "" and app.output.get("1.0", "end").strip() == ""
    assert app.session.view().role == "B"
    assert all(value.get() == "" for form in app.forms.values() for value in form.variables.values())


def test_c_gate_has_no_comparison_forms_before_both_seals(window):
    app = window
    fill(app)
    app.submit()
    app.role.set("C")
    app.switch_role()
    app.compare()
    assert app.forms == {} and app.output.get("1.0", "end").strip() == ""
    assert "双封存" in app.feedback.get()


def test_real_widget_submission_agreement_freeze_and_revision(window):
    app = window
    for role in ("A", "B"):
        app.role.set(role)
        app.switch_role()
        fill(app)
        app.submit()
        assert app.session.view().sealed
    app.role.set("C")
    app.switch_role()
    app.compare()
    assert "B04" in app.output.get("1.0", "end")
    app.adjudicate()
    app.freeze()
    assert "ready" in app.output.get("1.0", "end")
    app.revise()
    assert app.output.get("1.0", "end").strip() == "" and app.forms == {}
    app.role.set("A")
    app.switch_role()
    assert not app.session.view().sealed
    assert all(v.get() == "" for form in app.forms.values() for v in form.variables.values())


def test_hidden_widgets_cannot_supply_counts_and_failure_has_no_forms(window):
    app = window
    old_session = app.session
    app.scenario.set("hidden")
    app.new_session()
    assert old_session._state is None
    assert "B04" not in app.forms and set(app.forms) == set(REGIONS) - {"B04"}
    fill(app, {r: v for r, v in scores().items() if r != "B04"})
    app.submit()
    assert app.session.view().sealed
    app.scenario.set("failed")
    app.new_session()
    assert app.forms == {}
    app.role.set("C")
    app.switch_role()
    app.freeze()
    assert "ready" in app.output.get("1.0", "end") and "failed=1" in app.output.get("1.0", "end")


def test_invalid_form_has_fixed_feedback_and_does_not_seal(window):
    fill(window)
    window.forms["C08"].variables["facts.supported"].set("PRIVATE_INPUT")
    window.submit()
    assert "PRIVATE_INPUT" not in window.feedback.get()
    assert not window.session.view().sealed


def test_c_resolves_difference_with_explicit_choices(window):
    app = window
    b = scores(correct_observation=False, decision="needs_review")
    seal(app.session, b=b)
    app.role.set("C")
    app.switch_role()
    app.compare()
    app.adjudicate()
    assert app.session.scoring_snapshot().adjudications == ()
    for value in app.resolutions.values():
        value.set("B")
    app.adjudicate()
    app.freeze()
    assert app.session.result().status == "ready"
    assert all(row.final_scores.decision == "needs_review" for row in app.session.scoring_snapshot().adjudications)


def test_closing_window_releases_tk_photo_forms_and_session(window):
    app = window
    session = app.session
    app.close()
    assert session._image_png is session._gold is session._state is None
    assert app.photo is app.session is None
    assert app.forms == {} and app.resolutions == {}


def test_exception_callback_does_not_retain_closed_window(tk_runtime):
    app = api().ReviewWindow(tk.Toplevel(tk_runtime))
    callback = app.root.report_callback_exception
    owner = weakref.ref(app)
    callback(RuntimeError, RuntimeError("PRIVATE"), None)
    assert app.feedback.get() == "REVIEW_UI_ACTION_FAILED"
    app.close()
    callback(RuntimeError, RuntimeError("PRIVATE"), None)
    del app
    # Keeping the callback must not keep the window alive until cyclic GC.
    assert owner() is None
    callback(RuntimeError, RuntimeError("PRIVATE"), None)


@pytest.mark.parametrize("phase", ["standard", "hidden", "failed", "cancelled", "comparison"])
def test_close_releases_tk_variables_before_destroy_and_later_worker_gc(tk_runtime, monkeypatch, phase):
    app = api().ReviewWindow(tk.Toplevel(tk_runtime), "standard" if phase == "comparison" else phase)
    if phase == "comparison":
        seal(app.session, b=scores(correct_observation=False, decision="needs_review"))
        app.role.set("C")
        app.switch_role()
        app.compare()
        assert set(app.resolutions) == set(REGIONS)

    def variable_refs(value):
        if isinstance(value, tk.Variable):
            return [(weakref.ref(value), str(value))]
        if isinstance(value, dict):
            return [item for child in value.values() for item in variable_refs(child)]
        if isinstance(value, api().ScoreForm):
            return variable_refs(vars(value))
        return []

    references = variable_refs(vars(app))
    names = {name for _, name in references}
    assert len(names) >= 4
    creator, disposed = get_ident(), []
    destructor = tk.Variable.__del__
    def track_disposal(variable):
        if str(variable) in names:
            disposed.append((str(variable), get_ident(), bool(app.root.winfo_exists())))
        destructor(variable)
    monkeypatch.setattr(tk.Variable, "__del__", track_disposal)
    session, photo_name = app.session, str(app.photo)
    try:
        app.close()
        assert all(reference() is None for reference, _ in references)
        assert {name for name, _, _ in disposed} == names
        assert len(disposed) == len(names)
        assert all(thread == creator and alive for _, thread, alive in disposed)
        assert all(not app.root.tk.call("info", "exists", name) for name in names)
        assert not variable_refs(vars(app))
        assert app.session is app.photo is None and app.forms == app.resolutions == {}
        assert session._image_png is session._gold is session._state is None
        assert photo_name not in app.root.tk.call("image", "names")
        assert not app.root.winfo_exists()
        app.close()
        app.close()

        # Teardown must be finished even if a caller later collects a cycle on a worker.
        owner = weakref.ref(app)
        app._test_cycle = app
        app = None
        count = len(disposed)
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker, _ = pool.submit(lambda: (get_ident(), gc.collect())).result(timeout=10)
        assert worker != creator and len(disposed) == count
        assert owner() is None
    finally:
        if app is not None and app.session is not None:
            app.close()


def test_form_bounds_input_and_preserves_counts_as_integers(window):
    fill(window)
    assert window.forms["B04"].values()["facts"]["supported"] == 2
    window.forms["B04"].variables["facts.supported"].set("1" * 10000)
    window.submit()
    assert not window.session.view().sealed


def test_p202_window_marks_exposure_and_revision_without_leaking_peer_scores(window):
    app = window
    seal(app.session)
    app.role.set("C")
    app.switch_role()
    app.compare()
    assert "意见已暴露" in app.status.get()
    app.adjudicate()
    app.freeze()
    app.revise()
    assert "非首次独立评分" in app.status.get()
    for role in ("A", "B"):
        app.role.set(role)
        app.switch_role()
        assert "意见已暴露" in app.status.get() and "非首次独立评分" in app.status.get()
        assert app.output.get("1.0", "end").strip() == ""
        assert all(v.get() == "" for form in app.forms.values() for v in form.variables.values())
