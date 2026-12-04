"""Real Tk viewer using generated in-memory pixels only."""

from importlib import import_module, util
import gc
import tkinter as tk
import weakref

from PIL import Image
import pytest


@pytest.fixture(scope="module")
def tk_runtime():
    root = tk.Tk()
    root.withdraw()
    yield root
    # Expected exception tracebacks can retain this test's interpreter in
    # cycles. Dispose them here, before a later provider worker can collect.
    gc.collect()
    root.destroy()


def viewer(root, **kwargs):
    assert util.find_spec("meijian_v2.evidence_viewer") is not None, "photo viewer missing"
    return import_module("meijian_v2.evidence_viewer").EvidenceViewer(root, **kwargs)


def test_fit_and_actual_pixels_do_not_accumulate_images(tk_runtime):
    app = viewer(tk_runtime)
    source = Image.new("RGB", (1600, 1000), "green")
    copies = []
    def image():
        result = source.copy()
        copies.append(result)
        return result
    try:
        app.show(image, "P02；模型观察视角：左侧面；本地预览1600×1000")
        tk_runtime.update()
        for _ in range(3):
            app.actual_size()
            assert app._photo.width() == 1600 and app._photo.height() == 1000
            assert tuple(map(int, app.canvas.cget("scrollregion").split())) == (0, 0, 1600, 1000)
            app.fit()
            assert app._photo.width() <= app.canvas.winfo_width()
            assert app._photo.height() <= app.canvas.winfo_height()
            assert len(app.canvas.find_all()) == 1
        for copy in copies:
            with pytest.raises(ValueError):
                copy.getpixel((0, 0))
    finally:
        app.close()
        source.close()
    assert app._photo is None and app._fetch is None


def test_new_photo_replaces_existing_view_and_preserves_small_pixels(tk_runtime):
    app = viewer(tk_runtime)
    try:
        app.show(lambda: Image.new("RGB", (20, 40), "red"), "P01")
        top = app.window
        app.actual_size()
        assert app._photo.width() == 20 and app._photo.height() == 40
        app.show(lambda: Image.new("RGB", (50, 30), "blue"), "P02")
        assert app.window is top and "P02" in app.description.cget("text")
        app.actual_size()
        assert app._photo.width() == 50 and app._photo.height() == 30
    finally:
        app.close()


def test_close_and_parent_destroy_release_callbacks_and_image(tk_runtime):
    parent = tk.Toplevel(tk_runtime)
    closed = []
    app = viewer(parent, on_close=lambda: closed.append(True))
    app.show(lambda: Image.new("RGB", (50, 30)), "P01")
    parent.destroy()
    assert app._closed and app._photo is None and app._fetch is None
    assert closed == [True]
    app.close()
    assert closed == [True]


def test_fetch_failure_clears_old_photo_without_exposing_exception(tk_runtime):
    failures = []
    app = viewer(tk_runtime, on_error=lambda: failures.append(True))
    app.show(lambda: Image.new("RGB", (50, 30)), "P01")
    def broken():
        raise ValueError("PRIVATE-RESPONSE")
    app.show(broken, "P02")
    assert failures == [True] and app._closed and app._photo is None and app._fetch is None


def test_failed_initialization_destroys_its_partial_window(tk_runtime, monkeypatch):
    module = import_module("meijian_v2.evidence_viewer")
    before = set(tk_runtime.winfo_children())
    def failed(*args, **kwargs):
        raise RuntimeError("SYNTHETIC-WIDGET-FAILURE")
    monkeypatch.setattr(module.ttk, "Label", failed)
    with pytest.raises(RuntimeError, match="^SYNTHETIC-WIDGET-FAILURE$"):
        module.EvidenceViewer(tk_runtime)
    assert set(tk_runtime.winfo_children()) == before


def test_runtime_teardown_collects_cycles_while_still_on_creator_thread(monkeypatch):
    # This tests fixture GC, not Tcl initialization. The other five tests use
    # real Tk; a second interpreter here can fail before reaching this assertion.
    class Root:
        def withdraw(self):
            pass

        def destroy(self):
            pass

    monkeypatch.setattr(tk, "Tk", Root)
    runtime = tk_runtime.__wrapped__()
    root = next(runtime)
    reference = weakref.ref(root)
    retained = [root]
    retained.append(retained)
    del retained, root
    try:
        with pytest.raises(StopIteration):
            next(runtime)
        assert reference() is None, "fixture leaves an interpreter for worker GC"
    finally:
        gc.collect()
