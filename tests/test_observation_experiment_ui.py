"""Real Tk and generated photos; all outgoing traffic is MockTransport."""

from importlib import import_module, util
from threading import Event
import socket
import time
import tkinter as tk

import httpx
import pytest
from PIL import Image

from meijian_v2 import vision_provider as provider
from test_face_pilot import cartoon
from test_vision_provider import config, envelope


def api():
    assert util.find_spec("meijian_v2.observation_experiment_ui") is not None, "experiment window missing"
    return import_module("meijian_v2.observation_experiment_ui")


@pytest.fixture(scope="module")
def tk_runtime():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("live network/config forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def window(tk_runtime):
    app = api().ObservationExperimentWindow(tk.Toplevel(tk_runtime))
    yield app
    app.close()


def setup(window, monkeypatch, tmp_path, handler=None):
    module = api()
    path = tmp_path / "SYNTHETIC-PRIVATE.png"
    path.write_bytes(cartoon())
    reads, calls = [], []
    monkeypatch.setattr(module.filedialog, "askopenfilename", lambda **kw: str(path))
    monkeypatch.setattr(module, "load_local_config", lambda: reads.append(1) or
        config(provider, model_id="DeepSeek-V4.1-Flash"))
    draft = {r: dict(visibility="partial", description="合成可见轮廓", uncertainty="需人工核对",
                    additional_view="unknown") for r in ("B04", "B07", "B08", "C08")}
    def wire(request):
        calls.append(request)
        return handler(request) if handler else envelope(draft)
    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(wire))
    window.select_photo()
    assert reads == calls == []
    window.source.set("self")
    for var in window.consents.values():
        var.set(True)
    window.prepare()
    return reads, calls


def finish(window):
    end = time.monotonic() + 5
    while window._running and time.monotonic() < end:
        window.root.update()
        time.sleep(0.005)
    assert not window._running


def text(window, region="B04"):
    return window.outputs[region].get("1.0", "end-1c")


def test_initial_window_has_no_io_and_disabled_send(window):
    assert str(window.send_button.cget("state")) == "disabled"
    assert window._session is None and window._photo_image is None
    assert all(var.get() == "未标记" for var in window.labels.values())


def test_prepare_discloses_exact_service_and_one_memory_preview(window, monkeypatch, tmp_path):
    reads, calls = setup(window, monkeypatch, tmp_path)
    disclosure = window.disclosure.get("1.0", "end-1c")
    assert reads == [1] and calls == [] and window._photo_image is not None
    for value in ("https://relay.invalid:8443/custom/chat/completions", "DeepSeek-V4.1-Flash", "1张", "失败", "未知"):
        assert value in disclosure
    assert "SYNTHETIC-PRIVATE" not in disclosure
    assert str(window.send_button.cget("state")) != "disabled"


def test_only_exact_confirm_sends_once_then_explicit_reveal_enables_labels(window, monkeypatch, tmp_path):
    reads, calls = setup(window, monkeypatch, tmp_path)
    session = window._session
    window.challenge_entry.insert(0, session.challenge)
    window.send()
    window.send()
    finish(window)
    assert len(calls) == 1 and reads == [1] and window._photo_image is not None
    assert "合成可见轮廓" not in text(window)
    assert all(str(combo.cget("state")) == "disabled" for combo in window.label_controls.values())
    window.reveal()
    for r in ("B04", "B07", "B08", "C08"):
        assert "合成可见轮廓" in text(window, r)
        assert str(window.outputs[r].cget("state")) == "disabled"
        assert str(window.label_controls[r].cget("state")) == "readonly"
    window.labels["B04"].set("部分正确")
    assert window.labels["B04"].get() == "部分正确" and len(calls) == 1


@pytest.mark.parametrize("change", ["photo", "declaration", "clear"])
def test_changes_clear_photo_result_labels_and_old_permission(window, monkeypatch, tmp_path, change):
    _, calls = setup(window, monkeypatch, tmp_path)
    old = window._session
    window.challenge_entry.insert(0, old.challenge)
    window.send()
    finish(window)
    window.reveal()
    window.labels["B04"].set("正确")
    if change == "photo":
        window.select_photo()
    elif change == "declaration":
        window.view.set("front")
    else:
        window.clear()
    assert window._session is None and window._photo_image is None
    assert all(var.get() == "未标记" for var in window.labels.values())
    assert "合成可见轮廓" not in text(window) and window.challenge_entry.get() == ""
    window.send()
    assert len(calls) == 1 and old._closed


def test_wrong_confirmation_has_zero_wire_and_cannot_be_retried(window, monkeypatch, tmp_path):
    _, calls = setup(window, monkeypatch, tmp_path)
    window.challenge_entry.insert(0, "wrong")
    window.send()
    finish(window)
    assert calls == [] and "REMOTE_NOT_AUTHORIZED" in window.status.cget("text")
    window.send()
    assert calls == []


@pytest.mark.parametrize("kind", ["service", "invalid", "no_result"])
def test_failures_do_not_enable_scoring_or_invent_observations(window, monkeypatch, tmp_path, kind):
    _, calls = setup(window, monkeypatch, tmp_path,
        lambda request: httpx.Response(500 if kind == "service" else 200, content=b"PRIVATE-invalid"))
    if kind == "no_result":
        from meijian_v2.face_observation_remote import RemoteObservationResult
        monkeypatch.setattr(window._session, "execute_once", lambda phrase: RemoteObservationResult())
    window.challenge_entry.insert(0, window._session.challenge)
    window.send()
    finish(window)
    window.reveal()
    assert "合成可见轮廓" not in text(window) and "PRIVATE-invalid" not in text(window)
    assert all(str(combo.cget("state")) == "disabled" for combo in window.label_controls.values())


def test_close_during_worker_does_not_join_or_publish_late_result(window, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return httpx.Response(500)
    _, calls = setup(window, monkeypatch, tmp_path, handler)
    session = window._session
    window.challenge_entry.insert(0, session.challenge)
    window.send()
    assert entered.wait(5)
    started = time.monotonic()
    window.close()
    assert time.monotonic() - started < 1
    assert window._session is None and window._photo_image is None and window._result is None
    assert session._closed and len(calls) == 1
    release.set()


def test_external_destroy_clears_tk_and_media_references(window, monkeypatch, tmp_path):
    setup(window, monkeypatch, tmp_path)
    session = window._session
    window.root.destroy()
    assert window._closed and window._session is None and window._photo_image is None
    assert session._closed and window.labels == {} and window.consents == {}


def test_missing_consent_or_picker_cancel_does_not_read_config(window, monkeypatch):
    module = api()
    monkeypatch.setattr(module, "load_local_config", lambda: pytest.fail("no consent"))
    monkeypatch.setattr(module.filedialog, "askopenfilename", lambda **kw: "")
    window.select_photo()
    window.prepare()
    assert window._session is None


def test_unknown_callback_error_closes_and_clears_without_exception_text(window, monkeypatch, tmp_path, capsys):
    setup(window, monkeypatch, tmp_path)
    window.root.report_callback_exception(RuntimeError, RuntimeError("PRIVATE"), None)
    assert window._closed and window._session is None
    assert "PRIVATE" not in capsys.readouterr().err


@pytest.mark.parametrize("size", ["1260x900", "1000x740"])
def test_preview_fits_pane_and_both_sides_remain_usable(window, monkeypatch, tmp_path, size):
    setup(window, monkeypatch, tmp_path)
    window.root.geometry(size)
    window.root.update()
    assert window.photo_label.winfo_width() >= 400
    assert window.outputs['B04'].winfo_width() >= 400
    for dimensions in ((900, 900), (300, 900), (900, 300)):
        window._session._thumbnail.close()
        window._session._thumbnail = Image.new("RGB", dimensions)
        window._resize_photo()
        assert window._photo_image.width() <= window.photo_label.winfo_width()
        assert window._photo_image.height() <= window.photo_label.winfo_height()
        assert abs(window._photo_image.width() / window._photo_image.height() - dimensions[0] / dimensions[1]) < 0.03


def test_external_destroy_cancels_pending_poll(window, monkeypatch, tmp_path, tk_runtime):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return httpx.Response(500)
    setup(window, monkeypatch, tmp_path, handler)
    window.challenge_entry.insert(0, window._session.challenge)
    window.send()
    assert entered.wait(5)
    poll = window._poll_id
    try:
        window.root.destroy()
        assert poll not in tk_runtime.tk.call("after", "info")
    finally:
        release.set()


def test_partial_startup_failure_returns_fixed_code(monkeypatch, tk_runtime, capsys):
    module = api()
    root = tk.Toplevel(tk_runtime)
    monkeypatch.setattr(module.tk, "Tk", lambda: root)
    def fail_after_cleanup(root):
        root.destroy()
        raise RuntimeError("PRIVATE-startup-details")
    monkeypatch.setattr(module, "ObservationExperimentWindow", fail_after_cleanup)
    assert module.main() == 2
    output = capsys.readouterr()
    assert output.out.strip() == "OBSERVATION_EXPERIMENT_START_FAILED" and output.err == ""
