"""Strict report GUI with real Tk controls and synthetic Mock results only."""

from importlib import import_module, util
import socket
from threading import Event
import time
import tkinter as tk

import httpx
import pytest

from meijian_v2 import vision_provider as provider
from meijian_v2.report_demo import _candidate
from test_face_pilot import cartoon
from test_vision_provider import config, envelope


def api():
    assert util.find_spec("meijian_v2.structured_report_ui") is not None, "report window missing"
    return import_module("meijian_v2.structured_report_ui")


@pytest.fixture(scope="module")
def tk_runtime():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("real IO forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def window(tk_runtime):
    app = api().StructuredReportWindow(tk.Toplevel(tk_runtime))
    yield app
    app.close()


def prepare(window, monkeypatch, tmp_path, *, sample="partial", handler=None):
    module = api()
    path = tmp_path / "SYNTHETIC-PRIVATE.png"
    path.write_bytes(cartoon())
    reads, calls = [], []
    monkeypatch.setattr(module.filedialog, "askopenfilename", lambda **kw: str(path))
    monkeypatch.setattr(module, "load_local_config", lambda: reads.append(1) or
        config(provider, model_id="DeepSeek-V4.1-Flash"))
    def wire(request):
        calls.append(request)
        return handler(request) if handler else envelope(_candidate(sample))
    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(wire))
    window.select_photo()
    assert reads == calls == []
    window.source.set("self")
    for var in window.consents.values():
        var.set(True)
    window.prepare()
    return calls, reads


def send(window):
    window.challenge_entry.insert(0, window._session.challenge)
    window.send()


def finish(window):
    deadline = time.monotonic() + 5
    while window._running and time.monotonic() < deadline:
        window.root.update()
        time.sleep(0.005)
    assert not window._running


def test_initial_launch_is_empty_without_config_or_sender(window):
    assert "结构化报告" in window.root.title()
    assert window._session is None and window._report_view is None
    assert str(window.send_button.cget("state")) == "disabled"
    assert window.summary.get("1.0", "end-1c") == ""


def test_success_shows_summary_subregions_evidence_limits_retake_versions(window, monkeypatch, tmp_path):
    calls, reads = prepare(window, monkeypatch, tmp_path)
    disclosure = window.disclosure.get("1.0", "end-1c")
    assert "结构化" in disclosure and "meijian.report.prompt.v1" in disclosure
    assert "https://relay.invalid:8443/custom/chat/completions" in disclosure and reads == [1] and calls == []
    send(window)
    window.send()
    finish(window)
    assert len(calls) == 1 and window._photo_image is not None
    summary = window.summary.get("1.0", "end-1c")
    for value in ("4个部位有候选观察", "技术质量", "meijian.report.prompt.v1", "实际模型版本：未知", "meijian.vision.v1"):
        assert value in summary
    for code in ("B04", "B07", "B08", "C08"):
        text = window.outputs[code].get("1.0", "end-1c")
        assert "P01" in text and "补拍" in text and "候选" in text
        assert str(window.outputs[code].cget("state")) == "disabled"
        assert str(window.label_controls[code].cget("state")) == "readonly"
    assert "照片事实与视觉准确性未独立验证" in window.notice.cget("text")
    assert "鼻翼根部" in window.outputs["B04"].get("1.0", "end-1c")
    assert "鼻尖" in window.outputs["B08"].get("1.0", "end-1c")
    assert "SYNTHETIC-PRIVATE" not in summary


@pytest.mark.parametrize("sample,error", [("needs_input", None), ("invalid", "MODEL_OUTPUT_INVALID"), ("failed", "PROVIDER_ERROR")])
def test_failure_and_insufficient_input_are_honest_and_not_scored(window, monkeypatch, tmp_path, sample, error):
    calls, _ = prepare(window, monkeypatch, tmp_path, sample="needs_input" if sample == "needs_input" else "invalid",
        handler=(lambda req: httpx.Response(503, content=b"PRIVATE")) if sample == "failed" else None)
    send(window)
    finish(window)
    assert len(calls) == 1
    text = window.summary.get("1.0", "end-1c")
    assert ("无法确定" in text) if error is None else error in text
    assert "PRIVATE" not in text
    assert all(str(control.cget("state")) == "disabled" for control in window.label_controls.values())
    if error:
        assert "补拍：" not in text and "可见候选：" not in text


def test_contract_diagnostic_is_visible_in_failed_report_without_retry(window, monkeypatch, tmp_path):
    candidate = _candidate("partial")
    candidate["observations"][0]["appearance"] = "PRIVATE-CANDIDATE"
    calls, _ = prepare(window, monkeypatch, tmp_path, handler=lambda req: envelope(candidate))
    send(window)
    finish(window)
    text = window.summary.get("1.0", "end-1c")
    assert "候选契约诊断：invalid_enum；位置：Observation.appearance" in text
    assert "MODEL_OUTPUT_INVALID" in text and "candidate_contract" in text
    assert "PRIVATE-CANDIDATE" not in text
    assert all(str(control.cget("state")) == "disabled" for control in window.label_controls.values())
    window.reveal()
    window.send()
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["photo", "declaration", "clear"])
def test_new_context_clears_report_feedback_and_confirmation(window, monkeypatch, tmp_path, change):
    calls, _ = prepare(window, monkeypatch, tmp_path)
    send(window)
    finish(window)
    window.labels["B04"].set("正确")
    if change == "photo":
        window.select_photo()
    elif change == "declaration":
        window.mirror.set("mirrored")
    else:
        window.clear()
    assert window.summary.get("1.0", "end-1c") == ""
    assert window._report_view is None and window._session is None and window._photo_image is None
    assert all(v.get() == "未标记" for v in window.labels.values())
    window.send()
    assert len(calls) == 1


def test_tampered_result_display_rejection_clears_old_report_without_new_wire(window, monkeypatch, tmp_path):
    calls, _ = prepare(window, monkeypatch, tmp_path)
    send(window)
    finish(window)
    window._result._response.observations.clear()
    window.reveal()
    assert window._report_view is None and window.summary.get("1.0", "end-1c") == ""
    assert all(window.outputs[c].get("1.0", "end-1c") == "" for c in window.outputs)
    assert "STRUCTURED_REPORT_DISPLAY_FAILED" in window.status.cget("text")
    assert len(calls) == 1


def test_inflight_close_has_no_tk_callback_or_late_publication(window, monkeypatch, tmp_path, tk_runtime):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(_candidate("partial"))
    calls, _ = prepare(window, monkeypatch, tmp_path, handler=handler)
    session = window._session
    send(window)
    assert entered.wait(5)
    callback = window._poll_id
    started = time.monotonic()
    window.close()
    assert time.monotonic() - started < 1
    assert session._closed and len(calls) == 1 and window.summary is None
    assert window._report_view is None and window._photo_image is None and window._session is None
    assert callback not in tk_runtime.tk.call("after", "info")
    release.set()


def test_worker_exception_after_send_retains_call_marker_without_raw_error(window, monkeypatch, tmp_path):
    calls, _ = prepare(window, monkeypatch, tmp_path)
    execute = window._session.execute_once
    def fail_after_send(phrase):
        execute(phrase)
        raise RuntimeError("PRIVATE-EXCEPTION")
    monkeypatch.setattr(window._session, "execute_once", fail_after_send)
    send(window)
    finish(window)
    assert len(calls) == 1 and "True" in window.status.cget("text")
    assert "PRIVATE" not in window.status.cget("text") and window.summary.get("1.0", "end-1c") == ""


@pytest.mark.parametrize("size", ["1260x900", "1000x740"])
def test_summary_and_photo_remain_usable_at_supported_sizes(window, monkeypatch, tmp_path, size):
    prepare(window, monkeypatch, tmp_path)
    window.root.geometry(size)
    window.root.update()
    assert window._photo_image.width() <= window.photo_label.winfo_width()
    assert window._photo_image.height() <= window.photo_label.winfo_height()
    assert window.summary.winfo_width() >= 400 and window.summary.winfo_height() >= 100
