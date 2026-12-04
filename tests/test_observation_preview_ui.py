"""Real Tk controls and synthetic results; the preview never owns a sender."""

from dataclasses import replace
import gc
from importlib import import_module, util
import logging
import socket
import sys
import tkinter as tk

import pytest

from meijian_v2 import face_observation_pilot as pilot
from meijian_v2 import face_observation_remote as remote
from meijian_v2 import vision_provider as provider
from test_observation_preview import draft, execute_mock


def api():
    assert util.find_spec("meijian_v2.observation_preview_ui") is not None, "read-only preview window missing"
    return import_module("meijian_v2.observation_preview_ui")


@pytest.fixture(scope="module")
def tk_runtime():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("display must not read photos/configuration or send requests")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)
    monkeypatch.setattr(remote, "load_local_config", forbidden)
    monkeypatch.setattr(remote, "load_selected_photo", forbidden)


@pytest.fixture
def window(tk_runtime):
    app = api().ObservationPreviewWindow(tk.Toplevel(tk_runtime))
    app.root.update()
    yield app
    app.close()


def output(window):
    return window.output.get("1.0", "end-1c")


def test_four_regions_and_limits_stay_unreviewed(window, draft):
    assert window.show_result(remote.RemoteObservationResult(draft, remote_api_called=True), include_model_text=True)
    text = output(window)
    for value in ("B04", "鼻基底", "B07", "鼻梁", "B08", "鼻翼", "C08", "下巴", "局部轮廓可见",
                  "缺少侧面角度", "测试假定遮挡", "测试图无法判断", "部分可见", "清楚可见", "不可见", "无法评估"):
        assert value in text
    assert text.index("B04") < text.index("B07") < text.index("B08") < text.index("C08")
    assert "unreviewed_model_draft" in window.notice.cget("text")
    assert "不证明语义安全" in window.notice.cget("text")
    assert "not_strictly_validated" in text and "not_needed" in text and "不构成无需补拍" in text
    assert "模型请求标识：未知" in text and "实际模型版本：未知" in text
    assert "结果真实调用标记：是" in text and "本次预览新增调用：0" in text


def test_default_hidden_and_disabled_widget_do_not_retain_source(window, draft):
    source = remote.RemoteObservationResult(draft)
    refs = sys.getrefcount(source)
    window.show_result(source)
    assert sys.getrefcount(source) == refs
    assert not any(value is source or value is draft for value in vars(window).values())
    assert "局部轮廓可见" not in output(window) and "缺少侧面角度" not in output(window)
    assert window.preview.regions[0].text_status == "hidden"
    assert str(window.output.cget("state")) == "disabled"
    before = output(window)
    window.output.insert("1.0", "SHOULD-NOT-APPEAR")
    assert output(window) == before


@pytest.mark.parametrize("error", [None, "PROVIDER_ERROR", "PROVIDER_TIMEOUT", "MODEL_OUTPUT_INVALID", "EXECUTION_CANCELLED"])
def test_missing_or_failed_result_replaces_old_observations(window, draft, error):
    window.show_result(remote.RemoteObservationResult(draft), include_model_text=True)
    assert "局部轮廓可见" in output(window)
    result = remote.RemoteObservationResult(error_code=error, remote_api_called=True,
        failure_phase="candidate_graph" if error == "MODEL_OUTPUT_INVALID" else None)
    assert window.show_result(result, include_model_text=True)
    text = output(window)
    assert "局部轮廓可见" not in text and "缺少侧面角度" not in text
    assert window.preview.status == ("failed" if error else "no_result")
    assert error in text if error else "未取得观察结果" in text
    assert all(code in text for code in ("B04", "B07", "B08", "C08"))
    assert "未取得补充视角意见" in text and "正常" not in window.status.cget("text")
    if result.failure_phase:
        assert "candidate_graph" in text


@pytest.mark.parametrize("kind", ["dict", "preview_object", "contradiction", "unknown_error"])
def test_rejected_input_clears_old_text_with_fixed_error(window, draft, kind):
    window.show_result(pilot.ObservationResult(draft), include_model_text=True)
    bad = {"dict": {"description": "PRIVATE"}, "preview_object": window.preview,
        "contradiction": remote.RemoteObservationResult(draft, error_code="PROVIDER_TIMEOUT"),
        "unknown_error": remote.RemoteObservationResult(error_code="PRIVATE")}[kind]
    assert window.show_result(bad, include_model_text=True) is False
    assert window.preview is None and output(window) == ""
    assert "OBSERVATION_PREVIEW_INVALID" in window.status.cget("text")
    assert "PRIVATE" not in window.status.cget("text")


@pytest.mark.parametrize("value,hidden", [("路径为/secret.png", ()),
    ("https://synthetic.invalid/face", ()), ("合成秘密标记", ("秘密标记",))])
def test_display_uses_existing_screening_on_description_and_uncertainty(window, draft, value, hidden):
    changed = replace(draft, regions=(replace(draft.regions[0], description=value, uncertainty=value), *draft.regions[1:]))
    window.show_result(pilot.ObservationResult(changed), include_model_text=True, hidden_text=hidden)
    text = output(window)
    assert value not in text and text.count("[已隐藏") >= 2
    assert window.preview.regions[0].text_status == "screened_unreviewed"


def test_closed_window_drops_preview_and_ignores_late_result(window, draft):
    window.show_result(pilot.ObservationResult(draft), include_model_text=True)
    preview_id = id(window.preview)
    window.close()
    assert window.preview is None and not window.root.winfo_exists()
    assert window.show_result(pilot.ObservationResult(draft), include_model_text=True) is False
    window.close()
    gc.collect()
    assert not any(id(value) == preview_id for value in gc.get_objects())


def test_external_destroy_also_drops_preview(window, draft):
    window.show_result(pilot.ObservationResult(draft), include_model_text=True)
    window.root.destroy()
    assert window.preview is None
    assert window.show_result(pilot.ObservationResult(draft)) is False


def test_callback_exception_clears_display_without_logging_private_error(window, draft, capsys):
    window.show_result(pilot.ObservationResult(draft), include_model_text=True)
    window.root.report_callback_exception(ValueError, ValueError("PRIVATE"), None)
    assert window.preview is None and output(window) == ""
    assert "OBSERVATION_PREVIEW_DISPLAY_FAILED" in window.status.cget("text")
    assert "PRIVATE" not in window.status.cget("text")
    assert capsys.readouterr().err == ""


def test_partial_render_failure_does_not_leave_old_or_partial_observations(window, draft, monkeypatch):
    window.show_result(pilot.ObservationResult(draft), include_model_text=True)
    def broken(*args, **kwargs):
        raise ValueError("PRIVATE")
    monkeypatch.setattr(window.output, "insert", broken)
    assert window.show_result(pilot.ObservationResult(draft), include_model_text=True) is False
    assert window.preview is None and output(window) == ""
    assert "PRIVATE" not in window.status.cget("text")


@pytest.mark.parametrize("size", ["760x560", "1000x760"])
def test_notice_footer_and_scroll_stay_accessible(window, draft, size):
    window.root.geometry(size)
    changed = replace(draft, regions=(replace(draft.regions[0], description="合成显示测试。" * 60), *draft.regions[1:]))
    window.show_result(pilot.ObservationResult(changed), include_model_text=True)
    window.root.update()
    for widget in (window.notice, window.close_button, window.output, window.output.vbar):
        assert widget.winfo_ismapped()
        bottom = widget.winfo_rooty() - window.root.winfo_rooty() + widget.winfo_height()
        assert 0 < bottom <= window.root.winfo_height()
    window.output.yview_moveto(1)
    window.root.update()
    assert window.output.yview()[1] == 1


def test_preview_of_mock_execution_never_executes_again(window, monkeypatch):
    result, source, calls = execute_mock(real_marker=True)
    assert calls == 1
    def forbidden(*args, **kwargs):
        pytest.fail("display attempted a second execution")
    monkeypatch.setattr(provider._VisionAdapter, "execute", forbidden)
    window.show_result(result, include_model_text=True)
    assert window.preview.provenance.requested_model == source.requested_model
    assert "本次预览新增调用：0" in output(window)


def test_display_has_no_io_logs_or_terminal_output(window, draft, caplog, capsys):
    active = [True]
    def audit(event, args):
        if active[0] and (event == "open" or event.startswith("socket.") or event.startswith("subprocess.")):
            raise AssertionError("display attempted IO")
    sys.addaudithook(audit)
    caplog.set_level(logging.DEBUG)
    try:
        window.show_result(remote.RemoteObservationResult(draft), include_model_text=True)
        window.show_result(remote.RemoteObservationResult(error_code="PROVIDER_TIMEOUT"))
        window.close()
    finally:
        active[0] = False
    captured = capsys.readouterr()
    assert captured.out == captured.err == caplog.text == ""


@pytest.mark.parametrize("fail", [False, True])
def test_blocking_viewer_releases_preview_on_normal_or_exception_exit(tk_runtime, draft, monkeypatch, fail):
    module = api()
    root = tk.Toplevel(tk_runtime)
    windows = []
    original = module.ObservationPreviewWindow
    class TrackedWindow(original):
        def __init__(self, *args):
            super().__init__(*args)
            windows.append(self)
    def loop():
        assert "局部轮廓可见" in output(windows[0])
        if fail:
            raise ValueError("PRIVATE")
    monkeypatch.setattr(module, "ObservationPreviewWindow", TrackedWindow)
    monkeypatch.setattr(module.tk, "Tk", lambda: root)
    monkeypatch.setattr(root, "mainloop", loop)
    assert module.show_observation_preview(remote.RemoteObservationResult(draft)) is (not fail)
    assert windows[0].preview is None and not root.winfo_exists()
