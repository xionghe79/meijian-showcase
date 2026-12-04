"""Only fixed, non-sensitive diagnostics leave a failed paired attempt."""

import tkinter as tk

import httpx
import pytest

from meijian_v2 import paired_report_session
from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.structured_report import StructuredReportError
from meijian_v2.vision_provider import ProviderError
from test_evidence_viewer import tk_runtime
from test_glabella_paired_report import glabella_candidate
from test_paired_report_session import offline, pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_vision_provider import envelope


def raise_transport(error_type, request):
    raise error_type("SYNTHETIC-PRIVATE", request=request)


@pytest.mark.parametrize(("handler", "phase", "status"), [
    (lambda _: httpx.Response(401, text="SYNTHETIC-PRIVATE"), "http_status", 401),
    (lambda _: httpx.Response(429, text="SYNTHETIC-PRIVATE"), "http_status", 429),
    (lambda _: httpx.Response(503, text="SYNTHETIC-PRIVATE"), "http_status", 503),
    (lambda _: httpx.Response(999, text="SYNTHETIC-PRIVATE"), "http_status", None),
    (lambda _: httpx.Response(200, headers={"Content-Encoding": "SYNTHETIC-PRIVATE"},
                             stream=httpx.ByteStream(b"SYNTHETIC-PRIVATE")), "http_content_encoding", 200),
    (lambda req: raise_transport(httpx.ConnectError, req), "http_connect", None),
    (lambda req: raise_transport(httpx.ReadError, req), "http_read", None),
    (lambda req: raise_transport(httpx.RemoteProtocolError, req), "http_transport", None),
])
def test_v8_provider_failures_keep_only_safe_detail(pictures, monkeypatch, caplog, handler, phase, status):
    session, calls, _ = prepare(pictures, monkeypatch, glabella=True, handler=handler)
    try:
        result = session.execute_once(session.challenge)
        assert (result.error_code, result.failure_phase, result.http_status) == ("PROVIDER_ERROR", phase, status)
        report = session.project(result)
        assert result.remote_api_called and report.status == "failed" and not session.project_guidance(result).items
        assert phase in report.full_text
        assert ("HTTP 状态：" in report.full_text) == (status is not None)
        if status is not None:
            assert f"HTTP 状态：{status}" in report.full_text
        assert "SYNTHETIC-PRIVATE" not in report.full_text + repr(result) + caplog.text
        object.__setattr__(result, "http_status", 200 if status != 200 else 503)
        try:
            with pytest.raises(StructuredReportError):
                session.project(result)
        finally:
            object.__setattr__(result, "http_status", status)
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("exception", [RuntimeError, ProviderError])
def test_local_report_failure_is_distinct_after_successful_response(pictures, monkeypatch, caplog, exception):
    session, calls, _ = prepare(pictures, monkeypatch, glabella=True, handler=lambda _: envelope(glabella_candidate()))

    def fail_report(*args):
        raise exception("SYNTHETIC-PRIVATE")

    monkeypatch.setattr(paired_report_session, "_report", fail_report)
    try:
        result = session.execute_once(session.challenge)
        assert (result.error_code, result.failure_phase, result.http_status) == ("PROVIDER_ERROR", "local_report", None)
        report = session.project(result)
        assert "本地报告转换" in report.full_text and "SYNTHETIC-PRIVATE" not in report.full_text + caplog.text
        assert len(calls) == 1
    finally:
        session.close()


def test_v8_window_shows_safe_http_detail(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), glabella=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path,
            handler=lambda _: httpx.Response(413, text="SYNTHETIC-PRIVATE"))
        send(window)
        finish(window)
        detail = window.details.get("1.0", "end")
        assert "失败阶段：http_status" in detail and "HTTP 状态：413" in detail
        assert "SYNTHETIC-PRIVATE" not in detail
        assert len(calls) == 1
    finally:
        window.close()
