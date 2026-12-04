"""Review regressions: synthetic files and fake network backends exclusively."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import io
import logging
import socket
import ssl
from threading import Event

import httpx
from httpcore._backends.mock import MockBackend
import pytest

from meijian_v2 import face_remote as remote, vision_provider as provider
from test_face_pilot import cartoon, candidate, declarations
from test_vision_provider import config, envelope


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("review fixes cannot access network or real configuration")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(remote, "load_local_config", forbidden)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "SYNTHETIC-ONLY.png"
    path.write_bytes(cartoon())
    return path


def signed_fake(photo, monkeypatch, handler=None, clock=None, real_wire=None):
    """Test-side capability only; deliberately bypass UI to test shared execution.

    This helper is never an application approval source. All wire IO is fake.
    """
    calls = []
    cfg = config(provider, model_id="DeepSeek-V4.1-Flash")
    session = remote._FaceRemoteSession(photo, config=cfg,
        declarations=declarations(), **({"clock": clock} if clock else {}))
    adapter = session._adapter
    def wire(request):
        calls.append(request)
        return handler(request)
    monkeypatch.setattr(adapter, "_remote", True)
    monkeypatch.setattr(adapter, "_new_transport", real_wire or (
        lambda tls: httpx.MockTransport(wire)))
    session._execution = provider._VisionAdapter.authorize(adapter,
        session._photos, session._context, processing_approved=True, transfer_approved=True)
    session._confirmed = True
    return session, calls


def test_old_noninteractive_self_confirmation_cannot_issue(photo, monkeypatch, draft):
    calls = []
    monkeypatch.setattr(remote._FaceRemoteAdapter, "_new_transport", lambda *a:
        httpx.MockTransport(lambda req: calls.append(req) or envelope(candidate(draft))))
    with remote._FaceRemoteSession(photo, config=config(provider),
            declarations=declarations()) as session:
        with pytest.raises((AttributeError, provider.ProviderError)):
            session.confirm(session.confirmation_phrase)
        assert session._execution is None
        with pytest.raises(provider.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            session.execute()
    assert not calls


def test_ordinary_face_adapter_cannot_mint_a_real_permit(photo):
    with remote._FaceRemoteSession(photo, config=config(provider),
            declarations=declarations()) as session:
        with pytest.raises(provider.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            session._adapter.authorize(session._photos, session._context,
                processing_approved=True, transfer_approved=True)


@pytest.mark.parametrize("args", [
    ["--photo", r"D:\SYNTHETIC-PRIVATE\photo.jpg"],
    ["--unknown=SYNTHETIC-SECRET"], ["SYNTHETIC-SECRET"],
    ["--send-real=SYNTHETIC-SECRET"], ["--send-r", "--load-l"],
])
def test_parser_never_reflects_arguments(args, capsys, monkeypatch):
    monkeypatch.setattr(remote, "load_selected_photo",
                        lambda *a, **k: pytest.fail("parser must not read photos"))
    with pytest.raises(SystemExit) as caught:
        remote.main(args)
    assert caught.value.code == 2
    output = capsys.readouterr()
    assert output.err == "FACE_ARGUMENT_INVALID\n" and not output.out


@pytest.mark.parametrize("wire_bytes", [
    b"HTTP/1.1 503 Unavailable\r\nX-Private: SYNTHETIC-SECRET\r\nContent-Length: 0\r\n\r\n",
    b"SYNTHETIC-SECRET\r\n\r\n",
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nSYNTHETIC-SECRET\r\n",
])
def test_real_transport_logs_are_redacted_before_factories_and_handlers(
        photo, monkeypatch, caplog, capsys, wire_bytes):
    original_factory = logging.getLogRecordFactory()
    factory_messages = []
    def existing_factory(*args, **kwargs):
        factory_messages.append(repr(args) + repr(kwargs))
        return original_factory(*args, **kwargs)
    monkeypatch.setattr(logging, "_logRecordFactory", existing_factory)
    caplog.set_level(logging.DEBUG)
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    child = logging.getLogger("httpcore.http11")
    child.addHandler(handler)
    def real_wire(tls):
        transport = httpx.HTTPTransport(verify=tls, trust_env=False, retries=0)
        transport._pool._network_backend = MockBackend([wire_bytes])
        return transport
    try:
        session, _ = signed_fake(photo, monkeypatch, real_wire=real_wire)
        with session:
            report = session.execute()
        exposed = caplog.text + output.getvalue() + repr(factory_messages)
        captured = capsys.readouterr()
        exposed += captured.out + captured.err + remote.format_summary(report)
        assert "SYNTHETIC-SECRET" not in exposed
        assert report.error_code == "PROVIDER_ERROR"
        assert logging.getLogRecordFactory() is existing_factory
        assert handler in child.handlers
    finally:
        child.removeHandler(handler)
        handler.close()


def test_wire_scope_preserves_other_threads_modules_and_debug_changes(
        photo, monkeypatch, caplog, draft):
    caplog.set_level(logging.DEBUG)
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        logging.getLogger("application.other").warning("APPLICATION-ALIVE")
        logging.getLogger("httpcore.http11").debug("SYNTHETIC-SECRET")
        return envelope(candidate(draft))
    session, calls = signed_fake(photo, monkeypatch, handler)
    before = logging.getLogRecordFactory()
    child = logging.getLogger("httpcore.http11")
    monkeypatch.setattr(child, "level", child.level)
    with session, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(session.execute)
        assert entered.wait(5)
        try:
            logging.getLogger("httpcore.http11").setLevel(logging.DEBUG)
            logging.getLogger("httpcore.http11").info("UNRELATED-THREAD-ALIVE")
        finally:
            release.set()
        assert future.result(5).error_code is None
    assert "SYNTHETIC-SECRET" not in caplog.text
    assert "APPLICATION-ALIVE" in caplog.text
    assert "UNRELATED-THREAD-ALIVE" in caplog.text
    assert logging.getLogRecordFactory() is before and len(calls) == 1


@pytest.mark.parametrize("kind,phase", [
    ("missing", "candidate_contract"), ("type", "candidate_contract"),
    ("face_relation", "candidate_contract"), ("attribute", "candidate_contract"),
    ("evidence_view", "candidate_graph"),
])
def test_contract_and_graph_diagnostics(photo, monkeypatch, draft, kind, phase):
    value = deepcopy(candidate(draft))
    if kind == "missing":
        del value["photos"][0]["face_count"]
    elif kind == "type":
        value["photos"][0]["face_count"] = True
    elif kind == "face_relation":
        value["photos"][0]["face_assessability"] = "no_face"
    elif kind == "attribute":
        value["observations"][0]["appearance"] = "darker"
    else:
        value["observations"][0]["evidence"][0]["view"] = "left_profile"
    session, calls = signed_fake(photo, monkeypatch, lambda req: envelope(value))
    with session:
        report = session.execute()
    assert (report.error_code, report.failure_phase) == ("MODEL_OUTPUT_INVALID", phase)
    assert len(calls) == 1 and not report.regions["B08"]["observations"]


@pytest.mark.parametrize("action,valid,expected", [
    (None, True, None), ("cancel", True, "EXECUTION_CANCELLED"),
    ("cancel", False, "EXECUTION_CANCELLED"),
    ("revoke", False, "AUTHORIZATION_REVOKED"),
    ("timeout", False, "PROVIDER_TIMEOUT"),
])
def test_lifecycle_wins_over_late_responses(photo, monkeypatch, draft, action, valid, expected):
    entered, release = Event(), Event()
    now = [0.0]
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(candidate(draft)) if valid else httpx.Response(200, content=b"bad-json")
    session, calls = signed_fake(photo, monkeypatch, handler, lambda: now[0])
    with session, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(session.execute)
        assert entered.wait(5)
        try:
            with pytest.raises(provider.ProviderError, match="EXECUTION_USED"):
                session.execute()
            if action == "timeout":
                now[0] = 31.0
            elif action:
                getattr(session, action)()
        finally:
            release.set()
        report = future.result(5)
    assert report.error_code == expected and report.failure_phase is None
    assert len(calls) == 1 and not session._photos.is_open
    if expected:
        assert not report.regions["B08"]["observations"]


@pytest.mark.parametrize("phase", ["outer", "assistant"])
def test_cancel_racing_with_json_exception_wins(photo, monkeypatch, phase):
    entered, release = Event(), Event()
    original = provider._strict_json
    def parsing(raw):
        if phase == "outer" or isinstance(raw, str):
            entered.set()
            assert release.wait(5)
        return original(raw)
    monkeypatch.setattr(provider, "_strict_json", parsing)
    def handler(request):
        if phase == "outer":
            return httpx.Response(200, content=b"bad-json")
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
            "message": {"role": "assistant", "content": "bad-json"}}]})
    session, calls = signed_fake(photo, monkeypatch, handler)
    with session, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(session.execute)
        assert entered.wait(5)
        try:
            session.cancel()
        finally:
            release.set()
        report = future.result(5)
    assert report.error_code == "EXECUTION_CANCELLED" and report.failure_phase is None
    assert len(calls) == 1


def test_invalid_stream_ending_after_timeout_is_timeout(photo, monkeypatch):
    now = [0.0]
    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"bad-json"
            now[0] = 31.0
    session, calls = signed_fake(photo, monkeypatch,
        lambda req: httpx.Response(200, stream=Stream()), lambda: now[0])
    with session:
        report = session.execute()
    assert report.error_code == "PROVIDER_TIMEOUT" and report.failure_phase is None
    assert len(calls) == 1


def terminal(monkeypatch, photo, cfg, reply, output):
    """Patch actual IO, not a production approval callback or a session signer."""
    monkeypatch.setattr(remote.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(remote.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(remote, "_pick_photo", lambda: photo)
    answers = iter(["1", "I AGREE", "front", "unknown"])
    def read(prompt):
        if "FACE CONFIRM" in prompt:
            return reply(prompt)
        return next(answers)
    monkeypatch.setattr(remote, "input", read, raising=False)
    monkeypatch.setattr(remote, "print", output.append, raising=False)
    return remote._console_real(cfg)


@pytest.mark.parametrize("change", ["wrong_phrase", "expired", "non_tty", "model", "photo", "request", "purpose"])
def test_terminal_approval_bound_to_disclosed_session(photo, monkeypatch, change):
    cfg = config(provider, model_id="DeepSeek-V4.1-Flash")
    now = [0.0]
    sessions, transports, output = [], [], []
    original = remote._FaceRemoteSession
    class ObservedSession(original):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw, clock=lambda: now[0])
            sessions.append(self)
    monkeypatch.setattr(remote, "_FaceRemoteSession", ObservedSession)
    monkeypatch.setattr(httpx, "HTTPTransport",
        lambda **kw: transports.append(kw) or pytest.fail("no wire before approval"))
    def reply(prompt):
        from dataclasses import replace
        session = sessions[0]
        if change == "wrong_phrase":
            return "wrong"
        if change == "expired":
            now[0] = 121.0
        elif change == "non_tty":
            monkeypatch.setattr(remote.sys.stdin, "isatty", lambda: False)
        elif change == "model":
            session._adapter.config = replace(cfg, model_id="changed")
        elif change == "photo":
            session._photos._buffers[0][0] ^= 1
        elif change == "request":
            session._context.request.photos[0].declared_view = "left_profile"
        elif change == "purpose":
            # Simulate a changed execution purpose after disclosure.
            old = remote._FaceRemoteAdapter.confirmation
            monkeypatch.setattr(remote._FaceRemoteAdapter, "confirmation",
                lambda *a: replace(old(*a), purpose="different_purpose"))
        return prompt.split("【", 1)[1].split("】", 1)[0]
    code = terminal(monkeypatch, photo, cfg, reply, output)
    assert code in {1, 2} and not transports
    assert sessions[0]._execution is None and not sessions[0]._photos.is_open


def test_terminal_real_transport_retains_wire_security(photo, monkeypatch, draft):
    cfg = config(provider, model_id="DeepSeek-V4.1-Flash")
    calls, options, output = [], [], []
    def factory(**kwargs):
        options.append(kwargs)
        return httpx.MockTransport(lambda req: calls.append(req) or envelope(candidate(draft)))
    monkeypatch.setattr(httpx, "HTTPTransport", factory)
    code = terminal(monkeypatch, photo, cfg,
        lambda prompt: prompt.split("【", 1)[1].split("】", 1)[0], output)
    assert code == 0 and len(calls) == len(options) == 1
    assert options[0]["verify"].verify_mode == ssl.CERT_REQUIRED
    assert options[0]["verify"].check_hostname
    assert options[0]["verify"].minimum_version >= ssl.TLSVersion.TLSv1_2
    assert options[0]["trust_env"] is False and options[0]["retries"] == 0
    assert options[0]["limits"].max_connections == 1
    assert str(photo) not in "\n".join(output)


def test_console_has_no_injectable_approval_bypass():
    with pytest.raises(TypeError):
        remote._console_real(config(provider), tty=True,
                             read=lambda prompt: "yes", picker=lambda: "anything")


def test_even_explicit_base_permit_does_not_add_real_wire(photo):
    with remote._FaceRemoteSession(photo, config=config(provider),
            declarations=declarations()) as session:
        execution = provider._VisionAdapter.authorize(session._adapter,
            session._photos, session._context, processing_approved=True, transfer_approved=True)
        result = session._adapter.execute(execution)
        assert result.error_code == "REMOTE_NOT_AUTHORIZED" and not result.remote_api_called


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_wire_log_factory_and_buffers_restored_after_interrupt(photo, monkeypatch, error):
    before = logging.getLogRecordFactory()
    session, calls = signed_fake(photo, monkeypatch,
        lambda req: (_ for _ in ()).throw(error()))
    buffers = list(session._photos._buffers)
    with session, pytest.raises(error):
        session.execute()
    assert logging.getLogRecordFactory() is before
    assert all(not b for b in buffers) and len(calls) == 1
