"""Exercise the real-send branch with a fake wire only; sockets are forbidden."""

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from importlib import import_module
import io
import json
import logging
import socket
import ssl
from threading import Event

import httpx
import pytest


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("no real network is authorized in development")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def config():
    from meijian_v2.vision_provider import ProviderConfig
    return ProviderConfig(endpoint="https://relay.invalid:8443/custom/chat/completions",
                          api_key="".join(chr(i) for i in range(65, 91)), model_id="synthetic-mock-model")


def good_response():
    from meijian_v2.probe import _mock_geometry_response
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": json.dumps(_mock_geometry_response())}}]})


def fake_wire(monkeypatch, handler=None):
    remote = import_module("meijian_v2.probe_remote")
    calls, options, closed = [], [], []
    class Wire(httpx.BaseTransport):
        def handle_request(self, request):
            calls.append(request)
            return handler(request) if handler else good_response()
        def close(self):
            closed.append(True)
    def factory(**kwargs):
        options.append(kwargs)
        return Wire()
    monkeypatch.setattr(remote.httpx, "HTTPTransport", factory)
    return remote, calls, options, closed


def test_pending_session_cannot_send_or_construct_http_transport(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    with remote.RemoteProbeSession(config()) as session:
        assert session.preview.mode == "remote_pending"
        assert not session.preview.network_allowed
        assert session.preview.remote_api_calls == 0
        with pytest.raises(remote.ProviderError, match="^REMOTE_NOT_AUTHORIZED$"):
            session.execute()
    assert not calls and not options


@pytest.mark.parametrize("reply", ["", "yes", "true", "CONFIRM old-nonce", True, None,
                                 {"processing_approved": True, "transfer_approved": True}])
def test_wrong_confirmation_zero_calls(monkeypatch, reply):
    remote, calls, options, closed = fake_wire(monkeypatch)
    with remote.RemoteProbeSession(config()) as session:
        with pytest.raises(remote.ProviderError, match="^REMOTE_NOT_AUTHORIZED$"):
            session.confirm(reply)
    assert not calls and not options


def test_confirmation_is_specific_to_one_session(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    with remote.RemoteProbeSession(config()) as first, remote.RemoteProbeSession(config()) as second:
        assert first.confirmation_phrase != second.confirmation_phrase
        with pytest.raises(remote.ProviderError, match="^REMOTE_NOT_AUTHORIZED$"):
            second.confirm(first.confirmation_phrase)
    assert not calls and not options


def test_confirmed_session_sends_only_generated_png_once_with_secure_wire_policy(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    from meijian_v2.probe import synthetic_image
    from meijian_v2.media import load_photos
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        assert not options  # HTTP transport is lazy until execute.
        with pytest.raises(remote.ProviderError, match="^AUTHORIZATION_ALREADY_ISSUED$"):
            session.confirm(session.confirmation_phrase)
        result = session.execute()
        assert result.mode == "remote"
        assert result.remote_api_calls == 1
        assert result.mock_transport_calls == 0
        assert result.error_code is None and result.probe_status == "visual_passed"
        assert result.compatibility == "unverified" and result.resolved_model_revision is None
        with pytest.raises(remote.ProviderError, match="^EXECUTION_USED$"):
            session.execute()
        assert not session._photos.is_open
    assert len(calls) == len(options) == len(closed) == 1
    request = calls[0]
    assert request.method == "POST" and str(request.url) == config().endpoint
    body = json.loads(request.content)
    pictures = [part for part in body["messages"][1]["content"] if part["type"] == "image_url"]
    assert len(pictures) == 1
    with load_photos([synthetic_image()]) as generated:
        assert base64.b64decode(pictures[0]["image_url"]["url"].split(",", 1)[1]) == generated.photos[0].read_bytes()
    assert len(request.content) == result.request_bytes <= 16_777_216
    assert request.extensions["timeout"] == {"connect": 30, "read": 30, "write": 30, "pool": 30}
    policy = options[0]
    assert policy["retries"] == 0 and policy["trust_env"] is False
    assert policy["verify"].verify_mode == ssl.CERT_REQUIRED and policy["verify"].check_hostname
    assert policy["verify"].minimum_version >= ssl.TLSVersion.TLSv1_2
    assert policy["limits"].max_connections == 1


@pytest.mark.parametrize("case,code", [("http", "PROVIDER_ERROR"), ("redirect", "PROVIDER_ERROR"),
    ("timeout", "PROVIDER_TIMEOUT"), ("connection", "PROVIDER_ERROR"),
    ("bad_json", "MODEL_OUTPUT_INVALID"), ("medical", "MODEL_OUTPUT_INVALID"),
    ("large", "RESPONSE_TOO_LARGE")])
def test_real_send_failures_are_consumed_redacted_and_not_retried(monkeypatch, caplog, case, code):
    marker = "RAW-PROVIDER-CONTENT-NEVER-EXPOSE"
    def handler(request):
        if case == "timeout":
            raise httpx.ReadTimeout(marker + str(request.headers))
        if case == "connection":
            raise httpx.ConnectError(marker + request.content.decode())
        if case in {"http", "redirect"}:
            return httpx.Response(503 if case == "http" else 307, text=marker,
                headers={"location": "https://unapproved.invalid/charge"})
        if case == "bad_json":
            return httpx.Response(200, text=marker)
        if case == "large":
            return httpx.Response(200, content=b"X" * 524289)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps({"diagnosis": marker})}}]})
    remote, calls, options, closed = fake_wire(monkeypatch, handler)
    caplog.set_level(logging.DEBUG)
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        result = session.execute()
        assert result.error_code == code and result.probe_status == "request_failed"
        assert result.remote_api_calls == 1
        with pytest.raises(remote.ProviderError, match="^EXECUTION_USED$"):
            session.execute()
        with pytest.raises(remote.ProviderError, match="^AUTHORIZATION_ALREADY_ISSUED$"):
            session.confirm(session.confirmation_phrase)
        exposed = repr(session) + json.dumps(asdict(result)) + caplog.text
        assert marker not in exposed and config().api_key.get_secret_value() not in exposed
        assert "data:image" not in exposed
    assert len(calls) == len(closed) == 1


@pytest.mark.parametrize("change,code", [("cancel", "EXECUTION_CANCELLED"),
    ("bytes", "PHOTO_SET_INVALID"), ("config", "CONFIG_CHANGED"),
    ("expiry", "AUTHORIZATION_EXPIRED")])
def test_invalidated_confirmation_zero_wire_calls(monkeypatch, change, code):
    remote, calls, options, closed = fake_wire(monkeypatch)
    clock = [0.0]
    with remote.RemoteProbeSession(config(), clock=lambda: clock[0]) as session:
        session.confirm(session.confirmation_phrase)
        if change == "cancel":
            session.cancel()
        elif change == "bytes":
            session._photos._buffers[0][-1] ^= 1
        elif change == "config":
            session._adapter.config = replace(session._adapter.config, model_id="changed-model")
        else:
            clock[0] = 121.0
        result = session.execute()
        assert result.error_code == code and result.remote_api_calls == 0
    assert not calls and not options


def test_pending_confirmation_expires(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    clock = [0.0]
    with remote.RemoteProbeSession(config(), clock=lambda: clock[0]) as session:
        clock[0] = 121.0
        with pytest.raises(remote.ProviderError, match="^AUTHORIZATION_EXPIRED$"):
            session.confirm(session.confirmation_phrase)
    assert not calls and not options


def test_budget_failure_before_confirmation_never_constructs_wire(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    provider = import_module("meijian_v2.vision_provider")
    monkeypatch.setattr(provider, "MAX_REQUEST_BYTES", 1)
    with pytest.raises(remote.ProviderError, match="^REQUEST_TOO_LARGE$"):
        remote.RemoteProbeSession(config())
    assert not calls and not options


def test_concurrent_execute_and_late_cancel_cannot_duplicate_or_publish_result(monkeypatch):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return good_response()
    remote, calls, options, closed = fake_wire(monkeypatch, handler)
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        with ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(session.execute)
            assert entered.wait(5)
            with pytest.raises(remote.ProviderError, match="^EXECUTION_USED$"):
                session.execute()
            session.cancel()
            release.set()
            result = future.result(5)
        assert result.error_code == "EXECUTION_CANCELLED" and result.probe_status == "request_failed"
        assert result.remote_api_calls == 1
    assert len(calls) == 1


def test_real_session_never_writes_images_or_raw_replies(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    def forbidden(*args, **kwargs):
        pytest.fail("no payload persistence")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        assert session.execute().error_code is None
    assert len(calls) == 1


def test_cli_requires_explicit_config_flag_before_reading_it(monkeypatch, capsys):
    from meijian_v2 import probe
    monkeypatch.setattr(probe, "load_local_config", lambda: pytest.fail("must not load automatically"))
    with pytest.raises(SystemExit) as error:
        probe.main(["--send-real"])
    assert error.value.code == 2


@pytest.mark.parametrize("interactive,reply,expected_calls", [(False, "correct", 0),
    (True, "wrong", 0), (True, "eof", 0), (True, "correct", 1)])
def test_cli_requires_fresh_interactive_confirmation(monkeypatch, capsys, interactive, reply, expected_calls):
    remote, calls, options, closed = fake_wire(monkeypatch)
    from meijian_v2 import probe
    monkeypatch.setattr(probe, "load_local_config", config)
    monkeypatch.setattr(probe.sys.stdin, "isatty", lambda: interactive)
    monkeypatch.setattr(probe.sys.stdout, "isatty", lambda: interactive)
    def answer(prompt):
        if reply == "eof":
            raise EOFError()
        if reply == "correct":
            return prompt.split("【", 1)[1].split("】", 1)[0]
        return "yes"
    monkeypatch.setattr("builtins.input", answer)
    code = probe.main(["--send-real", "--load-local-config"])
    assert code == (0 if expected_calls else 1)
    output = capsys.readouterr()
    assert "https://relay.invalid:8443/custom/chat/completions" in output.out
    assert "可能计费" in output.out and "规划上限：1" in output.out
    assert config().api_key.get_secret_value() not in output.out + output.err
    assert len(calls) == expected_calls


def test_cli_modes_are_mutually_exclusive(capsys):
    from meijian_v2 import probe
    with pytest.raises(SystemExit) as error:
        probe.main(["--mock", "--send-real", "--load-local-config"])
    assert error.value.code == 2


def test_real_sessions_share_the_existing_global_concurrency_cap(monkeypatch):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return good_response()
    remote, calls, options, closed = fake_wire(monkeypatch, handler)
    with remote.RemoteProbeSession(config()) as first, remote.RemoteProbeSession(config()) as second:
        first.confirm(first.confirmation_phrase)
        second.confirm(second.confirmation_phrase)
        with ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(first.execute)
            assert entered.wait(5)
            result = second.execute()
            release.set()
            assert future.result(5).error_code is None
        assert result.error_code == "EXECUTION_BUSY" and result.remote_api_calls == 0
        with pytest.raises(remote.ProviderError, match="^EXECUTION_USED$"):
            second.execute()
    assert len(calls) == len(options) == 1


@pytest.mark.parametrize("field", ["image", "photos", "base64", "payload", "transport"])
def test_remote_session_accepts_no_external_image_or_payload(monkeypatch, field):
    remote, calls, options, closed = fake_wire(monkeypatch)
    with pytest.raises(TypeError):
        remote.RemoteProbeSession(config(), **{field: b"external-input"})
    assert not calls and not options


def test_mutation_before_confirmation_is_rejected(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    with remote.RemoteProbeSession(config()) as session:
        session._photos._buffers[0][-1] ^= 1
        with pytest.raises(remote.ProviderError, match="^PHOTO_SET_INVALID$"):
            session.confirm(session.confirmation_phrase)
    assert not calls and not options


def test_cancel_during_client_preparation_cannot_send(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        original = ssl.create_default_context
        def cancelling(*args, **kwargs):
            session.cancel()
            return original(*args, **kwargs)
        monkeypatch.setattr(ssl, "create_default_context", cancelling)
        result = session.execute()
        assert result.error_code == "EXECUTION_CANCELLED" and result.remote_api_calls == 0
    assert not calls


def test_consumed_real_session_reports_network_closed(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    from meijian_v2.probe import format_summary
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        result = session.execute()
        assert result.network_allowed is False
        assert "本次许可已消费" in format_summary(result)
    assert len(calls) == 1


def test_actual_send_geometry_validation_uses_remote_authorization(monkeypatch):
    remote, calls, options, closed = fake_wire(monkeypatch)
    probe = import_module("meijian_v2.probe")
    original = probe.validate_authorization
    observed = []
    def validate(context, *, remote):
        observed.append((context.remote_api_called, remote))
        return original(context, remote=remote)
    monkeypatch.setattr(probe, "validate_authorization", validate)
    with remote.RemoteProbeSession(config()) as session:
        session.confirm(session.confirmation_phrase)
        assert session.execute().error_code is None
    assert observed == [(True, True)] and len(calls) == 1
