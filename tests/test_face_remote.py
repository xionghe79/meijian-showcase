"""Only synthetic PNG/JPEG and fake transport; never read actual .env/photos."""

from dataclasses import replace
from importlib import import_module
import json
import pickle
import socket
from threading import Barrier, Event
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from test_face_pilot import cartoon, candidate, declarations
from test_vision_provider import config, envelope


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No real network or config reads in face remote tests")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("meijian_v2.face_remote.load_local_config", forbidden)


@pytest.fixture
def remote():
    return import_module("meijian_v2.face_remote")


@pytest.fixture
def picture(tmp_path):
    p = tmp_path / "SENSITIVE-SELECTED-PHOTO.png"
    p.write_bytes(cartoon())
    return p


def setup(remote, picture, draft, monkeypatch, *, handler=None, clock=None):
    # Explicit offline double for shared execution tests. Production sessions no
    # longer expose approval; real terminal authority is tested separately below.
    provider = import_module("meijian_v2.vision_provider")
    class MockSession(remote._FaceRemoteSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._phrase = "MOCK CONFIRM " + remote.secrets.token_hex(8)
            self._deadline = self._clock() + provider.AUTHORIZATION_TTL_SECONDS
            self._adapter._remote = True

        @property
        def confirmation_phrase(self):
            return self._phrase

        def confirm(self, reply):
            with self._lock:
                provider._require(not self._closed, "EXECUTION_CANCELLED")
                provider._require(not self._confirmed, "AUTHORIZATION_ALREADY_ISSUED")
                provider._require(self._clock() < self._deadline, "AUTHORIZATION_EXPIRED")
                provider._require(reply == self._phrase, "REMOTE_NOT_AUTHORIZED")
                provider._require(self._adapter.config.version == self.preview.config_version,
                                  "CONFIG_CHANGED")
                self._execution = provider._VisionAdapter.authorize(self._adapter,
                    self._photos, self._context, processing_approved=True, transfer_approved=True)
                self._confirmed = True

    calls = []
    def wire(request):
        calls.append(request)
        return handler(request) if handler else envelope(candidate(draft))
    monkeypatch.setattr(remote._FaceRemoteAdapter, "_new_transport",
                        lambda self, tls: httpx.MockTransport(wire))
    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(wire))
    cfg = config(import_module("meijian_v2.vision_provider"),
                 model_id="DeepSeek-V4.1-Flash")
    options = {} if clock is None else {"clock": clock}
    session = MockSession(picture, config=cfg,
        declarations=declarations(), **options)
    return session, calls


def console(remote, monkeypatch, cfg, *, picker, read, write):
    # Simulate the native IO boundary; there are no injectable production callbacks.
    monkeypatch.setattr(remote.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(remote.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(remote, "_pick_photo", picker)
    monkeypatch.setattr(remote, "input", read, raising=False)
    monkeypatch.setattr(remote, "print", write, raising=False)
    return remote._console_real(cfg)


def test_default_cli_is_disabled_before_config_or_file(remote, monkeypatch, capsys):
    assert remote.main([]) == 2
    assert remote.main(["--send-real"]) == 2
    assert remote.main(["--load-local-config"]) == 2
    assert "FACE_REAL_DISABLED" in capsys.readouterr().out


def test_non_tty_rejected_even_with_both_flags_without_config(remote, capsys):
    assert remote.main(["--send-real", "--load-local-config"]) == 2
    assert "FACE_TTY_REQUIRED" in capsys.readouterr().out


def test_no_arbitrary_path_or_yes_cli_argument(remote):
    with pytest.raises(SystemExit) as caught:
        remote.main(["--send-real", "--load-local-config", "--photo", "SENSITIVE.png"])
    assert caught.value.code == 2
    with pytest.raises(SystemExit):
        remote.main(["--send-real", "--load-local-config", "--yes"])


def test_confirm_and_execute_uses_one_real_marked_fake_call(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    with session:
        preview = session.preview
        assert preview.purpose == "single_authorized_face_photo_experiment"
        assert preview.photo_count == 1
        assert preview.model_id == "DeepSeek-V4.1-Flash"
        assert "policy unverified" in preview.fee_notice
        assert session.photo_details["photo_id"] == "P01"
        with pytest.raises(remote.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            session.execute()
        assert not calls
        session.confirm(session.confirmation_phrase)
        assert session._execution.confirmation == session.preview
        report = session.execute()
    assert len(calls) == 1
    assert report.remote_api_called is True
    assert report.data_kind == "remote_face_pilot"
    assert report.error_code is None and report.status == "partial"
    assert "本次真实调用：1" in remote.format_summary(report)
    assert "单次真实实验" in remote.format_summary(report)
    assert "仅Mock" not in remote.format_summary(report)
    assert not session._photos.is_open
    wire = json.loads(calls[0].content)
    assert wire["model"] == "DeepSeek-V4.1-Flash"
    assert wire["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert len(calls[0].content) < 16 * 1024 * 1024


@pytest.mark.parametrize("action,expected", [
    ("wrong_phrase", "REMOTE_NOT_AUTHORIZED"),
    ("expired", "AUTHORIZATION_EXPIRED"),
    ("cancel", "EXECUTION_CANCELLED"),
    ("config_change", "CONFIG_CHANGED"),
])
def test_pre_send_gate_blocks_without_call(remote, picture, draft, monkeypatch, action, expected):
    clock = [0.0]
    session, calls = setup(remote, picture, draft, monkeypatch, clock=lambda:clock[0])
    with session:
        if action == "wrong_phrase":
            with pytest.raises(remote.ProviderError, match=expected):
                session.confirm("YES")
        elif action == "expired":
            clock[0] = 121
            with pytest.raises(remote.ProviderError, match=expected):
                session.confirm(session.confirmation_phrase)
        elif action == "cancel":
            session.cancel()
            with pytest.raises(remote.ProviderError, match=expected):
                session.confirm(session.confirmation_phrase)
        else:
            session._adapter.config = replace(session._adapter.config, model_id="changed")
            with pytest.raises(remote.ProviderError, match=expected):
                session.confirm(session.confirmation_phrase)
    assert not calls


def test_one_shot_and_no_repeat_after_failure(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch,
        handler=lambda req: httpx.Response(500, text="PRIVATE-RAW-RESPONSE"))
    with session:
        session.confirm(session.confirmation_phrase)
        with pytest.raises(remote.ProviderError, match="AUTHORIZATION_ALREADY_ISSUED"):
            session.confirm(session.confirmation_phrase)
        report = session.execute()
        assert report.error_code == "PROVIDER_ERROR"
        assert report.remote_api_called
        assert "PRIVATE-RAW" not in remote.format_summary(report)
        with pytest.raises(remote.ProviderError, match="EXECUTION_CANCELLED"):
            session.execute()
    assert len(calls) == 1


def test_concurrent_confirm_only_issues_once(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    barrier = Barrier(2)
    def approve():
        barrier.wait()
        try:
            session.confirm(session.confirmation_phrase)
            return "issued"
        except remote.ProviderError as e:
            return str(e)
    with session, ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _:approve(),range(2))) == [
            "AUTHORIZATION_ALREADY_ISSUED", "issued"
        ]
        report = session.execute()
        assert report.error_code is None
    assert len(calls) == 1


def test_late_cancel_discards_real_marked_fake_result(remote, picture, draft, monkeypatch):
    entered, release = Event(), Event()
    def handler(req):
        entered.set()
        assert release.wait(5)
        return envelope(candidate(draft))
    session, calls = setup(remote, picture, draft, monkeypatch, handler=handler)
    with session, ThreadPoolExecutor(max_workers=1) as pool:
        session.confirm(session.confirmation_phrase)
        future = pool.submit(session.execute)
        assert entered.wait(5)
        try:
            session.cancel()
        finally:
            release.set()
        report = future.result(timeout=5)
        assert report.error_code == "EXECUTION_CANCELLED"
        assert report.regions["B08"]["observations"] == []
    assert len(calls) == 1


def test_invalid_model_json_rejected_and_no_raw_leak(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch, handler=lambda req:
        httpx.Response(200, json={"choices":[{"finish_reason":"stop",
            "message":{"role":"assistant","content":'{"private":"SENSITIVE-MODEL-RAW"}'}}]}))
    with session:
        session.confirm(session.confirmation_phrase)
        report = session.execute()
    assert report.error_code == "MODEL_OUTPUT_INVALID"
    assert report.remote_api_called
    safe = remote.format_summary(report) + repr(report) + repr(session)
    for forbidden in (str(picture), picture.name, "SENSITIVE-MODEL-RAW",
                      "data:image", "PRIVATE-KEY", "base64"):
        assert forbidden not in safe
    assert len(calls) == 1


def test_reject_without_declarations_does_not_read_file(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    session.close()
    with pytest.raises(remote.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
        remote._FaceRemoteSession(picture, config=session._adapter.config,
            declarations=declarations(transfer_consent=False))
    assert len(calls) == 0


def test_reject_symlink_path_and_nonimage(remote, picture, draft, monkeypatch, tmp_path):
    session, calls = setup(remote, picture, draft, monkeypatch)
    session.close()
    wrong = tmp_path / "SENSITIVE-SELECTED-PHOTO.txt"
    wrong.write_text("not an image", encoding="utf-8")
    with pytest.raises(remote.PilotError, match="PHOTO_READ_FAILED"):
        remote._FaceRemoteSession(wrong, config=session._adapter.config,
            declarations=declarations())
    assert not calls


def test_public_metadata_and_repr_do_not_leak_path(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    with session:
        assert str(picture) not in repr(session)
        assert str(picture) not in repr(session.preview)
        assert str(picture) not in repr(session.photo_details)
        with pytest.raises(TypeError):
            pickle.dumps(session)
    assert not calls


@pytest.mark.parametrize("phase", ["create_context","confirmation"])
@pytest.mark.parametrize("exc", [KeyboardInterrupt,SystemExit,ValueError])
def test_constructor_interrupt_cleans_photo(remote, picture, draft, monkeypatch, phase, exc):
    session, calls = setup(remote, picture, draft, monkeypatch)
    session.close()
    from meijian_v2.media import load_photos
    batch = load_photos([cartoon()])
    buffers = list(batch._buffers)
    monkeypatch.setattr(remote,"load_selected_photo",lambda *a,**k:batch)
    monkeypatch.setattr(remote._FaceRemoteAdapter,phase,lambda *a,**k:(_ for _ in ()).throw(exc("SYNTHETIC")))
    try:
        with pytest.raises(exc):
            remote._FaceRemoteSession(picture, config=session._adapter.config,
                declarations=declarations())
        assert not batch.is_open and not batch._buffers
        assert all(not x for x in buffers)
    finally:
        batch.close()
    assert not calls


def test_tty_console_rejects_absent_attestation_without_picker(remote, picture, draft, monkeypatch):
    cfg = config(import_module("meijian_v2.vision_provider"), model_id="DeepSeek-V4.1-Flash")
    seen = []
    result = console(remote, monkeypatch, cfg, picker=lambda:pytest.fail("picker not allowed"),
        read=lambda prompt:"2" if "照片来源" in prompt else "NO",
        write=seen.append)
    assert result == 1 and "EXECUTION_CANCELLED" in seen


def test_tty_console_exact_confirmation_runs_once(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    cfg = session._adapter.config
    session.close()
    monkeypatch.setattr(remote.secrets,"token_hex", lambda n:"abc123def456abcd")
    prompts = []
    replies = iter(("2","I AGREE","front","unknown","FACE CONFIRM abc123def456abcd"))
    printed = []
    result = console(remote, monkeypatch, cfg, picker=lambda:picture,
        read=lambda prompt: prompts.append(prompt) or next(replies),
        write=printed.append)
    assert result == 0
    assert len(calls) == 1
    text = "\n".join(printed)
    assert "本次真实调用：1" in text
    assert "DeepSeek-V4.1-Flash" in text
    assert str(picture) not in text and picture.name not in text
    assert "SENSITIVE-METADATA" not in text
    assert "留存政策未核实" in text


def test_tty_console_bad_final_confirmation_does_not_send(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    cfg = session._adapter.config
    session.close()
    replies = iter(("1","I AGREE","front","unknown","WRONG"))
    seen = []
    result = console(remote, monkeypatch, cfg, picker=lambda:picture,
        read=lambda prompt:next(replies), write=seen.append)
    assert result == 1
    assert not calls and "EXECUTION_CANCELLED" in seen


def test_cancel_after_confirm_blocks_wire(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    with session:
        session.confirm(session.confirmation_phrase)
        session.cancel()
        with pytest.raises(remote.ProviderError, match="EXECUTION_CANCELLED"):
            session.execute()
    assert not calls and not session._photos.is_open


def test_photo_bytes_changed_after_confirmation_zero_wire(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    with session:
        session.confirm(session.confirmation_phrase)
        session._photos._buffers[0][0] ^= 1
        report = session.execute()
        assert report.error_code == "PHOTO_SET_INVALID"
        assert not report.remote_api_called
    assert not calls


def test_model_changes_after_confirmation_zero_wire(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    with session:
        session.confirm(session.confirmation_phrase)
        session._adapter.config = replace(session._adapter.config, model_id="another-explicit-model")
        report = session.execute()
        assert report.error_code == "CONFIG_CHANGED"
        assert not report.remote_api_called
    assert not calls


def test_request_body_limit_prevents_wire(remote, picture, draft, monkeypatch):
    import meijian_v2.vision_provider as provider
    monkeypatch.setattr(provider, "MAX_REQUEST_BYTES", 1024)
    session, calls = setup(remote, picture, draft, monkeypatch)
    with session:
        session.confirm(session.confirmation_phrase)
        report = session.execute()
        assert report.error_code == "REQUEST_TOO_LARGE"
        assert not report.remote_api_called
    assert not calls


def test_new_explicit_session_requires_new_confirmation(remote, picture, draft, monkeypatch):
    first, calls1 = setup(remote, picture, draft, monkeypatch)
    with first:
        first.confirm(first.confirmation_phrase)
        assert first.execute().error_code is None
    second, calls2 = setup(remote, picture, draft, monkeypatch)
    with second:
        assert second.preview.photo_set_id != first.preview.photo_set_id
        with pytest.raises(remote.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            second.execute()
        assert not calls2
        second.confirm(second.confirmation_phrase)
        assert second.execute().error_code is None
    assert len(calls1) == len(calls2) == 1


def test_redirect_is_not_followed_and_not_retried(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch,
        handler=lambda request: httpx.Response(302, headers={"Location":"https://elsewhere.invalid"}))
    with session:
        session.confirm(session.confirmation_phrase)
        report = session.execute()
        assert report.error_code == "PROVIDER_ERROR"
        assert report.remote_api_called
    assert len(calls) == 1


@pytest.mark.parametrize("phase", [
    "http_response_json",
    "api_envelope",
    "finish_reason",
    "assistant_message",
    "assistant_content_json",
    "candidate_contract",
    "candidate_graph",
])
def test_model_invalid_response_has_redacted_failure_phase(remote, picture, draft, monkeypatch, phase):
    """No raw reply/body/path is retained even when the model response is invalid."""
    import copy
    legitimate = copy.deepcopy(candidate(draft))
    if phase == "candidate_graph":
        legitimate["regions"]["B08"]["observation_ids"] = ["not_in_observations"]
    if phase == "http_response_json":
        handler = lambda req: httpx.Response(200, content=b"private-not-json", headers={
            "Content-Type":"application/json"})
    elif phase == "api_envelope":
        handler = lambda req: httpx.Response(200, json={"choices":[]})
    elif phase == "finish_reason":
        handler = lambda req: httpx.Response(200, json={"choices":[{"finish_reason":"unexpected",
            "message":{"role":"assistant","content":"{}"}}]})
    elif phase == "assistant_message":
        handler = lambda req: httpx.Response(200, json={"choices":[{"finish_reason":"stop",
            "message":{"role":"user","content":"private-message"}}]})
    elif phase == "assistant_content_json":
        handler = lambda req: httpx.Response(200, json={"choices":[{"finish_reason":"stop",
            "message":{"role":"assistant","content":"private-not-json"}}]})
    elif phase == "candidate_contract":
        handler = lambda req: envelope({"private":"invalid-face-schema"})
    else:
        handler = lambda req: envelope(legitimate)
    session, calls = setup(remote, picture, draft, monkeypatch, handler=handler)
    with session:
        session.confirm(session.confirmation_phrase)
        report = session.execute()
    assert report.error_code == "MODEL_OUTPUT_INVALID"
    assert report.failure_phase == phase
    assert report.remote_api_called and len(calls) == 1
    safe = remote.format_summary(report) + repr(report)
    assert f"安全诊断阶段：{phase}" in safe
    assert "private-" not in safe
    assert str(picture) not in safe
    assert not session._photos.is_open


def test_successful_candidate_has_no_failure_phase(remote, picture, draft, monkeypatch):
    session, calls = setup(remote, picture, draft, monkeypatch)
    with session:
        session.confirm(session.confirmation_phrase)
        report = session.execute()
    assert report.error_code is None
    assert report.failure_phase is None
    assert "安全诊断阶段" not in remote.format_summary(report)
    assert len(calls) == 1
