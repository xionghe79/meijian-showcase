"""Synthetic files, virtual terminals and fake HTTP; never live credentials/network."""

import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from importlib import import_module, util
import io
import json
import logging
import os
import socket
import ssl
import sys
from threading import Event

import httpx
import pytest
from PIL import Image

from meijian_v2 import vision_provider as provider
from meijian_v2.media import load_photos
from meijian_v2.vision_contract import AnalysisRequest
from test_face_pilot import cartoon, declarations
from test_vision_provider import config, envelope


def remote():
    assert util.find_spec("meijian_v2.face_observation_remote") is not None, "02F entry missing"
    return import_module("meijian_v2.face_observation_remote")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("02F tests cannot read live config or access network")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "SYNTHETIC-PRIVATE.png"
    path.write_bytes(cartoon())
    return path


@pytest.fixture
def draft():
    return {code: dict(visibility="partial", description="可见局部轮廓，需人工核对",
        uncertainty="测试回复不能证明真实视觉效果", additional_view="unknown")
        for code in ("B04", "B07", "B08", "C08")}


def terminal(module, monkeypatch, photo, draft, *, answers=None, confirm=True, show=False,
             change=None, handler=None, real_wire=None):
    """Patch IO/wire boundaries, never add a production approval callback."""
    cfg = config(provider, model_id="DeepSeek-V4.1-Flash")
    calls, options, sessions, output, reads = [], [], [], [], []
    now = [0.0]
    monkeypatch.setattr(module.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(module.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(module, "load_local_config", lambda: reads.append("config") or cfg)
    monkeypatch.setattr(module, "_pick_photo", lambda: photo)
    original = module._ObservationRemoteSession
    class ObservedSession(original):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw, clock=lambda: now[0])
            sessions.append(self)
        def execute(self):
            result = super().execute()
            self._last_result = result
            return result
    monkeypatch.setattr(module, "_ObservationRemoteSession", ObservedSession)
    def wire(req):
        calls.append(req)
        return handler(req, sessions[0], now) if handler else envelope(draft)
    def factory(**kwargs):
        options.append(kwargs)
        return real_wire(kwargs) if real_wire else httpx.MockTransport(wire)
    monkeypatch.setattr(httpx, "HTTPTransport", factory)
    pending = iter(answers if answers is not None else ["1", "I AGREE", "front", "unknown"])
    def read(prompt):
        if "OBSERVATION CONFIRM" in prompt:
            if change:
                change(sessions[0], now)
            phrase = prompt.split("【", 1)[1].split("】", 1)[0]
            assert len(phrase.removeprefix("OBSERVATION CONFIRM ")) == 32
            return phrase if confirm else "wrong"
        if "SHOW DRAFT" in prompt:
            assert len(calls) == 1
            return "SHOW DRAFT" if show else ""
        return next(pending)
    monkeypatch.setattr(module, "input", read, raising=False)
    monkeypatch.setattr(module, "print", lambda *a, **kw: output.append(" ".join(str(x) for x in a)), raising=False)
    code = module.main(["--send-real", "--load-local-config"])
    return code, calls, options, sessions, output, reads


@pytest.mark.parametrize("args,tty", [([], True), (["--send-real"], True),
    (["--load-local-config"], True), (["--send-real", "--load-local-config"], False),
    (["--send-real", "--load-local-config", "--yes=SYNTHETIC-SECRET"], True)])
def test_cli_guards_precede_all_config_photo_and_network_io(monkeypatch, capsys, args, tty):
    module = remote()
    def forbidden(*a, **kw):
        pytest.fail("no IO on disabled/noninteractive/invalid command")
    monkeypatch.setattr(module.sys.stdin, "isatty", lambda: tty)
    monkeypatch.setattr(module.sys.stdout, "isatty", lambda: tty)
    monkeypatch.setattr(module, "load_local_config", forbidden)
    monkeypatch.setattr(module, "_pick_photo", forbidden)
    if any(arg.startswith("--yes") for arg in args):
        with pytest.raises(SystemExit) as caught:
            module.main(args)
        assert caught.value.code == 2
    else:
        assert module.main(args) == 2
    output = capsys.readouterr()
    assert "SYNTHETIC-SECRET" not in output.out + output.err


@pytest.mark.parametrize("kind", ["source", "attestation", "declaration", "no_selection", "bad_file"])
def test_early_cancel_or_bad_photo_never_reads_key(monkeypatch, photo, draft, kind):
    module = remote()
    answers = {"source": ["no"], "attestation": ["1", "no"],
        "declaration": ["1", "I AGREE", "SYNTHETIC-SECRET", "unknown"]}.get(kind)
    selected = None if kind == "no_selection" else photo
    if kind == "bad_file":
        photo.write_bytes(b"SYNTHETIC-SECRET-bad-image")
    result = terminal(module, monkeypatch, selected, draft, answers=answers)
    code, calls, options, sessions, output, reads = result
    assert code != 0 and calls == options == reads == []
    assert "SYNTHETIC-SECRET" not in "\n".join(output)


def test_complete_flow_keeps_wire_parameters_and_default_text_private(monkeypatch, photo, draft):
    module = remote()
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft)
    assert code == 0 and len(calls) == len(options) == len(reads) == 1
    opts = options[0]
    assert opts["verify"].verify_mode == ssl.CERT_REQUIRED and opts["verify"].check_hostname
    assert opts["verify"].minimum_version >= ssl.TLSVersion.TLSv1_2
    assert opts["trust_env"] is False and opts["retries"] == 0
    body = json.loads(calls[0].content)
    assert body["model"] == "DeepSeek-V4.1-Flash" and body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == provider.MAX_OUTPUT_TOKENS
    url = body["messages"][1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]).startswith(b"\x89PNG")
    text = "\n".join(output)
    assert "真实调用：1" in text and "仅 Mock" not in text and "未审阅" in text
    assert "可见局部轮廓" not in text and str(photo) not in text
    assert not sessions[0]._photos.is_open
    assert sessions[0]._adapter.execute(sessions[0]._execution).error_code == "EXECUTION_USED"


@pytest.mark.parametrize("change", ["phrase", "expire", "tty", "config", "bytes", "request",
    "photo_object", "context", "prompt", "purpose", "instructions", "b04_rules"])
def test_final_confirmation_is_bound_to_original_disclosure(monkeypatch, photo, draft, change):
    module = remote()
    replacements = []
    def mutate(session, now):
        if change == "expire":
            now[0] = 121.0
        elif change == "tty":
            monkeypatch.setattr(module.sys.stdin, "isatty", lambda: False)
        elif change == "config":
            session._adapter.config = replace(session._adapter.config, model_id="changed")
        elif change == "bytes":
            session._photos._buffers[0][0] ^= 1
        elif change == "request":
            session._context.request.photos[0].declared_mirror = "mirrored"
        elif change == "photo_object":
            replacement = load_photos([cartoon()])
            replacements.append(replacement)
            session._photos = replacement
        elif change == "context":
            session._context = session._adapter.create_context(session._photos, session._context.request)
        elif change == "prompt":
            monkeypatch.setattr(module, "PROMPT_VERSION", "changed.prompt")
        elif change == "purpose":
            previous = module._ObservationRemoteAdapter.confirmation
            monkeypatch.setattr(module._ObservationRemoteAdapter, "confirmation",
                lambda *a: replace(previous(*a), purpose="changed-purpose"))
        elif change == "instructions":
            monkeypatch.setattr(module, "observation_instructions", lambda ctx: ("changed", "changed"))
        elif change == "b04_rules":
            monkeypatch.setattr(module, "REGION_CALIBRATION", module.REGION_CALIBRATION + "changed B04 rule")
    try:
        code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft,
            confirm=change != "phrase", change=mutate)
        assert code != 0 and calls == options == []
        assert sessions[0]._execution is None
    finally:
        for photos in replacements:
            photos.close()


def test_preparation_session_and_explicit_base_permit_have_no_real_transport(monkeypatch, photo):
    module = remote()
    request = AnalysisRequest(schema_version="meijian.vision.v1",
        requested_regions=["B04", "B07", "B08", "C08"],
        photos=[dict(photo_id="P01", declared_view="unknown", declared_mirror="unknown")],
        declarations=declarations())
    with load_photos([cartoon()]) as photos:
        with module._ObservationRemoteSession(photos, config=config(provider), request=request) as session:
            with pytest.raises(provider.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
                session._adapter.authorize(photos, session._context, processing_approved=True, transfer_approved=True)
            with pytest.raises(provider.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
                session.execute()
            execution = provider._VisionAdapter.authorize(session._adapter, photos, session._context,
                processing_approved=True, transfer_approved=True)
            result = session._adapter.execute(execution)
            assert result.error_code == "REMOTE_NOT_AUTHORIZED" and not result.remote_api_called


@pytest.mark.parametrize("kind,expected,phase", [
    ("http", "PROVIDER_ERROR", None), ("timeout", "PROVIDER_TIMEOUT", None),
    ("oversize", "RESPONSE_TOO_LARGE", None), ("outer_json", "MODEL_OUTPUT_INVALID", "http_response_json"),
    ("inner_json", "MODEL_OUTPUT_INVALID", "assistant_content_json"),
    ("duplicate_key", "MODEL_OUTPUT_INVALID", "assistant_content_json"),
    ("truncated", "RESPONSE_TRUNCATED", "finish_reason"),
    ("missing", "MODEL_OUTPUT_INVALID", "candidate_graph"),
    ("extra", "MODEL_OUTPUT_INVALID", "candidate_graph"),
    ("type", "MODEL_OUTPUT_INVALID", "candidate_graph"),
    ("contradiction", "MODEL_OUTPUT_INVALID", "candidate_graph")])
def test_bad_responses_are_fixed_redacted_failures_without_retry(monkeypatch, photo, draft, kind, expected, phase):
    module = remote()
    def wire(req, session, now):
        if kind == "http":
            return httpx.Response(503, content=b"SYNTHETIC-SECRET")
        if kind == "timeout":
            raise httpx.ReadTimeout("SYNTHETIC-SECRET")
        if kind == "oversize":
            return httpx.Response(200, headers={"content-length": str(provider.MAX_RESPONSE_BYTES + 1)}, content=b"")
        if kind == "outer_json":
            return httpx.Response(200, content=b"SYNTHETIC-SECRET")
        if kind in {"inner_json", "duplicate_key"}:
            text = "SYNTHETIC-SECRET" if kind == "inner_json" else '{"B04":1,"B04":2}'
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": text}}]})
        if kind == "truncated":
            return envelope(draft, finish="length")
        value = deepcopy(draft)
        if kind == "missing":
            del value["C08"]
        elif kind == "extra":
            value["SYNTHETIC-SECRET"] = "SYNTHETIC-SECRET"
        elif kind == "type":
            value["B04"]["additional_view"] = True
        else:
            value["B04"]["visibility"] = "not_visible"
        return envelope(value)
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft, handler=wire)
    assert code == 2 and len(calls) == 1
    result = sessions[0]._last_result
    assert result.error_code == expected and result.failure_phase == phase and result.draft is None
    assert result.remote_api_called and "SYNTHETIC-SECRET" not in repr(result) + "\n".join(output)
    assert sessions[0]._adapter.execute(sessions[0]._execution).error_code == "EXECUTION_USED"


@pytest.mark.parametrize("action,expected", [("cancel", "EXECUTION_CANCELLED"),
    ("revoke", "AUTHORIZATION_REVOKED"), ("timeout", "PROVIDER_TIMEOUT")])
def test_late_invalid_response_cannot_override_lifecycle(monkeypatch, photo, draft, action, expected):
    module = remote()
    def wire(req, session, now):
        if action == "timeout":
            now[0] = 31.0
        else:
            getattr(session, action)()
        return envelope({})
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft, handler=wire)
    result = sessions[0]._last_result
    assert code == 2 and len(calls) == 1 and result.error_code == expected
    assert result.draft is None and result.failure_phase is None and not sessions[0]._photos.is_open


def test_concurrent_execute_cannot_send_twice(monkeypatch, photo, draft):
    module = remote()
    entered, release = Event(), Event()
    holder = []
    def wire(req, session, now):
        holder.append(session)
        entered.set()
        assert release.wait(5)
        return envelope(draft)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(terminal, module, monkeypatch, photo, draft, handler=wire)
        assert entered.wait(5)
        try:
            with pytest.raises(provider.ProviderError, match="EXECUTION_USED"):
                holder[0].execute()
        finally:
            release.set()
        code, calls, options, sessions, output, reads = future.result(5)
    assert code == 0 and len(calls) == 1


def test_show_draft_needs_separate_consent_and_uses_same_response(monkeypatch, photo, draft):
    module = remote()
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft, show=True)
    text = "\n".join(output)
    assert code == 0 and len(calls) == 1
    assert "可见局部轮廓，需人工核对" in text and "测试回复不能证明真实视觉效果" in text
    assert "未经审核" in text and "医学结论" in text


def test_c08_chinese_length_and_punctuation_are_not_encoding():
    module = remote()
    hidden = ("synthetic-only-key", "synthetic-photo.png")
    for length in (31, 32, 128, 512):
        for sentence in ("下巴和颏部轮廓清楚可见", "下巴和颏部轮廓清楚可见，需结合角度观察。"):
            text = (sentence * 52)[:length]
            assert module._screen_text(text, hidden) == text


@pytest.mark.parametrize("text", ["下巴/颏部轮廓清楚可见", "鼻头/鼻翼部分可见",
    "侧面观察下巴/颏部，无法判断左右对称"])
def test_c08_anatomical_slashes_are_not_absolute_paths(text):
    assert remote()._screen_text(text, ("synthetic-key", "synthetic.png")) == text


def test_c08_anatomical_slashes_do_not_exempt_paths():
    values = [r"C:\Users\person\face.jpg", "/home/person/face.png", "路径为/secret.png",
        r"C:\用户\私密\照片.jpg", "/用户/私密/照片.png", "路径为/私密照片",
        "/下巴/颏部", "/私密/下巴/颏部", "下巴/颏部.png", "下巴/颏部照片.jpg",
        "路径为下巴/颏部", "目录为下巴/颏部", "文件名为下巴/颏部",
        "下巴/颏部/照片", "下巴/颏部\\照片", "下巴/颏部，其他/位置不明"]
    for value in values:
        assert remote()._screen_text(value, ()).startswith("[已隐藏"), value


@pytest.mark.parametrize("show", [False, True])
def test_c08_chinese_display_requires_show_draft_with_bound_v3(monkeypatch, photo, draft, show):
    module = remote()
    description = "侧面观察下巴/颏部，无法判断左右对称"
    uncertainty = "合成中文显示验证，不能代替真人视觉效果"
    draft["C08"].update(visibility="clear", description=description, uncertainty=uncertainty)
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft, show=show)
    assert code == 0 and len(calls) == 1
    displayed = "\n".join(output)
    assert (description in displayed) is show and (uncertainty in displayed) is show
    if not show:
        assert "可见局部轮廓" not in displayed and "测试回复不能证明" not in displayed
    version = "meijian.observation.remote.prompt.v3"
    session = sessions[0]
    assert session._context.provenance.prompt_version == version
    assert session._execution._context.provenance.prompt_version == version
    assert session._last_result.draft.prompt_version == version
    assert "Prompt：" + version in displayed
    body = json.loads(calls[0].content)
    assert "只有照片中可辨认的物体实际覆盖B04目标外表面时，才描述为物理遮挡" in body["messages"][0]["content"]


def test_c08_screen_guards_keep_encoding_credentials_and_paths_hidden(photo):
    module = remote()
    with Image.new("RGB", (1, 1), "black") as image, io.BytesIO() as stream:
        image.save(stream, format="PNG")
        encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    chunks = [encoded[i:i + 24] for i in range(0, len(encoded), 24)]
    key = config(provider).api_key.get_secret_value()
    values = [encoded, " ".join(chunks), ".".join(chunks), ",".join(chunks),
        key, ".".join(key), str(photo), photo.name, "Bearer synthetic-token",
        "https://example.invalid/face", "路径为/secret.png", "/下巴/颏部",
        "下巴/颏部，" + key, "下巴/颏部，Bearer synthetic-token",
        "下巴/颏部，" + encoded, "下巴/颏部，" + " ".join(chunks)]
    for value in values:
        assert module._screen_text(value, (key, str(photo), photo.name)).startswith("[已隐藏")
    assert module._screen_text("下巴/颏部轮廓清楚可见", ("下巴颏部",)).startswith("[已隐藏")


@pytest.mark.parametrize("invalid", ["\x1b[31m", "\ud800", "\u202e"])
def test_c08_illegal_unicode_cannot_reach_display(monkeypatch, photo, draft, invalid):
    module = remote()
    draft["C08"]["description"] = "SYNTHETIC-REJECTED-C08" + invalid
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft)
    assert code == 2 and len(calls) == 1
    assert sessions[0]._last_result.error_code == "MODEL_OUTPUT_INVALID"
    assert sessions[0]._last_result.draft is None
    assert "SYNTHETIC-REJECTED-C08" not in "\n".join(output)


@pytest.mark.parametrize("visibility", ["not_visible", "unable_to_assess"])
@pytest.mark.parametrize("description", ["", "SYNTHETIC-REJECTED-C08"])
def test_c08_unassessable_requires_empty_description(monkeypatch, photo, draft, visibility, description):
    module = remote()
    draft["C08"].update(visibility=visibility, description=description)
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft)
    assert len(calls) == 1
    result = sessions[0]._last_result
    if description:
        assert code == 2 and result.error_code == "MODEL_OUTPUT_INVALID" and result.draft is None
    else:
        assert code == 0 and result.draft.regions[-1].description == ""
    assert "SYNTHETIC-REJECTED-C08" not in "\n".join(output)


@pytest.mark.parametrize("kind", ["key", "path", "filename", "base64", "authorization", "fullwidth_key"])
def test_opt_in_text_cannot_echo_known_secrets_paths_or_encoded_data(monkeypatch, photo, draft, kind):
    module = remote()
    key = config(provider).api_key.get_secret_value()
    text = {"key": key, "path": str(photo), "filename": photo.name,
        "base64": "data:image/png;base64," + "QUJD" * 40,
        "authorization": "Authorization: Bearer SYNTHETIC-SECRET",
        "fullwidth_key": "".join(chr(ord(c) + 0xFEE0) for c in key)}[kind]
    draft["B04"]["description"] = text
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft, show=True)
    exposed = "\n".join(output)
    assert code == 0 and len(calls) == 1
    assert text not in exposed and key not in exposed and "QUJDQUJD" not in exposed
    assert "已隐藏" in exposed


@pytest.mark.parametrize("kind", ["spaced_png", "dotted_png", "comma_png", "adjacent_posix", "forward_unc",
    "han_root", "punctuated_key"])
def test_show_draft_hides_reconstructable_spaced_image_and_absolute_paths(monkeypatch, photo, draft, kind):
    module = remote()
    with Image.new("RGB", (1, 1), "black") as image, io.BytesIO() as stream:
        image.save(stream, format="PNG")
        encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    chunks = [encoded[i:i + 24] for i in range(0, len(encoded), 24)]
    attacks = {"spaced_png": " ".join(chunks), "dotted_png": ".".join(chunks), "comma_png": ",".join(chunks),
        "adjacent_posix": "location=/home/person/face.png", "forward_unc": "//server/private/face.png",
        "han_root": "路径为/secret.png", "punctuated_key": ".".join(config(provider).api_key.get_secret_value())}
    value = attacks[kind]
    draft["B04"]["description"] = value
    code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft, show=True)
    exposed = "\n".join(output)
    assert code == 0 and len(calls) == 1
    assert value not in exposed and encoded[:24] not in exposed
    assert "已隐藏" in exposed


def test_default_debug_repr_and_execution_do_not_write_or_echo_secrets(monkeypatch, photo, draft, caplog):
    module = remote()
    marker = "SYNTHETIC-SECRET-REPLY"
    draft["B04"]["description"] = marker
    active = [False]
    writes = []
    def audit(event, args):
        if active[0] and event == "open":
            mode, flags = args[1], args[2]
            if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                    isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
                writes.append(True)
                raise AssertionError("unexpected disk write")
    sys.addaudithook(audit)
    caplog.set_level(logging.DEBUG)
    try:
        active[0] = True
        code, calls, options, sessions, output, reads = terminal(module, monkeypatch, photo, draft)
    finally:
        active[0] = False
    assert code == 0 and not writes
    text = repr(sessions[0]) + repr(sessions[0]._last_result) + "\n".join(output) + caplog.text
    for forbidden in (marker, str(photo), "data:image", config(provider).api_key.get_secret_value()):
        assert forbidden not in text


def test_no_library_io_callback_bypasses_terminal_authority():
    module = remote()
    with pytest.raises(TypeError):
        module._console_real(read=lambda p: "yes", tty=True, picker=lambda: "anything")
