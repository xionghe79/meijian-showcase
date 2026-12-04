"""Offline integration tests: generated PNGs and HTTPX's in-process transport only."""

import base64
import builtins
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import importlib
import io
import json
import logging
from pathlib import Path
import pickle
import random
import socket
import ssl
from threading import Barrier, Event

import httpx
from PIL import Image
import pytest


@pytest.fixture
def api():
    return importlib.import_module("meijian_v2.vision_provider")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("V2-01C must never open a network connection")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


def png(size=(320, 256)):
    with Image.new("RGB", size, (83, 117, 159)) as image, io.BytesIO() as out:
        image.save(out, format="PNG")
        return out.getvalue()


def config(api, **changes):
    values = dict(endpoint="https://relay.invalid:8443/custom/chat/completions",
                  api_key="", model_id="deepseek-flash", protocol="chat_completions",
                  timeout_seconds=30)
    # Synthetic credential, generated at runtime; no real or literal key in fixtures.
    values["api_key"] = "".join(chr(i) for i in range(65, 91))
    return api.ProviderConfig(**(values | changes))


def envelope(draft, finish="stop"):
    return httpx.Response(200, json={"model": "unverified-provider-alias", "choices": [
        {"finish_reason": finish, "message": {"role": "assistant", "content": json.dumps(draft)}}]})


def setup(api, draft, count=1, handler=None, **adapter_options):
    from meijian_v2.media import load_photos
    batch = load_photos([png()] * count)
    # Existing contract fixtures use P1; preprocessing owns the canonical P01 IDs.
    if count == 1:
        draft["photos"][0]["photo_id"] = "P01"
        for obs in draft["observations"]:
            for evidence in obs["evidence"]:
                evidence["photo_id"] = "P01"
        for region in draft["regions"].values():
            region["evidence_photo_ids"] = ["P01" for _ in region["evidence_photo_ids"]]
    seen = []
    def fake(request):
        seen.append(request)
        return handler(request) if handler else envelope(draft)
    adapter = api.OfflineVisionAdapter(config(api), transport=httpx.MockTransport(fake), **adapter_options)
    request = dict(schema_version="meijian.vision.v1", requested_regions=["B08"], photos=[
        dict(photo_id=p.metadata.photo_id, declared_view="front", declared_mirror="not_mirrored")
        for p in batch.photos], declarations=dict(processing_consent=True, transfer_consent=True,
        adult_confirmed=True, photo_source="self", same_person_same_session=True))
    context = adapter.create_context(batch, request)
    return adapter, batch, context, seen


def approve(adapter, batch, context, **kwargs):
    return adapter.authorize(batch, context, processing_approved=True, transfer_approved=True, **kwargs)


def assert_error(result, code):
    assert result.error_code == code
    assert result.response is None


@pytest.mark.parametrize("changes,code", [
    ({"api_key": ""}, "MODEL_NOT_CONFIGURED"),
    ({"endpoint": "http://relay.invalid/chat"}, "MODEL_CONFIG_INVALID"),
    ({"endpoint": "https://name:secret@relay.invalid/chat"}, "MODEL_CONFIG_INVALID"),
    ({"endpoint": "https://relay.invalid/chat?key=secret"}, "MODEL_CONFIG_INVALID"),
    ({"endpoint": "https://relay.invalid/chat#fragment"}, "MODEL_CONFIG_INVALID"),
    ({"endpoint": "https://relay.invalid:0/chat"}, "MODEL_CONFIG_INVALID"),
    ({"endpoint": "https://relay.invalid:99999/chat"}, "MODEL_CONFIG_INVALID"),
    ({"endpoint": "https://relay.invalid\\other/chat"}, "MODEL_CONFIG_INVALID"),
    ({"endpoint": "https://relay.invalid/\nchat"}, "MODEL_CONFIG_INVALID"),
    ({"model_id": "bad\nmodel"}, "MODEL_CONFIG_INVALID"),
    ({"protocol": "unknown"}, "PROVIDER_PROTOCOL_UNSUPPORTED"),
    ({"api_key": "bad\r\nheader"}, "MODEL_CONFIG_INVALID"),
    ({"timeout_seconds": 0}, "MODEL_CONFIG_INVALID"),
    ({"timeout_seconds": 61}, "MODEL_CONFIG_INVALID"),
])
def test_bad_config_fails_before_transport_exists(api, changes, code):
    with pytest.raises(api.ProviderError, match=f"^{code}$") as error:
        config(api, **changes)
    assert error.value.__context__ is None
    assert "secret" not in repr(error.value)


def test_config_loader_is_explicit_confined_and_redacted(api, tmp_path, monkeypatch):
    path = tmp_path / ".env"
    monkeypatch.setattr(api, "LOCAL_ENV", path)
    monkeypatch.setenv("MEIJIAN_MODEL_ENDPOINT", "https://environment.invalid/ignored")
    monkeypatch.setenv("MEIJIAN_MODEL_API_KEY", "ignored-process-secret")
    with pytest.raises(api.ProviderError, match="MODEL_NOT_CONFIGURED"):
        api.load_local_config()
    cfg = config(api)
    path.write_text("\n".join([
        "# synthetic new-project configuration", f'MEIJIAN_MODEL_ENDPOINT="{cfg.endpoint}"',
        f"MEIJIAN_MODEL_API_KEY='{cfg.api_key.get_secret_value()}'",
        f"MEIJIAN_MODEL_ID={cfg.model_id}",
        "MEIJIAN_MODEL_PROTOCOL=chat_completions", "MEIJIAN_REMOTE_ENABLED=true",
    ]), encoding="utf-8")
    loaded = api.load_local_config()
    assert loaded.endpoint == cfg.endpoint
    assert loaded.model_id == "deepseek-flash"
    assert loaded.version == cfg.version
    assert loaded.api_key.get_secret_value() not in repr(loaded)
    path.write_text("MEIJIAN_MODEL_API_KEY=x\nMEIJIAN_MODEL_API_KEY=y", encoding="utf-8")
    with pytest.raises(api.ProviderError, match="MODEL_CONFIG_INVALID"):
        api.load_local_config()


@pytest.mark.parametrize("model_fields", [{}, {"model_id": ""}])
def test_model_id_must_be_explicit_in_provider_config(api, model_fields):
    cfg = config(api)
    with pytest.raises(api.ProviderError, match="^MODEL_NOT_CONFIGURED$") as caught:
        api.ProviderConfig(endpoint=cfg.endpoint, api_key=cfg.api_key, **model_fields)
    assert caught.value.__context__ is None


@pytest.mark.parametrize("line,code", [(None, "MODEL_NOT_CONFIGURED"),
    ("", "MODEL_NOT_CONFIGURED"), ('""', "MODEL_NOT_CONFIGURED"), ('"   "', "MODEL_CONFIG_INVALID")])
def test_model_id_loader_refuses_missing_or_blank_without_environment_fallback(api, tmp_path, monkeypatch, line, code):
    cfg = config(api)
    path = tmp_path / ".env"
    lines = [f"MEIJIAN_MODEL_ENDPOINT={cfg.endpoint}",
        f"MEIJIAN_MODEL_API_KEY={cfg.api_key.get_secret_value()}", "MEIJIAN_MODEL_PROTOCOL=chat_completions"]
    if line is not None:
        lines.append(f"MEIJIAN_MODEL_ID={line}")
    path.write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setattr(api, "LOCAL_ENV", path)
    monkeypatch.setenv("MEIJIAN_MODEL_ID", "DeepSeek-V4.1-Flash")
    with pytest.raises(api.ProviderError, match=f"^{code}$") as caught:
        api.load_local_config()
    assert caught.value.__context__ is None
    assert cfg.api_key.get_secret_value() not in repr(caught.value)


@pytest.mark.parametrize("model_id", ["DeepSeek-V4.1-Flash", "future-provider:model.v2", "deepseek-flash"])
def test_explicit_model_id_reaches_mock_wire_confirmation_and_provenance(api, tmp_path, monkeypatch, draft, model_id):
    cfg = config(api)
    path = tmp_path / ".env"
    path.write_text("\n".join([f"MEIJIAN_MODEL_ENDPOINT={cfg.endpoint}",
        f"MEIJIAN_MODEL_API_KEY={cfg.api_key.get_secret_value()}",
        f"MEIJIAN_MODEL_ID={model_id}", "MEIJIAN_MODEL_PROTOCOL=chat_completions"]), encoding="utf-8")
    monkeypatch.setattr(api, "LOCAL_ENV", path)
    loaded = api.load_local_config()
    adapter, batch, context, seen = setup(api, draft)
    with batch:
        adapter.config = loaded
        context = adapter.create_context(batch, context.request)
        execution = approve(adapter, batch, context)
        assert execution.confirmation.model_id == model_id
        assert execution.confirmation.config_version == loaded.version
        assert execution._context.authorization.provider_config_id == loaded.version
        result = adapter.execute(execution)
        assert result.error_code is None and len(seen) == 1
        assert json.loads(seen[0].content)["model"] == model_id
        assert result.provenance.requested_model == model_id
        assert result.response.provenance.requested_model == model_id
        assert result.provenance.resolved_model_revision is None
        assert result.remote_api_called is False


@pytest.mark.parametrize("change", ["model", "provider"])
def test_model_or_provider_change_invalidates_fingerprint_and_requires_new_approval(api, draft, change):
    adapter, batch, context, seen = setup(api, draft)
    with batch:
        adapter.config = config(api, model_id="DeepSeek-V4.1-Flash")
        context = adapter.create_context(batch, context.request)
        execution = approve(adapter, batch, context)
        approved_version = adapter.config.version
        changes = {"model_id": "future-provider:model.v2"} if change == "model" else {
            "endpoint": "https://another-provider.invalid/custom/chat"}
        adapter.config = replace(adapter.config, **changes)
        assert adapter.config.version != approved_version
        assert_error(adapter.execute(execution), "CONFIG_CHANGED")
        assert not seen
        renewed = adapter.create_context(batch, context.request)
        result = adapter.execute(approve(adapter, batch, renewed))
        assert result.error_code is None and len(seen) == 1
        assert json.loads(seen[0].content)["model"] == ("future-provider:model.v2" if change == "model" else "DeepSeek-V4.1-Flash")
        assert str(seen[0].url) == ("https://relay.invalid:8443/custom/chat/completions" if change == "model"
                                  else "https://another-provider.invalid/custom/chat")


def test_provider_example_explicit_model_id_loads_with_synthetic_credentials(api, tmp_path, monkeypatch):
    cfg = config(api)
    # Read only the public example; the actual project .env is never accessed.
    example = Path(__file__).resolve().parents[1] / ".env.example"
    text = example.read_text(encoding="utf-8").replace("MEIJIAN_MODEL_ENDPOINT=\n",
        f"MEIJIAN_MODEL_ENDPOINT={cfg.endpoint}\n").replace("MEIJIAN_MODEL_API_KEY=\n",
        f"MEIJIAN_MODEL_API_KEY={cfg.api_key.get_secret_value()}\n")
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(api, "LOCAL_ENV", path)
    assert api.load_local_config().model_id == "DeepSeek-V4.1-Flash"


def test_no_default_or_real_transport(api):
    with pytest.raises(api.ProviderError, match="OFFLINE_TRANSPORT_REQUIRED"):
        api.OfflineVisionAdapter(config(api))
    with pytest.raises(api.ProviderError, match="OFFLINE_TRANSPORT_REQUIRED"):
        api.OfflineVisionAdapter(config(api), transport=httpx.HTTPTransport())


def test_unissued_or_missing_authorization_zero_calls(api, draft):
    adapter, batch, context, seen = setup(api, draft)
    for value in (None, True, {"allow_remote": True}, context.authorization):
        assert_error(adapter.execute(value), "REMOTE_NOT_AUTHORIZED")
    assert not seen
    batch.close()


@pytest.mark.parametrize("processing,transfer", [(False, True), (True, False), (False, False)])
def test_both_explicit_approvals_required(api, draft, processing, transfer):
    adapter, batch, context, seen = setup(api, draft)
    with pytest.raises(api.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
        adapter.authorize(batch, context, processing_approved=processing, transfer_approved=transfer)
    assert not seen
    batch.close()


@pytest.mark.parametrize("declaration", ["processing_consent", "transfer_consent", "adult_confirmed",
                                        "same_person_same_session", "photo_source"])
def test_unapproved_request_declarations_zero_calls(api, draft, declaration):
    adapter, batch, context, seen = setup(api, draft)
    setattr(context.request.declarations, declaration, "unknown" if declaration == "photo_source" else False)
    with pytest.raises(api.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
        approve(adapter, batch, context)
    assert not seen
    batch.close()


@pytest.mark.parametrize("mutation,code", [
    ("closed", "PHOTO_SET_INVALID"), ("bytes", "PHOTO_SET_INVALID"),
    ("request", "REMOTE_NOT_AUTHORIZED"), ("provenance", "REMOTE_NOT_AUTHORIZED"),
])
def test_changed_or_closed_binding_zero_calls(api, draft, mutation, code):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    if mutation == "closed":
        batch.close()
    elif mutation == "bytes":
        batch._buffers[0][-1] ^= 1
    elif mutation == "request":
        context.request.requested_regions.append("C08")
    else:
        context.provenance.prompt_version = "forged.v9"
    assert_error(adapter.execute(execution), code)
    assert not seen
    batch.close()


def test_wrong_photo_set_or_unbound_context_rejected(api, draft):
    from meijian_v2.media import load_photos
    adapter, batch, context, seen = setup(api, draft)
    with load_photos([png()]) as other:
        with pytest.raises(api.ProviderError, match="PHOTO_SET_INVALID"):
            approve(adapter, other, context)
    context._media_set_ref = None
    with pytest.raises(api.ProviderError, match="PHOTO_SET_INVALID"):
        approve(adapter, batch, context)
    assert not seen
    batch.close()


@pytest.mark.parametrize("change", ["endpoint", "model_id", "protocol_version", "api_key", "timeout_seconds"])
def test_config_changes_invalidate_old_authorization(api, draft, change):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    changes = dict(endpoint="https://other.invalid/complete", model_id="other-model",
                   protocol_version="chat.v2", api_key="generated-replacement", timeout_seconds=12)
    adapter.config = replace(adapter.config, **{change: changes[change]})
    assert_error(adapter.execute(execution), "CONFIG_CHANGED")
    assert not seen
    batch.close()


@pytest.mark.parametrize("state,code", [("cancel", "EXECUTION_CANCELLED"), ("revoke", "AUTHORIZATION_REVOKED"),
                                      ("expire", "AUTHORIZATION_EXPIRED")])
def test_cancel_revoke_expire_before_send(api, draft, state, code):
    clock = [100.0]
    adapter, batch, context, seen = setup(api, draft, clock=lambda: clock[0])
    execution = approve(adapter, batch, context, ttl_seconds=5)
    if state == "expire":
        clock[0] = 105.0
    else:
        getattr(execution, state)()
    assert_error(adapter.execute(execution), code)
    assert not seen
    batch.close()


def test_one_authorization_at_most_one_attempt_even_concurrently(api, draft):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(draft)
    adapter, batch, context, seen = setup(api, draft, handler=handler)
    execution = approve(adapter, batch, context)
    with ThreadPoolExecutor(max_workers=3) as pool:
        future = pool.submit(adapter.execute, execution)
        assert entered.wait(5)
        duplicate = pool.submit(adapter.execute, execution).result(5)
        assert_error(duplicate, "EXECUTION_USED")
        release.set()
        assert future.result(5).response is not None
    assert_error(adapter.execute(execution), "EXECUTION_USED")
    assert len(seen) == 1
    batch.close()


def test_cross_adapter_cannot_reuse_execution(api, draft):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    other_seen = []
    other = api.OfflineVisionAdapter(config(api), transport=httpx.MockTransport(
        lambda r: other_seen.append(r) or envelope(draft)))
    assert_error(other.execute(execution), "REMOTE_NOT_AUTHORIZED")
    assert not other_seen
    assert adapter.execute(execution).response is not None
    assert len(seen) == 1
    batch.close()


def test_concurrency_capacity_does_not_queue_billable_work(api, draft):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(draft)
    adapter, batch, context, seen = setup(api, draft, handler=handler)
    first = approve(adapter, batch, context)
    second_context = adapter.create_context(batch, context.request)
    second = approve(adapter, batch, second_context)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(adapter.execute, first)
        assert entered.wait(5)
        assert_error(adapter.execute(second), "EXECUTION_BUSY")
        release.set()
        assert future.result(5).response is not None
    assert_error(adapter.execute(second), "EXECUTION_USED")
    assert len(seen) == 1
    batch.close()


@pytest.mark.parametrize("late", ["cancel", "revoke", "expire", "close", "mutate", "config"])
def test_late_response_cannot_become_valid(api, draft, late):
    clock = [0.0]
    def handler(request):
        if late in {"cancel", "revoke"}:
            getattr(execution, late)()
        elif late == "expire":
            clock[0] = 6.0
        elif late == "close":
            batch.close()
        elif late == "mutate":
            batch._buffers[0][-1] ^= 1
        else:
            adapter.config = replace(adapter.config, model_id="new-model")
        return envelope(draft)
    adapter, batch, context, seen = setup(api, draft, handler=handler, clock=lambda: clock[0])
    execution = approve(adapter, batch, context, ttl_seconds=5)
    result = adapter.execute(execution)
    assert result.response is None
    assert result.error_code in {"EXECUTION_CANCELLED", "AUTHORIZATION_REVOKED", "AUTHORIZATION_EXPIRED",
                                 "PHOTO_SET_INVALID", "CONFIG_CHANGED"}
    assert len(seen) == 1
    batch.close()


def test_multiple_images_exact_endpoint_and_backend_versions(api, draft):
    adapter, batch, context, seen = setup(api, draft, count=3)
    draft["photos"] = [dict(deepcopy(draft["photos"][0]), photo_id=f"P0{i}") for i in range(1, 4)]
    draft["observations"][0]["evidence"][0]["photo_id"] = "P01"
    draft["regions"]["B08"]["evidence_photo_ids"] = ["P01"]
    execution = approve(adapter, batch, context)
    assert execution.confirmation.photo_count == 3
    assert execution.confirmation.endpoint == adapter.config.endpoint
    result = adapter.execute(execution)
    assert result.error_code is None
    assert result.response.status == "partial"
    assert result.response.remote_api_called is False  # fake HTTP is not a real remote call
    assert result.response.provenance.resolved_model_revision is None
    assert result.response.provenance.prompt_version == api.PROMPT_VERSION
    assert result.response.provenance.preprocess_version == batch.preprocess_version
    assert result.response.provenance.validator_version == api.VALIDATOR_VERSION
    assert result.config_version == adapter.config.version
    request = seen[0]
    assert str(request.url) == "https://relay.invalid:8443/custom/chat/completions"
    assert request.headers["authorization"] == "Bearer " + adapter.config.api_key.get_secret_value()
    assert request.extensions["timeout"] == {"connect": 30, "read": 30, "write": 30, "pool": 30}
    body = json.loads(request.content)
    assert body["model"] == "deepseek-flash"
    assert body["stream"] is False
    assert body["response_format"] == {"type": "json_object"}
    content = body["messages"][1]["content"]
    images = [p for p in content if p["type"] == "image_url"]
    assert len(images) == 3
    for image, photo in zip(images, batch.photos):
        assert image["image_url"]["url"].startswith("data:image/png;base64,")
        assert base64.b64decode(image["image_url"]["url"].split(",", 1)[1]) == photo.read_bytes()
    assert all(f"P0{i}" in content[0]["text"] for i in range(1, 4))
    batch.close()


def test_wire_budget_includes_json_prompt_and_base64_without_resize(api, draft, monkeypatch):
    adapter, batch, context, seen = setup(api, draft)
    # Raw PNG fits, but the complete UTF-8 request does not.
    monkeypatch.setattr(api, "MAX_REQUEST_BYTES", len(batch.photos[0].read_bytes()) + 1)
    context = adapter.create_context(batch, context.request)
    before = batch.photos[0].read_bytes()
    assert_error(adapter.execute(approve(adapter, batch, context)), "REQUEST_TOO_LARGE")
    assert not seen
    assert batch.photos[0].metadata.output_size == (320, 256)
    assert batch.photos[0].read_bytes() == before
    batch.close()


def test_request_wire_budget_boundary(api, draft, monkeypatch):
    adapter, batch, context, seen = setup(api, draft)
    assert adapter.execute(approve(adapter, batch, context)).response is not None
    limit = len(seen[0].content)
    monkeypatch.setattr(api, "MAX_REQUEST_BYTES", limit)
    context = adapter.create_context(batch, context.request)
    assert adapter.execute(approve(adapter, batch, context)).response is not None
    monkeypatch.setattr(api, "MAX_REQUEST_BYTES", limit - 1)
    context = adapter.create_context(batch, context.request)
    assert_error(adapter.execute(approve(adapter, batch, context)), "REQUEST_TOO_LARGE")
    assert len(seen) == 2
    batch.close()


@pytest.mark.parametrize("constant", ["MAX_INPUT_PNG_BYTES", "MAX_INPUT_PIXELS", "MAX_INPUT_PHOTOS"])
def test_model_input_limits_before_transport(api, draft, monkeypatch, constant):
    adapter, batch, context, seen = setup(api, draft)
    monkeypatch.setattr(api, constant, 0)
    context = adapter.create_context(batch, context.request)
    assert_error(adapter.execute(approve(adapter, batch, context)), "MODEL_INPUT_LIMIT")
    assert not seen
    batch.close()


@pytest.mark.parametrize("case,code", [
    ("invalid_json", "MODEL_OUTPUT_INVALID"), ("missing", "MODEL_OUTPUT_INVALID"),
    ("medical", "MODEL_OUTPUT_INVALID"), ("backend", "MODEL_OUTPUT_INVALID"),
    ("duplicate_key", "MODEL_OUTPUT_INVALID"), ("envelope", "MODEL_OUTPUT_INVALID"),
    ("truncated", "RESPONSE_TRUNCATED"), ("http", "PROVIDER_ERROR"),
    ("redirect", "PROVIDER_ERROR"), ("timeout", "PROVIDER_TIMEOUT"),
    ("exception", "PROVIDER_ERROR"), ("oversize", "RESPONSE_TOO_LARGE"),
    ("compressed", "PROVIDER_ERROR"),
])
def test_untrusted_provider_failures_are_stable_and_never_retried(api, draft, case, code, caplog):
    secret_raw = "UNTRUSTED-PROVIDER-ORIGINAL"
    def handler(request):
        if case == "timeout":
            raise httpx.ReadTimeout(secret_raw + str(request.headers) + request.content.decode())
        if case == "exception":
            raise RuntimeError(secret_raw + str(request.headers))
        if case in {"http", "redirect"}:
            return httpx.Response(503 if case == "http" else 307,
                headers={"location": "https://other.invalid/bill"}, text=secret_raw)
        if case == "oversize":
            return httpx.Response(200, content=b"X" * (api.MAX_RESPONSE_BYTES + 1))
        if case == "compressed":
            return httpx.Response(200, headers={"content-encoding": "gzip"}, content=b"bad")
        if case == "envelope":
            return httpx.Response(200, json={"choices": []})
        if case == "truncated":
            return envelope(draft, "length")
        if case == "missing":
            del draft["photos"]
        if case == "medical":
            draft["diagnosis"] = secret_raw
        if case == "backend":
            draft["authorization"] = {"transfer_approved": True}
        if case in {"invalid_json", "duplicate_key"}:
            text = secret_raw if case == "invalid_json" else '{"photos":[],"photos":[]}'
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                "message": {"role": "assistant", "content": text}}]})
        return envelope(draft)
    adapter, batch, context, seen = setup(api, draft, handler=handler)
    caplog.set_level(logging.DEBUG)
    execution = approve(adapter, batch, context)
    result = adapter.execute(execution)
    assert_error(result, code)
    assert_error(adapter.execute(execution), "EXECUTION_USED")
    exposed = repr(result) + repr(execution) + repr(adapter) + caplog.text
    assert secret_raw not in exposed
    assert adapter.config.api_key.get_secret_value() not in exposed
    assert base64.b64encode(batch.photos[0].read_bytes()).decode() not in exposed
    assert len(seen) == 1
    batch.close()


def test_streamed_response_stops_at_limit_and_closes(api, draft):
    class Stream(httpx.SyncByteStream):
        closed = False
        chunks = 0
        def __iter__(self):
            for _ in range(100):
                self.chunks += 1
                yield b"X" * 65536
        def close(self):
            self.closed = True
    stream = Stream()
    adapter, batch, context, seen = setup(api, draft,
        handler=lambda r: httpx.Response(200, stream=stream))
    assert_error(adapter.execute(approve(adapter, batch, context)), "RESPONSE_TOO_LARGE")
    assert stream.closed
    assert stream.chunks <= 9
    assert len(seen) == 1
    batch.close()


def test_execution_cannot_be_copied_or_serialized(api, draft):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    with pytest.raises(TypeError):
        pickle.dumps(execution)
    with pytest.raises(TypeError):
        deepcopy(execution)
    assert not seen
    batch.close()


def test_cancellation_during_client_preparation_gives_zero_calls(api, draft, monkeypatch):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    original = ssl.create_default_context
    def cancel_before_dispatch(*args, **kwargs):
        execution.cancel()
        return original(*args, **kwargs)
    monkeypatch.setattr(ssl, "create_default_context", cancel_before_dispatch)
    assert_error(adapter.execute(execution), "EXECUTION_CANCELLED")
    assert not seen
    batch.close()


def test_provider_exception_cannot_smuggle_a_secret_as_error_code(api, draft):
    cfg = config(api)
    def handler(request):
        raise api.ProviderError(cfg.api_key.get_secret_value())
    adapter, batch, context, seen = setup(api, draft, handler=handler)
    result = adapter.execute(approve(adapter, batch, context))
    assert_error(result, "PROVIDER_ERROR")
    assert cfg.api_key.get_secret_value() not in repr(result)
    assert len(seen) == 1
    batch.close()


def test_failed_result_retains_only_backend_version_metadata(api, draft):
    adapter, batch, context, seen = setup(api, draft,
        handler=lambda request: httpx.Response(500, text="private-provider-response"))
    result = adapter.execute(approve(adapter, batch, context))
    assert_error(result, "PROVIDER_ERROR")
    assert result.provenance.requested_model == "deepseek-flash"
    assert result.provenance.prompt_version == api.PROMPT_VERSION
    assert result.provenance.preprocess_version == batch.preprocess_version
    assert result.provenance.validator_version == api.VALIDATOR_VERSION
    assert result.provenance.resolved_model_revision is None
    assert len(seen) == 1
    batch.close()


def test_invalid_outer_json_is_model_output_error(api, draft):
    adapter, batch, context, seen = setup(api, draft,
        handler=lambda request: httpx.Response(200, content=b"not-json"))
    assert_error(adapter.execute(approve(adapter, batch, context)), "MODEL_OUTPUT_INVALID")
    assert len(seen) == 1
    batch.close()


def test_elapsed_fake_transport_timeout_drops_success(api, draft):
    clock = [0.0]
    def handler(request):
        clock[0] = 31.0
        return envelope(draft)
    adapter, batch, context, seen = setup(api, draft, handler=handler, clock=lambda: clock[0])
    assert_error(adapter.execute(approve(adapter, batch, context)), "PROVIDER_TIMEOUT")
    assert len(seen) == 1
    batch.close()


def test_tls_policy_and_proxy_environment_cannot_enable_network(api, draft, monkeypatch):
    seen_options = {}
    original = httpx.Client
    def client(**kwargs):
        seen_options.update(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setenv("HTTPS_PROXY", "https://unwanted-proxy.invalid")
    monkeypatch.setenv("SSL_CERT_FILE", "do-not-read-a-provider-selected-cert")
    adapter, batch, context, seen = setup(api, draft)
    assert adapter.execute(approve(adapter, batch, context)).response is not None
    assert seen_options["verify"].verify_mode == ssl.CERT_REQUIRED
    assert seen_options["verify"].check_hostname is True
    assert seen_options["verify"].minimum_version >= ssl.TLSVersion.TLSv1_2
    assert seen_options["trust_env"] is False
    assert seen_options["follow_redirects"] is False
    assert len(seen) == 1
    batch.close()


@pytest.mark.parametrize("ttl", [0, -1, 301, True, float("nan"), float("inf")])
def test_authorization_lifetime_is_bounded(api, draft, ttl):
    adapter, batch, context, seen = setup(api, draft)
    with pytest.raises(api.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
        approve(adapter, batch, context, ttl_seconds=ttl)
    assert not seen
    batch.close()


def test_plain_binding_cannot_be_replayed_as_execution(api, draft):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    assert_error(adapter.execute(execution._context.authorization), "REMOTE_NOT_AUTHORIZED")
    assert not seen
    batch.close()


def test_model_medical_field_in_observation_is_rejected(api, draft):
    adapter, batch, context, seen = setup(api, draft)
    draft["observations"][0]["dosage"] = "untrusted-medical-data"
    assert_error(adapter.execute(approve(adapter, batch, context)), "MODEL_OUTPUT_INVALID")
    assert len(seen) == 1
    batch.close()


def test_concurrency_cap_is_shared_between_adapters(api, draft):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(draft)
    first, photos1, ctx1, seen1 = setup(api, draft, handler=handler)
    second, photos2, ctx2, seen2 = setup(api, deepcopy(draft))
    ex1, ex2 = approve(first, photos1, ctx1), approve(second, photos2, ctx2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(first.execute, ex1)
        assert entered.wait(5)
        result = second.execute(ex2)
        release.set()
        assert future.result(5).response is not None
    assert_error(result, "EXECUTION_BUSY")
    assert len(seen1) == 1 and not seen2
    photos1.close()
    photos2.close()


def test_stream_completion_after_deadline_is_timeout(api, draft):
    clock = [0.0]
    class SlowCompletion(httpx.SyncByteStream):
        def __iter__(self):
            yield envelope(draft).content
            clock[0] = 31.0
    adapter, batch, context, seen = setup(api, draft, clock=lambda: clock[0],
        handler=lambda r: httpx.Response(200, stream=SlowCompletion()))
    assert_error(adapter.execute(approve(adapter, batch, context)), "PROVIDER_TIMEOUT")
    assert len(seen) == 1
    batch.close()


def test_close_during_request_preparation_zero_calls(api, draft, monkeypatch):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    original = adapter._request_body
    def close_after_build(*args):
        body = original(*args)
        batch.close()
        return body
    monkeypatch.setattr(adapter, "_request_body", close_after_build)
    assert_error(adapter.execute(execution), "PHOTO_SET_INVALID")
    assert not seen


def test_context_rebuild_does_not_inherit_authorization(api, draft):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    execution._source = adapter.create_context(batch, context.request)
    assert_error(adapter.execute(execution), "REMOTE_NOT_AUTHORIZED")
    assert not seen
    batch.close()


def test_response_budget_accepts_exact_boundary_and_rejects_one_more(api, draft, monkeypatch):
    adapter, batch, context, seen = setup(api, draft)
    limit = len(envelope(draft).content)
    monkeypatch.setattr(api, "MAX_RESPONSE_BYTES", limit)
    context = adapter.create_context(batch, context.request)
    assert adapter.execute(approve(adapter, batch, context)).response is not None
    monkeypatch.setattr(api, "MAX_RESPONSE_BYTES", limit - 1)
    context = adapter.create_context(batch, context.request)
    assert_error(adapter.execute(approve(adapter, batch, context)), "RESPONSE_TOO_LARGE")
    assert len(seen) == 2
    batch.close()


def test_declared_response_size_is_rejected_without_reading_stream(api, draft):
    class Unread(httpx.SyncByteStream):
        read = False
        closed = False
        def __iter__(self):
            self.read = True
            yield b"private"
        def close(self):
            self.closed = True
    stream = Unread()
    adapter, batch, context, seen = setup(api, draft, handler=lambda r: httpx.Response(200,
        headers={"content-length": str(api.MAX_RESPONSE_BYTES + 1)}, stream=stream))
    assert_error(adapter.execute(approve(adapter, batch, context)), "RESPONSE_TOO_LARGE")
    assert not stream.read and stream.closed
    assert len(seen) == 1
    batch.close()


@pytest.mark.parametrize("size,count,code", [((2100, 2100), 1, "MODEL_INPUT_LIMIT"),
                                            ((1400, 1400), 3, "REQUEST_TOO_LARGE")])
def test_actual_preserved_png_budget_never_silently_downsamples(api, draft, size, count, code):
    from meijian_v2.media import load_photos
    pixels = random.Random(101).randbytes(size[0] * size[1] * 3)
    with Image.frombytes("RGB", size, pixels) as image, io.BytesIO() as out:
        image.save(out, format="JPEG", quality=95)
        raw = out.getvalue()
    seen = []
    adapter = api.OfflineVisionAdapter(config(api), transport=httpx.MockTransport(
        lambda request: seen.append(request) or envelope(draft)))
    with load_photos([raw] * count) as batch:
        request = dict(schema_version="meijian.vision.v1", requested_regions=["B08"], photos=[
            dict(photo_id=p.metadata.photo_id, declared_view="unknown", declared_mirror="unknown")
            for p in batch.photos], declarations=dict(processing_consent=True, transfer_consent=True,
            adult_confirmed=True, same_person_same_session=True, photo_source="self"))
        context = adapter.create_context(batch, request)
        before = batch.photos[0].read_bytes()
        assert_error(adapter.execute(approve(adapter, batch, context)), code)
        assert batch.photos[0].read_bytes() == before
        assert all(p.metadata.output_size == size and p.metadata.mode == "preserve" for p in batch.photos)
    assert not seen


def test_execution_never_writes_payloads_to_disk(api, draft, monkeypatch):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    def no_file(*args, **kwargs):
        pytest.fail("adapter must not persist payloads")
    monkeypatch.setattr(builtins, "open", no_file)
    monkeypatch.setattr(io, "open", no_file)
    assert adapter.execute(execution).response is not None
    assert len(seen) == 1
    batch.close()


def test_local_config_rejects_links_before_reading(api, tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("MEIJIAN_MODEL_API_KEY=synthetic", encoding="utf-8")
    monkeypatch.setattr(api, "LOCAL_ENV", path)
    monkeypatch.setattr(type(path), "is_symlink", lambda self: True)
    with pytest.raises(api.ProviderError, match="MODEL_CONFIG_INVALID"):
        api.load_local_config()


def test_photo_binding_includes_each_individual_image_boundary(api, draft):
    adapter, batch, context, seen = setup(api, draft, count=2)
    execution = approve(adapter, batch, context)
    # Keep the concatenated byte stream unchanged while altering both images.
    batch._buffers[0].extend(batch._buffers[1][:8])
    del batch._buffers[1][:8]
    assert_error(adapter.execute(execution), "PHOTO_SET_INVALID")
    assert not seen
    batch.close()


def test_analysis_request_cannot_override_provider_endpoint(api, draft):
    from meijian_v2.media import MediaError
    adapter, batch, context, seen = setup(api, draft)
    request = context.request.model_dump()
    request["endpoint"] = "https://unapproved.invalid/charge"
    with pytest.raises(MediaError):
        adapter.create_context(batch, request)
    assert not seen
    batch.close()


def test_request_approval_cannot_issue_two_execution_permits(api, draft):
    adapter, batch, context, seen = setup(api, draft)
    first = approve(adapter, batch, context)
    with pytest.raises(api.ProviderError, match="^AUTHORIZATION_ALREADY_ISSUED$"):
        approve(adapter, batch, context)
    assert not seen
    assert adapter.execute(first).response is not None
    assert len(seen) == 1
    batch.close()


@pytest.mark.parametrize("cross_adapter", [False, True])
def test_concurrent_request_approval_issues_only_one_permit(api, draft, cross_adapter):
    adapter, batch, context, seen = setup(api, draft)
    other = api.OfflineVisionAdapter(config(api), transport=httpx.MockTransport(
        lambda request: seen.append(request) or envelope(draft))) if cross_adapter else adapter
    barrier = Barrier(2)
    def issue(signer):
        barrier.wait(timeout=5)
        try:
            return signer, approve(signer, batch, context), None
        except api.ProviderError as error:
            return signer, None, str(error)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(issue, signer) for signer in (adapter, other)]
        outcomes = [future.result(5) for future in futures]
    issued = [(signer, permit) for signer, permit, error in outcomes if permit is not None]
    assert len(issued) == 1
    assert [error for signer, permit, error in outcomes if error] == ["AUTHORIZATION_ALREADY_ISSUED"]
    assert not seen
    signer, permit = issued[0]
    assert signer.execute(permit).response is not None
    assert len(seen) == 1
    batch.close()


@pytest.mark.parametrize("outcome,code,calls", [
    ("success", None, 1), ("http_failure", "PROVIDER_ERROR", 1),
    ("timeout", "PROVIDER_TIMEOUT", 1), ("cancel", "EXECUTION_CANCELLED", 0),
    ("revoke", "AUTHORIZATION_REVOKED", 0), ("expire", "AUTHORIZATION_EXPIRED", 0),
    ("local_failure", "REQUEST_TOO_LARGE", 0),
])
def test_execution_outcome_never_reopens_request_approval(api, draft, monkeypatch, outcome, code, calls):
    clock = [0.0]
    def handler(request):
        if outcome == "http_failure":
            return httpx.Response(503)
        if outcome == "timeout":
            raise httpx.ReadTimeout("synthetic timeout")
        return envelope(draft)
    adapter, batch, context, seen = setup(api, draft, handler=handler, clock=lambda: clock[0])
    if outcome == "local_failure":
        monkeypatch.setattr(api, "MAX_REQUEST_BYTES", 1)
        context = adapter.create_context(batch, context.request)
    execution = approve(adapter, batch, context, ttl_seconds=5)
    if outcome in {"cancel", "revoke"}:
        getattr(execution, outcome)()
    if outcome == "expire":
        clock[0] = 5.0
    result = adapter.execute(execution)
    if code:
        assert_error(result, code)
    else:
        assert result.response is not None
    with pytest.raises(api.ProviderError, match="^AUTHORIZATION_ALREADY_ISSUED$"):
        approve(adapter, batch, context)
    assert_error(adapter.execute(execution), "EXECUTION_USED")
    assert len(seen) == calls
    batch.close()


@pytest.mark.parametrize("action", ["cancel", "revoke"])
def test_unused_cancelled_or_revoked_permit_cannot_be_reissued(api, draft, action):
    adapter, batch, context, seen = setup(api, draft)
    execution = approve(adapter, batch, context)
    getattr(execution, action)()
    with pytest.raises(api.ProviderError, match="^AUTHORIZATION_ALREADY_ISSUED$"):
        approve(adapter, batch, context)
    assert not seen
    batch.close()


@pytest.mark.parametrize("first_outcome", ["success", "http_failure", "cancel"])
def test_new_context_requires_new_explicit_approval_for_another_analysis(api, draft, first_outcome):
    def handler(request):
        if first_outcome == "http_failure" and len(seen) == 1:
            return httpx.Response(503)
        return envelope(draft)
    adapter, batch, context, seen = setup(api, draft, handler=handler)
    first = approve(adapter, batch, context)
    if first_outcome == "cancel":
        first.cancel()
    result = adapter.execute(first)
    if first_outcome == "success":
        assert result.response is not None
    else:
        assert_error(result, "PROVIDER_ERROR" if first_outcome == "http_failure" else "EXECUTION_CANCELLED")
    initial_calls = 0 if first_outcome == "cancel" else 1
    again = adapter.create_context(batch, context.request)
    assert again.request_id != context.request_id
    assert again.photo_set_id == context.photo_set_id
    assert_error(adapter.execute(again.authorization), "REMOTE_NOT_AUTHORIZED")
    with pytest.raises(api.ProviderError, match="^REMOTE_NOT_AUTHORIZED$"):
        adapter.authorize(batch, again, processing_approved=False, transfer_approved=False)
    assert len(seen) == initial_calls
    assert adapter.execute(approve(adapter, batch, again)).response is not None
    with pytest.raises(api.ProviderError, match="^AUTHORIZATION_ALREADY_ISSUED$"):
        approve(adapter, batch, again)
    assert len(seen) == initial_calls + 1
    batch.close()


@pytest.mark.parametrize("replay", ["other_adapter", "copied_context", "permit_context", "changed_id"])
def test_ids_or_copied_context_cannot_prove_a_new_confirmation(api, draft, replay):
    adapter, batch, context, seen = setup(api, draft)
    copied = context.model_copy()
    execution = approve(adapter, batch, context)
    if replay == "other_adapter":
        adapter = api.OfflineVisionAdapter(config(api), transport=httpx.MockTransport(
            lambda request: seen.append(request) or envelope(draft)))
    elif replay == "copied_context":
        context = copied
    elif replay == "permit_context":
        context = execution._context
    else:
        context._request_id = "client-selected-new-request-id"
    with pytest.raises(api.ProviderError) as error:
        approve(adapter, batch, context)
    assert str(error.value) in {"AUTHORIZATION_ALREADY_ISSUED", "REMOTE_NOT_AUTHORIZED"}
    assert not seen
    batch.close()
