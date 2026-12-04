"""Exercise the draft flow with generated images and fake HTTP only."""

import base64
import builtins
from copy import deepcopy
from importlib import import_module, util
import json
import logging
import os
import socket
import sys

import httpx
import pytest

from meijian_v2 import vision_provider as provider
from meijian_v2.media import load_photos
from meijian_v2.vision_contract import AnalysisRequest, CandidateData
from meijian_v2.vision_validation import ContractValidationError, parse
from test_face_pilot import cartoon, declarations
from test_vision_provider import config, envelope


def pilot():
    assert util.find_spec("meijian_v2.face_observation_pilot") is not None, "observation flow missing"
    return import_module("meijian_v2.face_observation_pilot")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("observation tests must not read real config or use network")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def reply():
    return {
        "B04": dict(visibility="partial", description="仅局部连接轮廓可见",
                    uncertainty="缺少侧面角度", additional_view="needed"),
        "B07": dict(visibility="clear", description="鼻梁局部轮廓可见",
                    uncertainty="不能据此判断内部结构", additional_view="unknown"),
        "B08": dict(visibility="not_visible", description="",
                    uncertainty="测试假定遮挡", additional_view="needed"),
        "C08": dict(visibility="unable_to_assess", description="",
                    uncertainty="测试图不能用于真人判断", additional_view="unknown"),
    }


def prepare(module, reply, *, handler=None, clock=lambda: 0.0):
    photos = load_photos([cartoon()])
    calls = []
    def wire(req):
        calls.append(req)
        return handler(req) if handler else envelope(reply)
    adapter = module.ObservationPilotAdapter(config(provider),
        transport=httpx.MockTransport(wire), clock=clock)
    request = AnalysisRequest(schema_version="meijian.vision.v1",
        requested_regions=["B04", "B07", "B08", "C08"],
        photos=[dict(photo_id="P01", declared_view="unknown", declared_mirror="unknown")],
        declarations=declarations())
    context = adapter.create_context(photos, request)
    return photos, adapter, context, calls


def approve(adapter, photos, context):
    return adapter.authorize(photos, context, processing_approved=True, transfer_approved=True)


def test_four_regions_keep_model_uncertainty_separate_from_trusted_report(reply):
    module = pilot()
    photos, adapter, context, calls = prepare(module, reply)
    with photos:
        preview = adapter.confirmation(photos, context)
        assert preview.photo_count == 1 and "mock" in preview.purpose
        result = adapter.execute(approve(adapter, photos, context))
    assert result.error_code is None and not result.remote_api_called
    assert result.draft.trust == "unreviewed_model_draft" and result.draft.photo_id == "P01"
    regions = {r.region_code: r for r in result.draft.regions}
    assert [(r.region_code, r.visibility) for r in result.draft.regions] == [
        ("B04", "partial"), ("B07", "clear"), ("B08", "not_visible"), ("C08", "unable_to_assess")]
    assert regions["B04"].uncertainty == "缺少侧面角度"
    assert regions["C08"].description == "" and regions["C08"].additional_view == "unknown"
    assert not photos.is_open and len(calls) == 1
    with pytest.raises(ContractValidationError):
        parse(CandidateData, reply)
    with pytest.raises(ContractValidationError):
        parse(CandidateData, result.draft)


def test_request_sends_png_and_small_task_without_candidate_schema(reply):
    module = pilot()
    photos, adapter, context, calls = prepare(module, reply)
    with photos:
        result = adapter.execute(approve(adapter, photos, context))
    body = json.loads(calls[0].content)
    instructions = body["messages"][0]["content"]
    user = body["messages"][1]["content"]
    assert all(code in instructions for code in ("B04", "B07", "B08", "C08"))
    assert "CandidateData" not in instructions and "Provenance" not in instructions
    assert "鼻基底" in instructions and "不要猜测" in instructions
    url = user[1]["image_url"]["url"]
    assert base64.b64decode(url.removeprefix("data:image/png;base64,")).startswith(b"\x89PNG")
    assert context.provenance.prompt_version == result.draft.prompt_version
    assert context.provenance.prompt_version != provider.PROMPT_VERSION


@pytest.mark.parametrize("change", ["missing_region", "missing_field", "extra_region", "extra_field",
    "invalid_visibility", "empty_uncertainty", "bool_angle", "long_text", "control", "surrogate",
    "visible_without_description"])
def test_invalid_or_incomplete_drafts_fail_without_normal_defaults(reply, change):
    module = pilot()
    if change == "missing_region":
        del reply["C08"]
    elif change == "missing_field":
        del reply["B04"]["additional_view"]
    elif change == "extra_region":
        reply["SYNTHETIC-PRIVATE"] = deepcopy(reply["B04"])
    elif change == "extra_field":
        reply["B04"]["SYNTHETIC-PRIVATE"] = "data:image/png;base64,SYNTHETIC-PRIVATE"
    else:
        field, value = {
            "invalid_visibility": ("visibility", "正常"),
            "empty_uncertainty": ("uncertainty", "  "),
            "bool_angle": ("additional_view", True),
            "long_text": ("description", "x" * 513),
            "control": ("description", "SYNTHETIC-PRIVATE\n\x1b[31m"),
            "surrogate": ("description", "SYNTHETIC-PRIVATE\ud800"),
            "visible_without_description": ("description", ""),
        }[change]
        reply["B04"][field] = value
    before = deepcopy(reply)
    photos, adapter, context, calls = prepare(module, reply)
    with photos:
        result = adapter.execute(approve(adapter, photos, context))
    assert result.error_code == "MODEL_OUTPUT_INVALID" and result.draft is None
    assert reply == before and len(calls) == 1
    assert "SYNTHETIC-PRIVATE" not in repr(result) + module.format_summary(result)


def test_no_approval_no_send_and_single_permit_cannot_retry(reply):
    module = pilot()
    photos, adapter, context, calls = prepare(module, reply)
    with photos:
        with pytest.raises(provider.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            adapter.authorize(photos, context, processing_approved=True, transfer_approved=False)
        assert calls == []
        execution = approve(adapter, photos, context)
        assert adapter.execute(execution).draft is not None
        assert adapter.execute(execution).error_code == "EXECUTION_USED"
        with pytest.raises(provider.ProviderError, match="AUTHORIZATION_ALREADY_ISSUED"):
            approve(adapter, photos, context)
    assert len(calls) == 1


@pytest.mark.parametrize("action,expected,calls_expected", [
    ("cancel", "EXECUTION_CANCELLED", 1), ("revoke", "AUTHORIZATION_REVOKED", 1),
    ("timeout", "PROVIDER_TIMEOUT", 1), ("photo_mutation", "PHOTO_SET_INVALID", 0)])
def test_late_response_or_changed_photo_never_publishes_draft(reply, action, expected, calls_expected):
    module = pilot()
    now = [0.0]
    def wire(req):
        if action == "timeout":
            now[0] = 31.0
        else:
            getattr(execution, action)()
        return envelope(reply)
    photos, adapter, context, calls = prepare(module, reply, handler=wire, clock=lambda: now[0])
    with photos:
        execution = approve(adapter, photos, context)
        if action == "photo_mutation":
            photos._buffers[0][0] ^= 1
        result = adapter.execute(execution)
    assert result.error_code == expected and result.draft is None and len(calls) == calls_expected


def test_reject_real_transport_and_partial_region_request_before_send(reply):
    module = pilot()
    with httpx.HTTPTransport() as wire:
        with pytest.raises(provider.ProviderError, match="OFFLINE_TRANSPORT_REQUIRED"):
            module.ObservationPilotAdapter(config(provider), transport=wire)
    photos, adapter, context, calls = prepare(module, reply)
    with photos:
        changed = context.request.model_copy(deep=True)
        changed.requested_regions = ["B08"]
        with pytest.raises(provider.ProviderError, match="MODEL_INPUT_LIMIT"):
            adapter.create_context(photos, changed)
    assert calls == []


def test_text_and_wire_secrets_stay_in_memory_not_repr_summary_logs_or_disk(reply, caplog, capsys):
    module = pilot()
    marker = "SYNTHETIC-PRIVATE-REPLY"
    reply["B04"]["description"] = marker + " data:image/png;base64,PRIVATE"
    photos, adapter, context, calls = prepare(module, reply)
    active = [False]
    def no_writes(event, args):
        if active[0] and event == "open":
            mode, flags = args[1], args[2]
            assert not (isinstance(mode, str) and any(c in mode for c in "wax+"))
            assert not (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
    sys.addaudithook(no_writes)
    caplog.set_level(logging.DEBUG)
    try:
        active[0] = True
        with photos:
            result = adapter.execute(approve(adapter, photos, context))
        summary = module.format_summary(result)
        assert result.draft.regions[0].description.startswith(marker)
        print(summary)
    finally:
        active[0] = False
    output = capsys.readouterr()
    exposed = repr(result) + repr(result.draft) + repr(result.draft.regions) + summary + caplog.text + output.out + output.err
    for forbidden in (marker, "data:image", adapter.config.api_key.get_secret_value(), calls[0].content.decode()):
        assert forbidden not in exposed
    assert "未审阅" in summary and "真实调用：0" in summary


def test_demo_requires_manual_mock_confirmation_and_never_prints_raw_reply(monkeypatch, capsys):
    module = pilot()
    monkeypatch.setattr(builtins, "input", lambda prompt: "MOCK CONFIRM")
    assert module.main(["--demo"]) == 0
    output = capsys.readouterr()
    assert all(code in output.out for code in ("B04", "B07", "B08", "C08"))
    assert "真实调用：0" in output.out and "未审阅" in output.out and "data:image" not in output.out
    monkeypatch.setattr(builtins, "input", lambda prompt: "no")
    assert module.main(["--demo"]) == 2
    assert "REMOTE_NOT_AUTHORIZED" in capsys.readouterr().out


def test_cli_rejects_real_send_flags_without_reflecting_arguments(capsys):
    module = pilot()
    with pytest.raises(SystemExit) as caught:
        module.main(["--demo", "--send-real=SYNTHETIC-PRIVATE"])
    assert caught.value.code == 2
    assert "SYNTHETIC-PRIVATE" not in capsys.readouterr().err
