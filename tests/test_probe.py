"""Synthetic-only probe preparation: no real config, network or image files."""

from dataclasses import asdict
from importlib import import_module
import io
import json
import socket

import pytest
from PIL import Image


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("probe tests must never connect")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def test_preview_is_default_zero_calls_and_does_not_read_config(monkeypatch):
    probe = import_module("meijian_v2.probe")
    def forbidden():
        pytest.fail("default preview must not read .env")
    monkeypatch.setattr(probe, "load_local_config", forbidden)
    result = probe.prepare_probe()
    assert result.mode == "preview"
    assert result.network_allowed is False
    assert result.remote_api_calls == 0
    assert result.mock_transport_calls == 0
    assert result.planned_model_calls == 1
    assert result.max_retries == 0
    assert result.config_source == "synthetic_placeholder"
    assert result.endpoint == "https://mock.invalid/chat/completions"
    assert result.compatibility == "unverified"
    assert result.resolved_model_revision is None
    assert 0 < result.request_bytes <= 16_777_216


def test_synthetic_image_has_known_geometry_and_no_metadata():
    probe = import_module("meijian_v2.probe")
    raw = probe.synthetic_image()
    with Image.open(io.BytesIO(raw)) as image:
        assert image.format == "PNG"
        assert image.mode == "RGB"
        assert image.size == (320, 256)
        assert image.getpixel((0, 0)) == (255, 255, 255)
        assert image.getpixel((64, 64)) == (255, 0, 0)
        assert image.getpixel((240, 128)) == (0, 0, 255)
        assert not image.info and not image.getexif()


def test_mock_makes_one_fake_call_through_authorization_and_geometry_validation(monkeypatch):
    probe = import_module("meijian_v2.probe")
    original = probe.validate_authorization
    validations = []
    def validate(context, *, remote):
        validations.append((context.authorization.processing_approved,
                            context.authorization.transfer_approved, context.remote_api_called))
        return original(context, remote=remote)
    monkeypatch.setattr(probe, "validate_authorization", validate)
    result = probe.prepare_probe(run_mock=True)
    assert result.mode == "mock"
    assert result.remote_api_calls == 0
    assert result.mock_transport_calls == 1
    assert result.probe_status == "visual_passed"
    assert result.compatibility == "unverified"
    assert validations == [(True, True, False)]


def test_summary_shows_endpoint_content_count_and_cost_risk_without_payloads():
    probe = import_module("meijian_v2.probe")
    from meijian_v2.vision_provider import ProviderConfig
    key = "".join(chr(i) for i in range(65, 91))
    config = ProviderConfig(endpoint="https://relay.invalid:8443/custom/path", api_key=key,
                            model_id="synthetic-mock-model")
    result = probe.prepare_probe(config=config, run_mock=True)
    summary = probe.format_summary(result)
    assert result.endpoint == "https://relay.invalid:8443/custom/path"
    assert result.config_source == "explicit_backend_config"
    assert result.model_id == "synthetic-mock-model"
    assert result.protocol == "chat_completions"
    assert "https://relay.invalid:8443/custom/path" in summary
    for text in ("PNG", "Base64", "提示词", "元数据", "真实调用：0", "Mock调用：1",
                 "规划上限：1", "可能计费", "价格未知", "兼容性未验证"):
        assert text in summary
    exposed = summary + repr(result) + json.dumps(asdict(result))
    assert key not in exposed
    assert "data:image" not in exposed
    assert "observations" not in exposed
    assert "photos" not in exposed


@pytest.mark.parametrize("args,mock_calls", [([], 0), (["--mock"], 1)])
def test_cli_default_and_mock_modes_are_offline(args, mock_calls, capsys):
    probe = import_module("meijian_v2.probe")
    assert probe.main(args) == 0
    output = capsys.readouterr().out
    assert "网络：禁止" in output
    assert "真实调用：0" in output
    assert f"Mock调用：{mock_calls}" in output
    assert "未读取.env" in output


def test_config_load_is_explicit_and_still_never_grants_network(monkeypatch, capsys):
    probe = import_module("meijian_v2.probe")
    from meijian_v2.vision_provider import ProviderConfig
    loads = []
    config = ProviderConfig(endpoint="https://configured.invalid/complete/path",
                          api_key="".join(chr(i) for i in range(65, 91)), model_id="synthetic-mock-model")
    monkeypatch.setattr(probe, "load_local_config", lambda: loads.append(True) or config)
    assert probe.main(["--load-local-config"]) == 0
    assert loads == [True]
    output = capsys.readouterr().out
    assert "https://configured.invalid/complete/path" in output
    assert "真实调用：0" in output and "Mock调用：0" in output
    assert config.api_key.get_secret_value() not in output


@pytest.mark.parametrize("args", [["--allow-remote"], ["--execute"], ["--image", "person.png"],
                                 ["--endpoint", "https://unapproved.invalid"], ["--calls", "2"],
                                 ["--load"]])
def test_cli_rejects_remote_switch_photos_endpoint_and_call_overrides(args, capsys):
    probe = import_module("meijian_v2.probe")
    with pytest.raises(SystemExit) as error:
        probe.main(args)
    assert error.value.code == 2
    assert "person.png" not in capsys.readouterr().err


def test_missing_config_prints_only_stable_code(monkeypatch, capsys):
    probe = import_module("meijian_v2.probe")
    from meijian_v2.vision_provider import ProviderError
    def missing():
        raise ProviderError("MODEL_NOT_CONFIGURED")
    monkeypatch.setattr(probe, "load_local_config", missing)
    assert probe.main(["--load-local-config"]) == 1
    output = capsys.readouterr()
    assert output.err.strip() == "MODEL_NOT_CONFIGURED"
    assert not output.out


def test_probe_does_not_write_images_requests_or_responses(monkeypatch):
    probe = import_module("meijian_v2.probe")
    def forbidden(*args, **kwargs):
        pytest.fail("probe must not open or save image/payload files")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    assert probe.prepare_probe(run_mock=True).mock_transport_calls == 1


def test_mock_invalid_geometry_is_a_redacted_failure(monkeypatch, capsys):
    probe = import_module("meijian_v2.probe")
    marker = "UNTRUSTED-MOCK-ORIGINAL"
    monkeypatch.setattr(probe, "_mock_geometry_response", lambda: {"diagnosis": marker})
    assert probe.main(["--mock"]) == 1
    output = capsys.readouterr()
    assert "API/协议请求失败：MODEL_OUTPUT_INVALID" in output.out
    assert not output.err
    assert marker not in output.out + output.err


def test_preview_uses_existing_full_request_budget(monkeypatch, capsys):
    probe = import_module("meijian_v2.probe")
    provider = import_module("meijian_v2.vision_provider")
    monkeypatch.setattr(provider, "MAX_REQUEST_BYTES", 1)
    assert probe.main([]) == 1
    output = capsys.readouterr()
    assert output.err.strip() == "REQUEST_TOO_LARGE"
    assert not output.out
