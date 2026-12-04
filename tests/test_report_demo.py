"""Only generated images and the existing strict Mock pipeline."""

from importlib import import_module

import pytest

from meijian_v2.face_pilot import PilotReport, format_summary
from meijian_v2.media import MediaError


def api():
    return import_module("meijian_v2.report_demo")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("demo must not access configuration, files or network")
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.getaddrinfo", forbidden)
    monkeypatch.setattr("meijian_v2.vision_provider.load_local_config", forbidden)
    monkeypatch.setattr("meijian_v2.face_pilot.load_selected_photo", forbidden)


@pytest.mark.parametrize("sample,status,error", [
    ("partial", "partial", None), ("needs_input", "needs_input", None),
    ("invalid", "failed", "MODEL_OUTPUT_INVALID"), ("failed", "failed", "PROVIDER_ERROR"),
])
def test_generated_sample_runs_through_strict_pipeline(sample, status, error):
    session = api().SyntheticReportSession(sample)
    photo = session.photo
    report = session.analyze(confirmed=True)
    assert type(report) is PilotReport and report.status == status and report.error_code == error
    assert not report.remote_api_called and report.data_kind == "offline_mock"
    assert set(report.regions) == {"B04", "B07", "B08", "C08"}
    text = format_summary(report)
    assert "仅Mock" in text and "实际真人效果未验证" in text
    if status == "partial":
        assert "候选观察：鼻尖" in text and "证据：P01" in text and "补拍：" in text
    else:
        assert "候选观察：" not in text
    with pytest.raises(MediaError):
        photo.read_bytes()
    with pytest.raises(ValueError, match="^REPORT_DEMO_INVALID$"):
        session.analyze(confirmed=True)


@pytest.mark.parametrize("confirmed", [False, None, 1, "true"])
def test_cancel_or_invalid_confirmation_never_executes_and_releases(monkeypatch, confirmed):
    session = api().SyntheticReportSession("partial")
    photo = session.photo
    monkeypatch.setattr(session._adapter, "execute", lambda *a: pytest.fail("not approved"))
    with pytest.raises(ValueError, match="^REPORT_DEMO_INVALID$"):
        session.analyze(confirmed=confirmed)
    with pytest.raises(MediaError):
        photo.read_bytes()


def test_close_is_terminal_and_idempotent():
    session = api().SyntheticReportSession("partial")
    photo = session.photo
    session.close()
    session.close()
    assert session._photos is None and session._context is None
    with pytest.raises(MediaError):
        photo.read_bytes()
    with pytest.raises(ValueError):
        session.analyze(confirmed=True)


def test_execution_exception_releases_media_without_echo(monkeypatch):
    session = api().SyntheticReportSession("partial")
    photo = session.photo
    def fail(*args):
        raise RuntimeError("PRIVATE-SYNTHETIC-ERROR")
    monkeypatch.setattr(session._adapter, "execute", fail)
    with pytest.raises(ValueError, match="^REPORT_DEMO_INVALID$") as caught:
        session.analyze(confirmed=True)
    assert caught.value.__context__ is None
    with pytest.raises(MediaError):
        photo.read_bytes()


@pytest.mark.parametrize("sample", ["PRIVATE.png", b"image", None, "completed", "remote"])
def test_only_predefined_sample_ids_are_accepted(sample):
    with pytest.raises(ValueError, match="^REPORT_DEMO_INVALID$"):
        api().SyntheticReportSession(sample)


def test_constructor_failure_closes_loaded_media(monkeypatch):
    from meijian_v2.media import load_photos
    from meijian_v2.probe_geometry import render_image
    module = api()
    owner = load_photos([render_image()])
    photo = owner.photos[0]
    monkeypatch.setattr(module, "load_photos", lambda *a: owner)
    def fail(*args):
        raise ValueError("PRIVATE")
    monkeypatch.setattr(module.OfflineVisionAdapter, "create_context", fail)
    with pytest.raises(ValueError, match="^REPORT_DEMO_INVALID$"):
        module.SyntheticReportSession("partial")
    assert not owner.is_open
    with pytest.raises(MediaError):
        photo.read_bytes()


def test_runtime_has_no_filesystem_writes_or_logging(monkeypatch, capsys, caplog):
    module = api()
    def forbidden(*args, **kwargs):
        pytest.fail("runtime must be in memory")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr("pathlib.Path.open", forbidden)
    session = module.SyntheticReportSession("partial")
    assert session.photo.read_bytes().startswith(b"\x89PNG")
    assert "partial" in format_summary(session.analyze(confirmed=True))
    assert capsys.readouterr().out == "" and caplog.text == ""
