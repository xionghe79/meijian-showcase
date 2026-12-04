"""GUI permission boundary with generated files and an in-process wire only."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib import import_module, util
from threading import Event
import pickle
import socket

import httpx
import pytest

from meijian_v2 import vision_provider as provider
from meijian_v2.vision_contract import Declarations
from test_face_pilot import cartoon
from test_vision_provider import config, envelope


def api():
    assert util.find_spec("meijian_v2.observation_experiment_session") is not None, "GUI session missing"
    return import_module("meijian_v2.observation_experiment_session")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("live IO forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "SYNTHETIC-PRIVATE.png"
    path.write_bytes(cartoon())
    return path


def prepare(photo, monkeypatch, handler=None, **kwargs):
    module = api()
    calls, options = [], []
    draft = {r: dict(visibility="partial", description="合成局部轮廓", uncertainty="合成图不能证明效果",
                    additional_view="unknown") for r in ("B04", "B07", "B08", "C08")}
    def wire(request):
        calls.append(request)
        return handler(request) if handler else envelope(draft)
    def factory(**kw):
        options.append(kw)
        return httpx.MockTransport(wire)
    monkeypatch.setattr(module.httpx, "HTTPTransport", factory)
    declarations = Declarations(processing_consent=True, transfer_consent=True, adult_confirmed=True,
        photo_source="self", same_person_same_session=True)
    session = module._GuiObservationSession(photo, declarations=declarations,
        view="unknown", mirror="unknown", config=config(provider, model_id="DeepSeek-V4.1-Flash"), **kwargs)
    return session, calls, options


def test_prepare_is_local_and_thumbnail_survives_single_send(photo, monkeypatch):
    session, calls, options = prepare(photo, monkeypatch)
    image = session.preview_image()
    assert max(image.size) <= 900 and calls == options == []
    assert session.confirmation.photo_count == 1 and "unknown" in session.confirmation.fee_notice
    result = session.execute_once(session.challenge)
    assert result.error_code is None and result.remote_api_called is True and len(calls) == 1
    assert not session._session._photos.is_open
    assert session.preview_image().size == image.size
    assert session.project(result).regions[0].description is None
    assert session.project(result, include_model_text=True).regions[0].description == "合成局部轮廓"
    opts = options[0]
    assert opts["retries"] == 0 and opts["trust_env"] is False and opts["verify"].check_hostname
    assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
    assert len(calls) == 1
    session.close()
    image.close()


@pytest.mark.parametrize("change", ["wrong", "expired", "cancel", "config", "metadata", "pixels"])
def test_changed_or_cancelled_confirmation_never_sends(photo, monkeypatch, change):
    now = [0.0]
    session, calls, options = prepare(photo, monkeypatch, clock=lambda: now[0])
    phrase = session.challenge
    if change == "wrong":
        phrase = "wrong"
    elif change == "expired":
        now[0] = 120.0
    elif change == "cancel":
        session.cancel()
    elif change == "config":
        session._session._adapter.config = replace(session._session._adapter.config, timeout_seconds=31)
    elif change == "metadata":
        session._session._context.request.photos[0].declared_view = "front"
    else:
        session._session._photos._buffers[0][0] ^= 1
    result = session.execute_once(phrase)
    assert result.error_code is not None and not result.remote_api_called and calls == options == []
    session.close()


def test_double_click_and_close_during_send_have_one_admission(photo, monkeypatch):
    entered, release = Event(), Event()
    def response(request):
        entered.set()
        assert release.wait(5)
        return httpx.Response(500)
    session, calls, _ = prepare(photo, monkeypatch, response)
    phrase = session.challenge
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(session.execute_once, phrase)
        assert entered.wait(5)
        assert session.execute_once(phrase).error_code == "EXECUTION_USED"
        session.close()
        release.set()
        result = pending.result(5)
    assert result.error_code == "EXECUTION_CANCELLED" and result.remote_api_called
    assert len(calls) == 1 and not session._session._photos.is_open
    session.close()


def test_rejected_second_click_does_not_cancel_first_result(photo, monkeypatch):
    entered, release = Event(), Event()
    draft = {r: dict(visibility="partial", description="合成轮廓", uncertainty="仅为测试",
                    additional_view="unknown") for r in ("B04", "B07", "B08", "C08")}
    def response(request):
        entered.set()
        assert release.wait(5)
        return envelope(draft)
    session, calls, _ = prepare(photo, monkeypatch, response)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(session.execute_once, session.challenge)
        assert entered.wait(5)
        duplicate = session.execute_once(session.challenge)
        release.set()
        result = pending.result(5)
    assert duplicate.error_code == "EXECUTION_USED" and duplicate.remote_api_called
    assert result.error_code is None and result.draft is not None and len(calls) == 1
    session.close()


def test_preflight_rejection_preserves_known_provenance(photo, monkeypatch):
    session, calls, _ = prepare(photo, monkeypatch)
    result = session.execute_once("wrong")
    assert result.provenance.requested_model == "DeepSeek-V4.1-Flash"
    assert calls == []
    session.close()


@pytest.mark.parametrize("status,want", [(500, "PROVIDER_ERROR"), (200, "MODEL_OUTPUT_INVALID")])
def test_failure_has_fixed_code_and_releases_media(photo, monkeypatch, status, want, capsys, caplog):
    session, calls, _ = prepare(photo, monkeypatch,
        lambda request: httpx.Response(status, content=b"SYNTHETIC-SECRET"))
    result = session.execute_once(session.challenge)
    assert result.error_code == want and result.draft is None and len(calls) == 1
    assert not session._session._photos.is_open
    assert "SYNTHETIC-SECRET" not in capsys.readouterr().out + caplog.text
    session.close()


def test_invalid_declarations_rejected_before_photo_read(photo, monkeypatch):
    module = api()
    monkeypatch.setattr(module, "load_selected_photo", lambda *a: pytest.fail("must not read"))
    with pytest.raises(provider.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
        module._GuiObservationSession(photo, declarations=Declarations(), view="unknown", mirror="unknown",
            config=config(provider, model_id="DeepSeek-V4.1-Flash"))


def test_closed_session_has_no_preview_and_is_not_serializable(photo, monkeypatch):
    session, calls, _ = prepare(photo, monkeypatch)
    with pytest.raises(TypeError):
        pickle.dumps(session)
    session.close()
    session.close()
    with pytest.raises(provider.ProviderError, match="EXECUTION_CANCELLED"):
        session.preview_image()
    assert calls == [] and session._hidden_text == ()
