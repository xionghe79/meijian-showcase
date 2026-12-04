"""Actual strict pipeline and GUI single-use permission; generated images/Mock only."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib import import_module, util
import json
import socket
from threading import Event

import httpx
import pytest

from meijian_v2 import vision_provider as provider
from meijian_v2.report_demo import _candidate
from meijian_v2.vision_contract import Declarations
from test_face_pilot import cartoon
from test_vision_provider import config, envelope


def api():
    assert util.find_spec("meijian_v2.structured_report_session") is not None, "structured session missing"
    return import_module("meijian_v2.structured_report_session")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("real IO forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "SYNTHETIC-PRIVATE.png"
    path.write_bytes(cartoon())
    return path


def prepare(photo, monkeypatch, *, handler=None, clock=None, candidate=None):
    module = api()
    calls, options = [], []
    def wire(request):
        calls.append(request)
        return handler(request) if handler else envelope(candidate if candidate is not None else _candidate("partial"))
    def factory(**kw):
        options.append(kw)
        return httpx.MockTransport(wire)
    monkeypatch.setattr(httpx, "HTTPTransport", factory)
    decl = Declarations(processing_consent=True, transfer_consent=True, adult_confirmed=True,
        same_person_same_session=True, photo_source="self")
    kwargs = {} if clock is None else {"clock": clock}
    session = module._GuiStructuredReportSession(photo, declarations=decl, view="unknown", mirror="unknown",
        config=config(provider, model_id="DeepSeek-V4.1-Flash"), **kwargs)
    return session, calls, options


def test_confirmed_strict_run_has_new_prompt_bound_report_and_original_closed(photo, monkeypatch):
    session, calls, options = prepare(photo, monkeypatch)
    assert calls == options == [] and session.confirmation.photo_count == 1
    assert session.confirmation.purpose == "single_structured_face_report"
    sender = session._sender
    result = session.execute_once(session.challenge)
    assert result.error_code is None and result.status == "partial" and result.remote_api_called
    assert not sender._photos.is_open and len(calls) == 1
    body = json.loads(calls[0].content)
    system = body['messages'][0]['content']
    assert "CandidateData" in system and "supported_features" in system and "no_candidate_returned" in system
    assert "不要把阴影" in system and "单张正面" in system
    assert result.provenance.prompt_version == "meijian.report.prompt.v1"
    view = session.project(result)
    assert view.status == "partial" and "4个部位有候选观察" in view.overview
    assert "P01" in view.regions[0].text and "鼻翼根部" in view.regions[0].text
    assert options[0]['retries'] == 0 and options[0]['verify'].check_hostname and not options[0]['trust_env']
    image = session.preview_image()
    assert max(image.size) <= 900
    image.close()
    session.close()


@pytest.mark.parametrize("change", ["wrong", "expired", "closed", "photo", "metadata", "config", "prompt"])
def test_changed_binding_or_missing_confirmation_never_opens_transport(photo, monkeypatch, change):
    now = [0.0]
    session, calls, options = prepare(photo, monkeypatch, clock=lambda: now[0])
    phrase = session.challenge
    if change == "wrong":
        phrase = "wrong"
    elif change == "expired":
        now[0] = 120
    elif change == "closed":
        session.close()
    elif change == "photo":
        session._sender._photos._buffers[0][0] ^= 1
    elif change == "metadata":
        session._sender._context.request.photos[0].declared_view = "front"
    elif change == "config":
        session._sender._adapter.config = replace(session._sender._adapter.config, timeout_seconds=31)
    else:
        monkeypatch.setattr(api(), "REPORT_RULES", "changed")
    result = session.execute_once(phrase)
    assert result.error_code is not None and not result.remote_api_called and calls == options == []
    session.close()


def test_repeated_click_does_not_cancel_inflight_original(photo, monkeypatch):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(_candidate("partial"))
    session, calls, _ = prepare(photo, monkeypatch, handler=handler)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(session.execute_once, session.challenge)
        assert entered.wait(5)
        duplicate = session.execute_once(session.challenge)
        release.set()
        original = pending.result(5)
    assert duplicate.error_code == "EXECUTION_USED" and duplicate.remote_api_called
    assert original.error_code is None and len(calls) == 1
    assert session.project(original).status == "partial"
    session.close()


def test_close_while_sent_drops_publication_but_retains_call_marker(photo, monkeypatch):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(_candidate("partial"))
    session, calls, _ = prepare(photo, monkeypatch, handler=handler)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(session.execute_once, session.challenge)
        assert entered.wait(5)
        session.close()
        release.set()
        result = pending.result(5)
    assert result.error_code == "EXECUTION_CANCELLED" and result.remote_api_called and len(calls) == 1
    with pytest.raises(ValueError):
        session.project(result)


def test_admission_racing_with_close_preserves_final_call_marker(photo, monkeypatch):
    at_factory, allow_admission, at_wire, allow_response = Event(), Event(), Event(), Event()
    def handler(request):
        at_wire.set()
        assert allow_response.wait(5)
        return envelope(_candidate("partial"))
    session, calls, _ = prepare(photo, monkeypatch, handler=handler)
    factory = httpx.HTTPTransport
    def paused_factory(**kw):
        at_factory.set()
        assert allow_admission.wait(5)
        return factory(**kw)
    monkeypatch.setattr(httpx, "HTTPTransport", paused_factory)
    close_sender = session._sender.close
    def close_after_admission():
        allow_admission.set()
        assert at_wire.wait(5)
        close_sender()
    monkeypatch.setattr(session._sender, "close", close_after_admission)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(session.execute_once, session.challenge)
        assert at_factory.wait(5)
        try:
            session.close()
        finally:
            allow_response.set()
        result = pending.result(5)
    assert len(calls) == 1 and result.error_code == "EXECUTION_CANCELLED"
    assert result.remote_api_called is True and session.remote_api_called is True


@pytest.mark.parametrize("kind,want", [("service", "PROVIDER_ERROR"), ("invalid", "MODEL_OUTPUT_INVALID"),
    ("graph", "MODEL_OUTPUT_INVALID"), ("draft", "MODEL_OUTPUT_INVALID")])
def test_failures_have_no_observations_retake_or_raw_text(photo, monkeypatch, kind, want):
    candidate = _candidate("invalid" if kind == "graph" else "partial")
    if kind == "draft":
        candidate = {c: dict(visibility="clear", description="PRIVATE-TREATMENT", uncertainty="PRIVATE",
            additional_view="unknown") for c in ("B04", "B07", "B08", "C08")}
    handler = (lambda req: httpx.Response(503, content=b"PRIVATE-UPSTREAM")) if kind == "service" else (
        (lambda req: httpx.Response(200, content=b"PRIVATE-UPSTREAM")) if kind == "invalid" else None)
    session, calls, _ = prepare(photo, monkeypatch, handler=handler, candidate=candidate)
    result = session.execute_once(session.challenge)
    report = session.project(result)
    assert report.status == "failed" and report.error_code == want and len(calls) == 1
    assert all("补拍：" not in r.text and "可见候选：" not in r.text for r in report.regions)
    assert "PRIVATE" not in report.full_text and report.remote_api_called
    session.close()


@pytest.mark.parametrize("kind,category,location", [
    ("missing", "missing_field", "CandidatePhoto.face_count"),
    ("enum", "invalid_enum", "Observation.appearance"),
    ("relation", "internal_relation", "RegionResult"),
    ("extra", "extra_field", "CandidateData"),
])
def test_contract_diagnostic_reaches_report_without_candidate_values(
        photo, monkeypatch, caplog, capsys, kind, category, location):
    candidate = _candidate("partial")
    if kind == "missing":
        del candidate["photos"][0]["face_count"]
    elif kind == "enum":
        candidate["observations"][0]["appearance"] = "PRIVATE-CANDIDATE"
    elif kind == "relation":
        candidate["regions"]["B04"]["observation_ids"] = []
    else:
        candidate["PRIVATE-CANDIDATE"] = {"category": "PRIVATE-VALUE"}
    session, calls, _ = prepare(photo, monkeypatch, candidate=candidate)
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.failure_phase == "candidate_contract" and result.error_code == "MODEL_OUTPUT_INVALID"
        assert report.status == "failed" and report.remote_api_called and len(calls) == 1
        assert f"候选契约诊断：{category}；位置：{location}" in report.full_text
        output = capsys.readouterr()
        exposed = report.full_text + caplog.text + output.out + output.err
        for private in ("PRIVATE-CANDIDATE", "PRIVATE-VALUE", str(photo), "data:image", "input_value"):
            assert private not in exposed
        assert all("可见候选：" not in r.text and "补拍：" not in r.text for r in report.regions)
    finally:
        session.close()


def test_mutated_contract_diagnostic_cannot_republish(photo, monkeypatch):
    candidate = _candidate("partial")
    del candidate["photos"][0]["face_count"]
    session, calls, _ = prepare(photo, monkeypatch, candidate=candidate)
    try:
        result = session.execute_once(session.challenge)
        object.__setattr__(result.contract_diagnostic, "location", "PRIVATE-MUTATED")
        with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
            session.project(result)
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("change", ["clone", "response", "request", "version", "remote_flag"])
def test_external_or_modified_result_cannot_publish(photo, monkeypatch, change):
    session, _, _ = prepare(photo, monkeypatch)
    result = session.execute_once(session.challenge)
    if change == "clone":
        result = replace(result)
    elif change == "response":
        result._response.observations[0].appearance = "flat"
    elif change == "request":
        result._request.photos[0].declared_view = "front"
    elif change == "version":
        result.provenance.prompt_version = "forged"
    else:
        result = replace(result, remote_api_called=False)
    with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
        session.project(result)
    session.close()
