"""Core-01A: synthetic in-memory results and exact MockTransport only."""

from dataclasses import FrozenInstanceError, asdict, replace
from importlib import import_module, util
import json
import logging
import socket
import sys

import httpx
import pytest

from meijian_v2 import face_observation_pilot as pilot
from meijian_v2 import face_observation_remote as remote
from meijian_v2 import vision_provider as provider
from meijian_v2.media import load_photos
from meijian_v2.vision_contract import AnalysisRequest, Provenance
from test_face_pilot import cartoon, declarations
from test_vision_provider import config, envelope


def preview():
    assert util.find_spec("meijian_v2.observation_preview") is not None, "Core-01A projection missing"
    return import_module("meijian_v2.observation_preview")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("preview must not read configuration or use network")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)
    monkeypatch.setattr(remote, "load_local_config", forbidden)


@pytest.fixture
def draft():
    return pilot.ObservationDraft("P01", (
        pilot.RegionObservation("B04", "partial", "局部轮廓可见", "缺少侧面角度", "needed"),
        pilot.RegionObservation("B07", "clear", "轮廓可见", "不能据此判断内部结构", "not_needed"),
        pilot.RegionObservation("B08", "not_visible", "", "测试假定遮挡", "needed"),
        pilot.RegionObservation("C08", "unable_to_assess", "", "测试图无法判断", "unknown"),
    ))


def execute_mock(*, real_marker=False, error=None, cancel=False):
    reply = {code: dict(visibility="partial", description="合成候选", uncertainty="未核实", additional_view="unknown")
             for code in ("B04", "B07", "B08", "C08")}
    calls = []
    def wire(request):
        calls.append(request)
        return httpx.Response(503) if error else envelope(reply)
    cfg = config(provider, model_id="synthetic-history-model")
    with load_photos([cartoon()]) as photos:
        request = AnalysisRequest(schema_version="meijian.vision.v1",
            requested_regions=["B04", "B07", "B08", "C08"],
            photos=[dict(photo_id="P01", declared_view="unknown", declared_mirror="unknown")],
            declarations=declarations())
        if real_marker:
            # Exercise the real result wrapper, but the wire remains an exact MockTransport.
            class FakeWireAdapter(remote._ObservationRemoteAdapter):
                _remote = True

                def _new_transport(self, tls):
                    return httpx.MockTransport(wire)

            session = remote._ObservationRemoteSession(photos, config=cfg, request=request)
            adapter = FakeWireAdapter(cfg, photos)
            adapter._bound_instructions = session._instructions_snapshot
            context = session._context
            execution = provider._VisionAdapter.authorize(adapter, photos, context,
                processing_approved=True, transfer_approved=True)
            session._adapter, session._execution, session._confirmed = adapter, execution, True
        else:
            adapter = pilot.ObservationPilotAdapter(cfg, transport=httpx.MockTransport(wire))
            context = adapter.create_context(photos, request)
            execution = adapter.authorize(photos, context, processing_approved=True, transfer_approved=True)
        if cancel:
            execution.cancel()
        result = session.execute() if real_marker else adapter.execute(execution)
        source = context.provenance.model_copy(deep=True)
    return result, source, len(calls)


@pytest.mark.parametrize("real_marker,error,cancel", [
    (False, None, False), (False, True, False), (False, None, True),
    (True, None, False), (True, True, False), (True, None, True),
])
def test_observation_wrappers_preserve_execution_provenance(real_marker, error, cancel):
    result, source, calls = execute_mock(real_marker=real_marker, error=error, cancel=cancel)
    assert getattr(result, "provenance", None) == source, "result discarded backend provenance"
    assert result.provenance is not source
    assert result.remote_api_called is (real_marker and not cancel)
    assert calls == (0 if cancel else 1)
    assert result.error_code == ("EXECUTION_CANCELLED" if cancel else "PROVIDER_ERROR" if error else None)
    view = preview().project_observation_preview(result)
    assert view.provenance.requested_model == "synthetic-history-model"
    assert view.provenance.resolved_model_revision is None
    assert view.provenance.prompt_version == source.prompt_version
    assert view.provenance.preprocess_version == source.preprocess_version
    assert view.provenance.validator_version == source.validator_version
    assert view.remote_api_called is result.remote_api_called


def test_preview_keeps_visibility_and_additional_view_without_trusting_text(draft):
    view = preview().project_observation_preview(pilot.ObservationResult(draft))
    assert view.trust == "unreviewed_model_draft"
    assert view.evidence_status == "not_strictly_validated"
    assert view.status == "draft_available" and view.photo_id == "P01"
    assert [(r.region_code, r.status, r.visibility, r.additional_view) for r in view.regions] == [
        ("B04", "returned", "partial", "needed"), ("B07", "returned", "clear", "not_needed"),
        ("B08", "returned", "not_visible", "needed"), ("C08", "returned", "unable_to_assess", "unknown")]
    assert all(r.description is None and r.uncertainty is None and r.text_status == "hidden" for r in view.regions)
    assert "局部轮廓" not in json.dumps(asdict(view), ensure_ascii=False)
    assert view.provenance.requested_model is None and view.provenance.validator_version is None
    assert view.provenance.prompt_version == draft.prompt_version
    assert "不证明语义安全" in view.notice and "not_needed" in view.notice
    with pytest.raises(FrozenInstanceError):
        view.status = "completed"
    with pytest.raises(FrozenInstanceError):
        view.regions[0].visibility = "clear"


@pytest.mark.parametrize("wrapper", [pilot.ObservationResult, remote.RemoteObservationResult])
@pytest.mark.parametrize("error", [None, "PROVIDER_TIMEOUT", "MODEL_OUTPUT_INVALID", "EXECUTION_CANCELLED"])
def test_absent_result_is_not_normal_and_failures_never_suggest_retake(wrapper, error):
    view = preview().project_observation_preview(wrapper(error_code=error, remote_api_called=True))
    assert view.status == ("failed" if error else "no_result")
    assert view.error_code == error and view.remote_api_called is True and view.photo_id is None
    assert [r.status for r in view.regions] == ["failed" if error else "not_returned"] * 4
    assert all(r.visibility is None and r.additional_view is None and r.uncertainty is None
               and r.description is None and r.text_status == "not_available" for r in view.regions)


@pytest.mark.parametrize("code", sorted(provider.ERROR_CODES))
def test_every_existing_fixed_error_survives_projection(code):
    view = preview().project_observation_preview(remote.RemoteObservationResult(error_code=code))
    assert view.error_code == code and view.status == "failed"


@pytest.mark.parametrize("phase", ["preflight", "http_response_json", "api_envelope", "finish_reason",
    "assistant_message", "assistant_content_json", "candidate_contract", "candidate_graph"])
def test_fixed_failure_phase_survives_without_model_text(phase):
    view = preview().project_observation_preview(remote.RemoteObservationResult(
        error_code="MODEL_OUTPUT_INVALID", failure_phase=phase))
    assert view.failure_phase == phase


def test_opt_in_reuses_screen_policy_and_preserves_uncertainty(draft):
    view = preview().project_observation_preview(pilot.ObservationResult(draft), include_model_text=True)
    assert view.regions[0].description == "局部轮廓可见"
    assert view.regions[0].uncertainty == "缺少侧面角度"
    assert view.regions[2].description == ""
    assert all(r.text_status == "screened_unreviewed" for r in view.regions)
    assert view.trust == "unreviewed_model_draft" and "不证明语义安全" in view.notice
    assert "局部轮廓" not in repr(view) + repr(view.regions)


@pytest.mark.parametrize("text,hidden", [
    ("https://synthetic.invalid/photo.png", ()), ("路径为/secret.png", ()),
    ("c3lu.dGhl.dGlj.cGlj.dHVy.ZWJ5.dGVz.c3lu.dGhl.dGlj", ()),
    ("测试秘密标记", ("秘密标记",)),
])
def test_screened_preview_hides_sensitive_patterns(draft, text, hidden):
    item = replace(draft.regions[0], description=text, uncertainty=text)
    source = replace(draft, regions=(item, *draft.regions[1:]))
    view = preview().project_observation_preview(pilot.ObservationResult(source),
        include_model_text=True, hidden_text=hidden)
    assert view.regions[0].description.startswith("[已隐藏")
    assert view.regions[0].uncertainty.startswith("[已隐藏")
    assert source.regions[0].description == text  # no silent source repair


def test_screen_hygiene_does_not_establish_medical_semantic_safety(draft):
    text = "建议注射治疗"  # Synthetic counterexample: existing screen policy may pass this prose.
    item = replace(draft.regions[0], description=text)
    view = preview().project_observation_preview(pilot.ObservationResult(
        replace(draft, regions=(item, *draft.regions[1:]))), include_model_text=True)
    assert view.regions[0].description == text
    assert view.regions[0].text_status == "screened_unreviewed"
    assert view.trust == "unreviewed_model_draft" and "不证明语义安全" in view.notice


@pytest.mark.parametrize("kind", ["missing_region", "duplicate_region", "foreign_region", "bad_visibility",
    "bad_view", "empty_description", "invisible_description", "empty_uncertainty", "long_text", "control",
    "surrogate", "photo_id", "prompt", "error_with_draft", "unknown_error", "unknown_phase",
    "phase_without_error", "integer_call_flag", "dict", "bare_draft"])
def test_malformed_or_contradictory_input_fails_with_fixed_code(draft, kind):
    module = preview()
    first = draft.regions[0]
    if kind == "missing_region":
        draft = replace(draft, regions=draft.regions[:-1])
    elif kind == "duplicate_region":
        draft = replace(draft, regions=(*draft.regions[:-1], first))
    elif kind in {"photo_id", "prompt"}:
        draft = replace(draft, **{"photo_id" if kind == "photo_id" else "prompt_version": "SYNTHETIC / PRIVATE"})
    elif kind in {"foreign_region", "bad_visibility", "bad_view", "empty_description", "invisible_description",
                  "empty_uncertainty", "long_text", "control", "surrogate"}:
        change = {
            "foreign_region": dict(region_code="SYNTHETIC-PRIVATE"), "bad_visibility": dict(visibility="normal"),
            "bad_view": dict(additional_view=True), "empty_description": dict(description=""),
            "invisible_description": dict(visibility="not_visible"), "empty_uncertainty": dict(uncertainty=""),
            "long_text": dict(description="x" * 513), "control": dict(description="PRIVATE\n"),
            "surrogate": dict(description="PRIVATE\ud800"),
        }[kind]
        draft = replace(draft, regions=(replace(first, **change), *draft.regions[1:]))
    value = remote.RemoteObservationResult(draft)
    if kind == "error_with_draft":
        value = replace(value, error_code="PROVIDER_TIMEOUT")
    elif kind == "unknown_error":
        value = remote.RemoteObservationResult(error_code="SYNTHETIC-PRIVATE")
    elif kind == "unknown_phase":
        value = remote.RemoteObservationResult(error_code="MODEL_OUTPUT_INVALID", failure_phase="SYNTHETIC-PRIVATE")
    elif kind == "phase_without_error":
        value = replace(value, failure_phase="candidate_graph")
    elif kind == "integer_call_flag":
        value = replace(value, remote_api_called=1)
    elif kind == "dict":
        value = dict(draft=draft, requested_model="trusted")
    elif kind == "bare_draft":
        value = draft
    with pytest.raises(module.ObservationPreviewError, match="^OBSERVATION_PREVIEW_INVALID$") as caught:
        module.project_observation_preview(value, include_model_text=True)
    assert caught.value.__cause__ is None and "PRIVATE" not in str(caught.value)


def test_history_versions_are_not_replaced_by_current_constants(draft):
    module = preview()
    source = Provenance(requested_model="synthetic-old-model", resolved_model_revision=None,
        prompt_version="history.prompt.v0", preprocess_version="history.pre.v0", validator_version="history.val.v0")
    draft = replace(draft, prompt_version="history.prompt.v0")
    result = remote.RemoteObservationResult(draft, provenance=source)
    view = module.project_observation_preview(result)
    source.requested_model = "changed-after-projection"
    assert view.provenance.requested_model == "synthetic-old-model"
    assert view.provenance.prompt_version == "history.prompt.v0"
    with pytest.raises(FrozenInstanceError):
        view.provenance.requested_model = "trusted"
    with pytest.raises(module.ObservationPreviewError):
        module.project_observation_preview(replace(result, draft=replace(draft, prompt_version=pilot.PROMPT_VERSION)))
    with pytest.raises(TypeError):
        module.project_observation_preview(result, provenance=source)


@pytest.mark.parametrize("change", ["invalid_model", "dict_source", "wrong_prompt"])
def test_invalid_or_mismatched_backend_provenance_cannot_escape(draft, change):
    module = preview()
    source = Provenance(requested_model="synthetic", resolved_model_revision=None,
        prompt_version=draft.prompt_version, preprocess_version="synthetic.pre.v1", validator_version="synthetic.val.v1")
    if change == "invalid_model":
        source.requested_model = "SYNTHETIC / PRIVATE"
    elif change == "wrong_prompt":
        source.prompt_version = "other.prompt.v0"
    else:
        source = source.model_dump()
    with pytest.raises(module.ObservationPreviewError, match="^OBSERVATION_PREVIEW_INVALID$"):
        module.project_observation_preview(remote.RemoteObservationResult(draft, provenance=source))


def test_interrupted_terminal_result_preserves_existing_source(monkeypatch, tmp_path):
    from test_face_observation_remote import terminal
    photo = tmp_path / "synthetic-core01a.png"
    photo.write_bytes(cartoon())
    captured = []
    original = remote.format_summary
    def summary(result):
        captured.append(result)
        return original(result)
    def interrupted(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(remote, "format_summary", summary)
    code, calls, options, sessions, output, reads = terminal(
        remote, monkeypatch, photo, {}, handler=interrupted)
    assert code == 1 and len(calls) == 1
    assert captured[0].error_code == "EXECUTION_CANCELLED" and captured[0].remote_api_called is True
    assert captured[0].provenance == sessions[0]._context.provenance
    assert captured[0].provenance is not sessions[0]._context.provenance
    view = preview().project_observation_preview(captured[0])
    assert view.status == "failed" and view.provenance.prompt_version == remote.PROMPT_VERSION


def test_projection_has_no_io_logs_or_source_mutation(draft, caplog, capsys):
    module = preview()
    source = pilot.ObservationResult(draft)
    before = asdict(source)
    active = [True]
    def audit(event, args):
        if active[0] and (event == "open" or event.startswith("socket.") or event.startswith("subprocess.")):
            raise AssertionError("projection attempted IO")
    sys.addaudithook(audit)
    caplog.set_level(logging.DEBUG)
    try:
        module.project_observation_preview(source)
        module.project_observation_preview(source, include_model_text=True)
        assert asdict(source) == before
    finally:
        active[0] = False
    output = capsys.readouterr()
    assert output.out == output.err == caplog.text == ""
