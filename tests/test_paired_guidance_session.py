"""Actual bound pair guidance access, fake provider and generated images only."""

from dataclasses import replace

import pytest

from meijian_v2.structured_report import StructuredReportError
from test_paired_report_session import offline, pictures, prepare
from test_vision_provider import envelope


def test_guidance_is_read_only_and_does_not_send_or_change_evidence(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        result = session.execute_once(session.challenge)
        before = result._response.model_dump()
        assert hasattr(session, 'project_guidance'), 'bound guidance accessor missing'
        guidance = session.project_guidance(result)
        assert guidance == session.project_guidance(result)
        assert guidance.request_id == result.request_id and guidance.items
        assert result._response.model_dump() == before and len(calls) == 1
        assert all(p.orientation_status == 'unknown' for p in result._response.photos)
        assert not session._photos.is_open
        object.__setattr__(guidance.items[0].basis, 'source', 'PRIVATE')
        fresh = session.project_guidance(result)
        assert fresh.items[0].basis.source != 'PRIVATE'
        assert len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize('damage', ['foreign', 'close', 'redundant_goal', 'version', 'response'])
def test_guidance_requires_actual_untampered_live_result(pictures, monkeypatch, damage):
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        result = session.execute_once(session.challenge)
        assert hasattr(session, 'project_guidance'), 'bound guidance accessor missing'
        if damage == 'foreign':
            result = replace(result)
        elif damage == 'close':
            session.close()
        elif damage == 'redundant_goal':
            object.__setattr__(session._retake_plan, 'items', session._retake_plan.items[1:])
        elif damage == 'version':
            object.__setattr__(session._retake_plan, 'version', 'PRIVATE')
        else:
            result._response.observations.clear()
        with pytest.raises(StructuredReportError):
            session.project_guidance(result)
        assert len(calls) == 1
    finally:
        session.close()


def test_failed_candidate_cannot_be_used_as_photo_guidance(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, handler=lambda req: envelope({}))
    try:
        result = session.execute_once(session.challenge)
        assert result.error_code == 'MODEL_OUTPUT_INVALID'
        assert hasattr(session, 'project_guidance'), 'bound guidance accessor missing'
        guidance = session.project_guidance(result)
        assert guidance.items == () and guidance.status == 'failed'
        assert '不是照片不足' in guidance.notice_text and session._retake_plan is None
        assert len(calls) == 1
    finally:
        session.close()


def test_unexecuted_prepared_session_cannot_publish_guidance(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        assert hasattr(session, 'project_guidance'), 'bound guidance accessor missing'
        with pytest.raises(StructuredReportError):
            session.project_guidance(None)
        assert calls == []
    finally:
        session.close()
