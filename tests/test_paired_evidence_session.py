"""Bound photo viewing from synthetic files and MockTransport only."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest

from meijian_v2.structured_report import StructuredReportError
from meijian_v2.vision_provider import ProviderError
from test_paired_report_session import offline, pictures, prepare, paired_candidate


def view(session, result, *, code="C08", oid="SIDE_C08", pid="P02"):
    assert hasattr(session, "evidence_image"), "bound evidence image interface missing"
    return session.evidence_image(result, region_code=code, observation_id=oid, photo_id=pid)


def test_preview_is_bounded_2048_copy_of_actual_sent_image(pictures, monkeypatch):
    image = Image.new("RGB", (3000, 1000), "navy")
    image.paste("yellow", (0, 0, 300, 1000))
    image.save(pictures[1])
    image.close()
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        with BytesIO(session._photos.photos[1].read_bytes()) as data, Image.open(data) as image:
            expected = image.copy()
        expected.thumbnail((2048, 2048))
        preview = session.preview_image("P02")
        try:
            assert preview.size == (2048, 683), "preview detail is still limited to 900"
            assert preview.tobytes() == expected.tobytes()
        finally:
            preview.close()
            expected.close()
        result = session.execute_once(session.challenge)
        photo = view(session, result)
        try:
            assert photo.size == (2048, 683)
            photo.putpixel((0, 0), (255, 0, 0))
        finally:
            photo.close()
        with session.preview_image("P02") as other:
            assert other.getpixel((0, 0)) != (255, 0, 0)
        assert not session._photos.is_open and len(calls) == 1
    finally:
        session.close()
    assert not session._thumbnails


@pytest.mark.parametrize("code,oid,pid", [
    ("C08", "O_C08", "P02"), ("C08", "SIDE_C08", "P01"),
    ("B07", "SIDE_C08", "P02"), ("C08", "missing", "P02"),
    ("C08", "SIDE_C08", "FOREIGN"), ("B08", None, "P02"),
])
def test_region_union_does_not_authorize_another_observations_photo(pictures, monkeypatch, code, oid, pid):
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        result = session.execute_once(session.challenge)
        assert hasattr(session, "evidence_image"), "bound evidence image interface missing"
        with pytest.raises(StructuredReportError, match="^STRUCTURED_REPORT_INVALID$"):
            view(session, result, code=code, oid=oid, pid=pid)
        assert session.project(result).status == "partial" and len(calls) == 1
    finally:
        session.close()


@pytest.mark.parametrize("change", ["clone", "response", "request", "marker"])
def test_foreign_same_request_id_and_tampered_results_cannot_read(pictures, monkeypatch, change):
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        result = session.execute_once(session.challenge)
        if change == "clone":
            result = replace(result)
        elif change == "response":
            result._response.observations.clear()
        elif change == "request":
            result._request.photos[0].declared_view = "unknown"
        else:
            object.__setattr__(result, "remote_api_called", False)
        assert hasattr(session, "evidence_image"), "bound evidence image interface missing"
        with pytest.raises(StructuredReportError):
            view(session, result)
        assert len(calls) == 1
    finally:
        session.close()


def test_viewing_after_send_ttl_has_no_io_or_new_permission(pictures, monkeypatch):
    now = [0.0]
    session, calls, _ = prepare(pictures, monkeypatch, clock=lambda: now[0])
    try:
        result = session.execute_once(session.challenge)
        now[0] = 1000.0
        monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("view reread a file"))
        image = view(session, result)
        assert image.size == (400, 300)
        image.close()
        assert len(calls) == 1
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


def test_empty_candidate_has_region_evidence_and_no_observation_capability(pictures, monkeypatch):
    data = paired_candidate()
    data["observations"] = [o for o in data["observations"] if o["region_code"] != "B07"]
    data["regions"]["B07"].update(conclusion="no_candidate_returned", observation_ids=[])
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    try:
        result = session.execute_once(session.challenge)
        for pid in ("P01", "P02"):
            image = view(session, result, code="B07", oid=None, pid=pid)
            image.close()
        with pytest.raises(StructuredReportError):
            view(session, result, code="B07", oid="O_B07", pid="P01")
        assert len(calls) == 1
    finally:
        session.close()


def test_closed_session_and_failed_result_never_grant_evidence(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch)
    assert hasattr(session, "evidence_image"), "bound evidence image interface missing"
    result = session.execute_once("wrong phrase")
    with pytest.raises(StructuredReportError):
        view(session, result)
    session.close()
    with pytest.raises(ProviderError, match="^EXECUTION_CANCELLED$"):
        view(session, result)
    assert calls == []
