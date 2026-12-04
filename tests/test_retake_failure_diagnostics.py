"""First rejected retake metadata only; synthetic requests and fake wire."""

from contextlib import closing
from dataclasses import astuple

import pytest

from test_paired_report_session import pictures, offline, prepare, inject_backend_candidate
from test_paired_retake_consistency import sample, suggest


def invalid_retake(*, photo=False, reverse=False):
    data = sample()
    profile = data["photos"][1]["region_checks"]["B07"]
    profile["supported_features"][1]["features"].remove("transition")
    suggest(data, "B07", "nasal_bridge", "right_profile" if photo else "right_oblique")
    if photo:
        profile.update(visibility="partial", reason_codes=["missing_view"])
        data["photos"][1]["retake_requirements"] = [dict(region_code="B07", subregion="nasal_bridge",
            required_view="right_oblique", action_code="add_view")]
    if reverse:
        data["photos"].reverse()
    return data


@pytest.mark.parametrize("photo,reverse", [(False, False), (True, False), (True, True)])
def test_rejected_item_and_gap_are_available_without_retaining_candidate(
        pictures, monkeypatch, caplog, capsys, photo, reverse):
    data = invalid_retake(photo=photo, reverse=reverse)
    inject_backend_candidate(monkeypatch, data)
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and result.contract_diagnostic.location == "backend_retake_plan"
        detail = getattr(result.contract_diagnostic, "retake_context", None)
        assert detail is not None
        assert astuple(detail) == ("B07", "nasal_bridge", "right_oblique", "add_view",
            "photo" if photo else "region", "P02" if photo else None, (("nasal_bridge", "transition"),))
        for token in ("部位：B07", "子区域：nasal_bridge", "建议视角：right_oblique", "动作：add_view", "transition"):
            assert token in report.full_text
        assert result._response is None and report.status == "failed"
        assert all(not r.observations for r in report.regions)
    output = capsys.readouterr()
    exposed = repr(detail) + report.full_text + output.out + output.err + caplog.text
    assert all(s not in exposed for s in ("PRIVATE", "data:image", "input_value", str(pictures[0])))
    assert len(calls) == 1


@pytest.mark.parametrize("field,value", [("region_code", "C08"), ("subregion", None),
    ("required_view", "front"), ("action_code", "increase_detail"), ("scope", "photo"),
    ("photo_id", "P01"), ("missing_targets", ())])
def test_every_retake_context_field_is_bound_to_actual_result(pictures, monkeypatch, field, value):
    inject_backend_candidate(monkeypatch, invalid_retake())
    session, _, _ = prepare(pictures, monkeypatch, candidate=invalid_retake())
    with closing(session):
        result = session.execute_once(session.challenge)
        detail = getattr(result.contract_diagnostic, "retake_context", None)
        assert detail is not None
        object.__setattr__(detail, field, value)
        with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
            session.project(result)


@pytest.mark.parametrize("field,value", [("region_code", "PRIVATE"), ("required_view", "PRIVATE"),
    ("missing_targets", (("nasal_bridge", "PRIVATE"),))])
def test_untrusted_metadata_never_echoes_or_replaces_first_failure(field, value):
    from meijian_v2.candidate_diagnostics import (
        capture_graph_failure, capture_retake_failure, collect_candidate_diagnostic,
    )
    values = dict(region_code="B07", subregion="nasal_bridge", required_view="right_oblique",
        action_code="add_view", scope="photo", photo_id="PRIVATE-FOREIGN",
        missing_targets=(("nasal_bridge", "transition"),))
    with collect_candidate_diagnostic(photo_ids=("PRIVATE-A", "PRIVATE-B")) as state:
        capture_retake_failure("retake_target_covered", **(values | {field: value}))
        assert state.detail is None
        capture_retake_failure("retake_target_covered", **values)
        assert state.detail.retake_context.photo_id is None
        first = state.detail
        capture_graph_failure("photo_binding")
        assert state.detail is first and "PRIVATE" not in repr(state)
