"""Synthetic-only mismatched evidence sets; no raw IDs in diagnostics."""

from contextlib import closing
from copy import deepcopy
from dataclasses import astuple

import pytest

from conftest import add_profile
from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic
from meijian_v2.vision_contract import CandidateData
from meijian_v2.vision_validation import ContractValidationError, validate_candidate
from test_paired_report_session import pictures, offline, paired_candidate, prepare, inject_backend_candidate


def mismatched_candidate(kind):
    data = paired_candidate()
    if kind == "missing":
        data["regions"]["B07"]["evidence_photo_ids"] = ["P01"]
    elif kind == "extra":
        data["regions"]["B04"]["evidence_photo_ids"] = ["P02", "P01"]
    elif kind == "swapped":
        data["regions"]["B04"]["evidence_photo_ids"] = ["P02"]
    elif kind == "unknown":
        data["observations"][0]["evidence"][0]["photo_id"] = "PRIVATE-FOREIGN"
    else:
        raise AssertionError("unknown synthetic case")
    return data


@pytest.mark.parametrize("kind,expected", [
    ("missing", ("B07", ("P01",), ("P01", "P02"), ("P02",), (), 0)),
    ("extra", ("B04", ("P01", "P02"), ("P01",), (), ("P02",), 0)),
    ("swapped", ("B04", ("P02",), ("P01",), ("P01",), ("P02",), 0)),
    ("unknown", ("B04", ("P01",), (), (), ("P01",), 1)),
])
def test_final_gate_rejects_faulty_backend_summary_and_preserves_input(
        pictures, monkeypatch, caplog, capsys, kind, expected):
    data = mismatched_candidate(kind)
    CandidateData.model_validate(data)
    original = deepcopy(data)
    inject_backend_candidate(monkeypatch, data)
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        view = session.project(result)
        assert result.error_code == "MODEL_OUTPUT_INVALID" and result.failure_phase == "candidate_graph"
        assert result.contract_diagnostic.location == "region_evidence"
        detail = getattr(result.contract_diagnostic, "evidence_context", None)
        assert detail is not None
        assert astuple(detail) == expected
        for label in ("部位：", "部位汇总图号：", "观察证据并集：", "汇总少填图号：", "汇总多填图号："):
            assert label in view.full_text
        if kind == "unknown":
            assert "未绑定观察证据图号数：1" in view.full_text
        assert view.status == "failed" and all("可见候选：" not in r.text for r in view.regions)
        assert not session._photos.is_open
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
    assert len(calls) == 1 and data == original
    output = capsys.readouterr()
    exposed = repr(result.contract_diagnostic) + view.full_text + caplog.text + output.out + output.err
    assert "PRIVATE" not in exposed and "data:image" not in exposed and str(pictures[0]) not in exposed


@pytest.mark.parametrize("field,value", [("region_code", "B04"), ("summary_photo_ids", ("P02",)),
    ("observation_photo_ids", ("P02",)), ("missing_photo_ids", ()),
    ("extra_photo_ids", ("P01",)), ("unknown_photo_count", 1)])
def test_all_evidence_context_fields_are_signed(pictures, monkeypatch, field, value):
    inject_backend_candidate(monkeypatch, mismatched_candidate("missing"))
    session, _, _ = prepare(pictures, monkeypatch, candidate=mismatched_candidate("missing"))
    with closing(session):
        result = session.execute_once(session.challenge)
        detail = getattr(result.contract_diagnostic, "evidence_context", None)
        assert detail is not None
        object.__setattr__(detail, field, value)
        with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
            session.project(result)


def test_request_order_anonymizes_ids_even_with_candidate_photos_reordered(draft, context):
    add_profile(context, draft)
    old_ids = [p.photo_id for p in context.request.photos]
    replacements = dict(zip(old_ids, ["PRIVATE-A", "PRIVATE-B"]))
    for p in context.request.photos:
        p.photo_id = replacements[p.photo_id]
    for p in context.photo_checks:
        p.photo_id = replacements[p.photo_id]
    for p in draft["photos"]:
        p["photo_id"] = replacements[p["photo_id"]]
    draft["photos"].reverse()
    draft["observations"][0]["evidence"][0]["photo_id"] = "PRIVATE-B"
    draft["regions"]["B08"]["evidence_photo_ids"] = ["PRIVATE-A"]
    with collect_candidate_diagnostic() as state:
        with pytest.raises(ContractValidationError, match="^VISION_CONTRACT_INVALID$"):
            validate_candidate(draft, context)
    detail = getattr(state.detail, "evidence_context", None)
    assert detail is not None
    assert astuple(detail) == ("B08", ("P01",), ("P02",), ("P02",), ("P01",), 0)
    assert "PRIVATE" not in repr(state)


@pytest.mark.parametrize("field,value", [("region_code", "PRIVATE"), ("summary_photo_ids", ("PRIVATE",)),
    ("observation_photo_ids", ("PRIVATE",)), ("unknown_photo_count", "PRIVATE"),
    ("unknown_photo_count", True), ("unknown_photo_count", 73)])
def test_untrusted_diagnostic_values_do_not_echo_or_overwrite_first(field, value):
    from meijian_v2.candidate_diagnostics import capture_region_evidence_failure, capture_graph_failure
    values = dict(region_code="B04", summary_photo_ids=("P01",),
        observation_photo_ids=("P01", "P02"), unknown_photo_count=0)
    values[field] = value
    with collect_candidate_diagnostic() as state:
        capture_region_evidence_failure(**values)
        assert state.detail is None
        capture_graph_failure("photo_binding")
        first = state.detail
        capture_region_evidence_failure(region_code="B04", summary_photo_ids=("P01",),
            observation_photo_ids=("P01", "P02"))
        assert state.detail is first
    with collect_candidate_diagnostic() as state:
        assert state.detail is None


def test_equal_sets_ignore_order_and_do_not_create_diagnostic(pictures, monkeypatch):
    data = paired_candidate()
    data["regions"]["B07"]["evidence_photo_ids"].reverse()
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        assert result.error_code is None and result.contract_diagnostic is None
        assert session.project(result).status == "partial" and len(calls) == 1


@pytest.mark.parametrize("conclusion", ["no_candidate_returned", "undetermined"])
def test_other_conclusions_keep_their_own_evidence_rules(pictures, monkeypatch, conclusion):
    data = paired_candidate()
    code = "B07" if conclusion == "no_candidate_returned" else "B04"
    data["observations"] = [o for o in data["observations"] if o["region_code"] != code]
    data["regions"][code].update(conclusion=conclusion, observation_ids=[])
    if conclusion == "undetermined":
        data["regions"][code].update(assessment="unassessable", evidence_photo_ids=[])
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        assert result.error_code is None and result.contract_diagnostic is None
        assert session.project(result).status == "partial" and len(calls) == 1
