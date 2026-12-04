"""Canonical RegionCheck failures, synthetic photos and fake transport only."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import astuple

import pytest
from pydantic import ValidationError

from meijian_v2.candidate_diagnostics import collect_candidate_diagnostic
from meijian_v2.vision_contract import CandidateData
from test_paired_report_session import pictures, offline, paired_candidate, prepare


def invalid_check(kind, *, photo=1, region="B07"):
    data = paired_candidate()
    check = data["photos"][photo]["region_checks"][region]
    if kind == "unsupported":
        check["visible_subregions"] = ["chin"]
    elif kind in {"none", "unknown"}:
        check.update(visibility=kind, reason_codes=["missing_view"])
    elif kind in {"complete_empty", "partial_empty"}:
        check.update(visibility=kind.split("_")[0], visible_subregions=[], supported_features=[],
            reason_codes=["missing_view"])
    elif kind in {"partial_reason", "none_reason", "unknown_reason"}:
        visibility = kind.split("_")[0]
        check.update(visibility=visibility, reason_codes=[])
        if visibility != "partial":
            check.update(visible_subregions=[], supported_features=[])
    else:
        raise AssertionError(kind)
    return data


@pytest.mark.parametrize("kind,rule", [
    ("unsupported", "supported_subregion_visible"),
    ("none", "hidden_region_empty"), ("unknown", "hidden_region_empty"),
    ("complete_empty", "visible_region_nonempty"), ("partial_empty", "visible_region_nonempty"),
    ("partial_reason", "limited_region_reason"), ("none_reason", "limited_region_reason"),
    ("unknown_reason", "limited_region_reason"),
])
def test_exact_rule_reaches_failed_report_without_relaxing_validation(
        pictures, monkeypatch, caplog, capsys, kind, rule):
    data = invalid_check(kind)
    original = deepcopy(data)
    with pytest.raises(ValidationError) as caught:
        CandidateData.model_validate(data)
    assert caught.value.errors()[0]["input"] is None
    session, calls, _ = prepare(pictures, monkeypatch, candidate=data)
    with closing(session):
        result = session.execute_once(session.challenge)
        view = session.project(result)
        assert (result.error_code, result.failure_phase) == ("MODEL_OUTPUT_INVALID", "candidate_contract")
        detail = getattr(result.contract_diagnostic, "region_check_context", None)
        assert detail is not None
        assert astuple(detail) == (rule, "P02", "B07", None, None)
        assert rule in view.full_text and "照片：P02；部位：B07" in view.full_text
        assert "规则说明：" in view.full_text and "不是已发布观察" in view.full_text
        assert view.status == "failed" and all(not r.observations for r in view.regions)
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
    assert len(calls) == 1 and data == original
    output = capsys.readouterr()
    exposed = repr(result.contract_diagnostic) + view.full_text + caplog.text + output.out + output.err
    assert all(s not in exposed for s in ("PRIVATE", "data:image", "input_value", str(pictures[0])))


@pytest.mark.parametrize("foreign,region,want", [
    (False, "B07", ("limited_region_reason", "P02", "B07")),
    (True, "B07", ("limited_region_reason", None, "B07")),
    (False, "PRIVATE-REGION", ("limited_region_reason", None, None)),
])
def test_mapping_uses_bound_request_ids_not_candidate_order_or_arbitrary_keys(foreign, region, want):
    data = invalid_check("partial_reason")
    data["photos"][0]["photo_id"] = "PRIVATE-A"
    data["photos"][1]["photo_id"] = "PRIVATE-FOREIGN" if foreign else "PRIVATE-B"
    if region != "B07":
        data["photos"][1]["region_checks"][region] = data["photos"][1]["region_checks"].pop("B07")
    data["photos"].reverse()
    with collect_candidate_diagnostic(photo_ids=("PRIVATE-A", "PRIVATE-B")) as state:
        with pytest.raises(ValidationError):
            CandidateData.model_validate(data)
    assert astuple(state.detail.region_check_context) == want + (None, None)
    assert "PRIVATE" not in repr(state)


@pytest.mark.parametrize("field,value", [("rule", "hidden_region_empty"),
    ("photo_id", "P01"), ("region_code", "C08"),
    ("observed_view", "front"), ("supported_features", ("contour",))])
def test_new_context_fields_are_signed(pictures, monkeypatch, field, value):
    session, calls, _ = prepare(pictures, monkeypatch, candidate=invalid_check("partial_reason"))
    with closing(session):
        result = session.execute_once(session.challenge)
        detail = getattr(result.contract_diagnostic, "region_check_context", None)
        assert detail is not None
        object.__setattr__(detail, field, value)
        with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
            session.project(result)
    assert len(calls) == 1


def test_first_failure_and_thread_isolation():
    def run(region):
        data = invalid_check("partial_reason", region=region)
        with collect_candidate_diagnostic(photo_ids=("P01", "P02")) as state:
            for value in (data, invalid_check("unknown")):
                with pytest.raises(ValidationError):
                    CandidateData.model_validate(value)
        return astuple(state.detail.region_check_context)
    with ThreadPoolExecutor(max_workers=2) as pool:
        got = list(pool.map(run, ("B07", "C08")))
    assert got == [("limited_region_reason", "P02", "B07", None, None), ("limited_region_reason", "P02", "C08", None, None)]
    with collect_candidate_diagnostic() as state:
        CandidateData.model_validate(paired_candidate())
    assert state.detail is None


def test_other_field_type_error_does_not_steal_region_location():
    data = invalid_check("partial_reason")  # P02/B07 owns the captured invariant.
    data["photos"][1]["region_checks"]["B04"] = 3
    with collect_candidate_diagnostic(photo_ids=("P01", "P02")) as state:
        with pytest.raises(ValidationError):
            CandidateData.model_validate(data)
    assert astuple(state.detail.region_check_context) == ("limited_region_reason", "P02", "B07", None, None)


def test_multiple_redacted_region_errors_keep_ambiguous_location_unknown():
    data = invalid_check("partial_reason")
    data["photos"][1]["region_checks"]["C08"]["visibility"] = "PRIVATE-ENUM"
    with collect_candidate_diagnostic(photo_ids=("P01", "P02")) as state:
        with pytest.raises(ValidationError):
            CandidateData.model_validate(data)
    assert astuple(state.detail.region_check_context) == ("limited_region_reason", None, None, None, None)
    assert "PRIVATE" not in repr(state)
