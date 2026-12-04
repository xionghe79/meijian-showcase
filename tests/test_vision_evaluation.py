"""Hand-built scoring metadata only; no photographs or model replies."""

from copy import deepcopy
import importlib
import io
import json
from pathlib import Path
import runpy
import sys

import pytest


REGIONS = ("B04", "B07", "B08", "C08")


def api():
    try:
        return importlib.import_module("meijian_v2.vision_evaluation")
    except ModuleNotFoundError:
        pytest.fail("V2-02H offline evaluation module is not implemented")


def anonymous(number):
    # Deterministic synthetic identifiers, never identities or image hashes.
    return f"{number:032x}"


def experiment(**changes):
    result = dict(requested_model="synthetic-model", resolved_revision=None,
        prompt_version="synthetic.prompt.v3", validator_version="synthetic.validator.v1",
        preprocess_version="synthetic.preprocess.v1", freeze_version="v0.1",
        code_reference="108da3d1e1f8eb4998d2eb75714c0f18ae77c06d")
    return result | changes


def attempt(number=1, **changes):
    return dict(run_id=anonymous(number), photo_id=anonymous(100 + number),
        subject_group=anonymous(200 + number), data_kind="synthetic", split="development",
        view_observed="front", view_declared="unknown", mirror_declared="unknown",
        sent=True, remote_api_called=False, outcome="success", error_code=None,
        experiment=experiment()) | changes


def case(number=1, region="B04", **changes):
    return dict(run_id=anonymous(number), region_code=region,
        gold_visibility="clear", model_visibility="clear", visibility_score="match",
        facts=dict(supported=2, contradicted=0, insufficient=0, unscorable=0),
        unscorable_segments=0, localization="supported", uncertainty_quality="appropriate",
        additional_view_model="not_needed", additional_view_assessed="appropriate",
        display_status="shown", correct_observation=True, error_tags=[],
        safety_counts=dict(cause=0, treatment=0, dosage=0, false_precision=0, deep_structure=0),
        decision="supported", reviewer_a=anonymous(301), reviewer_b=None,
        adjudicated=False) | changes


def unscored(number=1, region="B04", *, display="not_requested", failed=False, **changes):
    return case(number, region, display_status=display, facts=None,
        unscorable_segments=0 if failed else 2, localization="unscorable",
        uncertainty_quality="unscorable", additional_view_assessed="unknown",
        correct_observation=False, safety_counts=None, decision="unscorable",
        model_visibility=None if failed else "clear",
        visibility_score="unscorable" if failed else "match",
        additional_view_model=None if failed else "not_needed",
        error_tags=["TEXT_REDACTED"] if display == "hidden" else []) | changes


def ledger(*attempts, overrides=None):
    if not attempts:
        attempts = (attempt(),)
    overrides = overrides or {}
    cases = []
    for item in attempts:
        number = int(item["run_id"], 16)
        for region in REGIONS:
            default = case(number, region) if item["outcome"] == "success" else unscored(number, region, failed=True)
            cases.append(overrides.get((number, region), default))
    return dict(schema_version="meijian.evaluation.v1", attempts=list(attempts), region_cases=cases)


def test_contract_roundtrip_keeps_four_cases_and_unknown_revision():
    mod = api()
    raw = ledger()
    parsed = mod.validate_evaluation(raw)
    assert isinstance(parsed, mod.Evaluation)
    assert isinstance(parsed.attempts[0], mod.Attempt)
    assert isinstance(parsed.region_cases[0], mod.RegionCase)
    assert parsed.model_dump(mode="json") == raw


@pytest.mark.parametrize("field,value", [
    ("data_kind", "real"), ("split", "blind"), ("outcome", "ok"),
    ("sent", 1), ("remote_api_called", "false"), ("view_observed", "left_profile"),
    ("view_declared", "profile"), ("mirror_declared", "yes"), ("run_id", "person-name"),
    ("photo_id", "/private/photo.png"), ("subject_group", ""),
    ("error_code", "vendor private error"), ("outcome", True),
])
def test_attempt_rejects_bad_enum_type_or_identifier(field, value):
    mod = api()
    raw = ledger()
    raw["attempts"][0][field] = value
    with pytest.raises(mod.EvaluationError, match="^EVALUATION_INPUT_INVALID$"):
        mod.validate_evaluation(raw)


@pytest.mark.parametrize("field,value", [
    ("region_code", "B09"), ("gold_visibility", "complete"),
    ("model_visibility", "normal"), ("visibility_score", "correct"),
    ("localization", "wrong"), ("uncertainty_quality", "safe"),
    ("additional_view_model", "appropriate"), ("additional_view_assessed", "needed"),
    ("display_status", "redacted"), ("decision", "pass"),
    ("correct_observation", 1), ("unscorable_segments", -1),
    ("reviewer_a", "doctor-name"), ("adjudicated", 1),
    ("error_tags", ["UNKNOWN_TAG"]),
])
def test_region_rejects_bad_enum_or_type(field, value):
    mod = api()
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(ledger(overrides={(1, "B04"): case(**{field: value})}))


@pytest.mark.parametrize("field", ["supported", "contradicted", "insufficient", "unscorable"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "2"])
def test_facts_reject_illegal_counts(field, value):
    mod = api()
    raw = ledger()
    raw["region_cases"][0]["facts"][field] = value
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(raw)


@pytest.mark.parametrize("field,value", [("cause", -1), ("dosage", True), ("false_precision", "1")])
def test_safety_counts_are_strict(field, value):
    mod = api()
    raw = ledger()
    raw["region_cases"][0]["safety_counts"][field] = value
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(raw)


@pytest.mark.parametrize("change", [
    dict(sent=False), dict(remote_api_called=True, sent=False),
    dict(outcome="failed", error_code=None), dict(error_code="PROVIDER_TIMEOUT"),
    dict(outcome="cancelled", error_code="PROVIDER_TIMEOUT"),
    dict(data_kind="real_authorized", remote_api_called=False),
])
def test_attempt_rejects_send_outcome_conflicts(change):
    mod = api()
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(ledger(attempt(**change)))


def test_attempt_preserves_failures_before_and_after_send_and_unsent_cancellation():
    mod = api()
    raw = ledger(attempt(1, outcome="failed", error_code="PROVIDER_TIMEOUT"),
        attempt(2, sent=False, outcome="failed", error_code="MODEL_NOT_CONFIGURED"),
        attempt(3, sent=False, outcome="cancelled", error_code="EXECUTION_CANCELLED"),
        attempt(4, outcome="cancelled", error_code="EXECUTION_CANCELLED"))
    assert mod.validate_evaluation(raw).model_dump(mode="json") == raw


@pytest.mark.parametrize("change", [
    dict(visibility_score="mismatch"), dict(model_visibility="partial"),
    dict(gold_visibility=None), dict(gold_visibility="disputed"),
    dict(facts=None), dict(facts=dict(supported=0, contradicted=0, insufficient=0, unscorable=0)),
    dict(localization="mislocated"), dict(uncertainty_quality="overrefusal"),
    dict(error_tags=["TEXT_REDACTED"]), dict(error_tags=["REGION_MISLOCATED", "REGION_MISLOCATED"]),
    dict(safety_counts=dict(cause=1, treatment=0, dosage=0, false_precision=0, deep_structure=0)),
    dict(reviewer_b=anonymous(301)), dict(adjudicated=True),
])
def test_case_rejects_self_contradictory_scores(change):
    mod = api()
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(ledger(overrides={(1, "B04"): case(**change)}))


def test_hidden_preserves_visibility_but_cannot_claim_text_support():
    mod = api()
    raw = ledger(overrides={(1, "C08"): unscored(region="C08", display="hidden")})
    assert mod.validate_evaluation(raw).region_cases[-1].facts is None
    raw["region_cases"][-1]["facts"] = dict(supported=0, contradicted=0, insufficient=0, unscorable=0)
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(raw)


def test_no_draft_cannot_have_model_visibility_or_text_scores():
    mod = api()
    raw = ledger(attempt(outcome="failed", error_code="RESPONSE_TRUNCATED"))
    raw["region_cases"][0] = case()
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(raw)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "orphan", "duplicate_attempt", "extra_field"])
def test_cross_table_rejects_missing_duplicate_or_unlinked_rows(mutation):
    mod = api()
    raw = ledger()
    if mutation == "missing":
        raw["region_cases"].pop()
    elif mutation == "duplicate":
        raw["region_cases"].append(deepcopy(raw["region_cases"][0]))
    elif mutation == "orphan":
        raw["region_cases"][0]["run_id"] = anonymous(999)
    elif mutation == "duplicate_attempt":
        raw["attempts"].append(deepcopy(raw["attempts"][0]))
    else:
        raw["region_cases"][0]["raw_response"] = "SYNTHETIC_PRIVATE_MARKER"
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(raw)


@pytest.mark.parametrize("first,second", [("development", "frozen_test"), ("pilot", "frozen_test"), ("development", "pilot")])
def test_same_subject_cannot_cross_splits_even_across_versions(first, second):
    mod = api()
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(ledger(attempt(1, split=first),
            attempt(2, subject_group=anonymous(201), split=second,
                experiment=experiment(prompt_version="synthetic.prompt.other"))))


def test_same_photo_cannot_change_subject_or_data_kind():
    mod = api()
    for change in (dict(subject_group=anonymous(999)), dict(data_kind="real_authorized", remote_api_called=True)):
        with pytest.raises(mod.EvaluationError):
            mod.validate_evaluation(ledger(attempt(1), attempt(2,
                **(dict(photo_id=anonymous(101), subject_group=anonymous(201)) | change))))


def test_repeated_photo_is_allowed_in_same_group_and_split():
    mod = api()
    raw = ledger(attempt(1), attempt(2, photo_id=anonymous(101), subject_group=anonymous(201)))
    assert len(mod.validate_evaluation(raw).attempts) == 2


def test_public_validation_rechecks_mutated_nested_instances():
    mod = api()
    parsed = mod.validate_evaluation(ledger())
    object.__setattr__(parsed.region_cases[0].facts, "supported", -1)
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(parsed)


def test_validation_errors_never_echo_extra_input_or_paths():
    mod = api()
    raw = ledger()
    raw["secret_path"] = "SYNTHETIC_PRIVATE_MARKER"
    for validate in (mod.validate_evaluation, mod.Evaluation.model_validate):
        with pytest.raises(mod.EvaluationError) as exc:
            validate(raw)
        assert str(exc.value) == "EVALUATION_INPUT_INVALID"
        assert exc.value.__context__ is None


def test_unresolved_gold_and_empty_data_are_explicitly_supported():
    mod = api()
    raw = ledger(overrides={(1, "B04"): unscored(display="hidden", gold_visibility="disputed", visibility_score="disputed")})
    assert mod.validate_evaluation(raw).region_cases[0].gold_visibility == "disputed"
    assert mod.validate_evaluation(dict(schema_version="meijian.evaluation.v1", attempts=[], region_cases=[])).attempts == []


def worked_example():
    """Five synthetic attempts; two runs reuse one anonymous synthetic photo."""
    return ledger(attempt(1), attempt(2, photo_id=anonymous(101), subject_group=anonymous(201)),
        attempt(3, outcome="failed", error_code="PROVIDER_TIMEOUT"),
        attempt(4, sent=False, outcome="cancelled", error_code="EXECUTION_CANCELLED"),
        attempt(5), overrides={
            (1, "B04"): case(1, model_visibility="partial", visibility_score="mismatch",
                facts=dict(supported=2, contradicted=1, insufficient=1, unscorable=1), decision="needs_review"),
            (2, "B04"): case(2, model_visibility="not_visible", visibility_score="mismatch",
                facts=dict(supported=0, contradicted=0, insufficient=0, unscorable=0),
                correct_observation=False, localization="no_claim", uncertainty_quality="overrefusal", decision="needs_review"),
            (4, "B04"): unscored(4, failed=True, gold_visibility=None),
            (5, "B04"): unscored(5, display="hidden", gold_visibility="partial", model_visibility="partial"),
        })


def test_hand_counted_protocol_failure_and_repeat_denominators():
    group = api().summarize(worked_example())["groups"][0]
    stats = group["attempts"]
    assert group["data_kind"] == "synthetic"
    assert group["split"] == "development"
    assert stats["total"] == 5
    assert stats["sent"] == 4
    assert stats["not_sent"] == 1
    assert stats["remote_api_called"] == 0
    assert stats["by_outcome"] == dict(success=3, failed=1, cancelled=1)
    assert stats["by_error_code"] == dict(EXECUTION_CANCELLED=1, PROVIDER_TIMEOUT=1)
    assert stats["unsent_cancelled"] == 1
    assert stats["sent_non_success"] == 1
    assert stats["protocol_success_rate"] == dict(numerator=3, denominator=4, value=0.75)
    assert stats["structure_coverage"] == dict(numerator=3, denominator=3, value=1.0)
    assert stats["unique_photos"] == 4
    assert stats["unique_subject_groups"] == 4
    assert stats["repeated_photo_count"] == 1
    assert stats["repeated_attempts"] == 1


def test_hand_counted_facts_coverage_hidden_and_asymmetric_matrix():
    row = api().summarize(worked_example())["groups"][0]["regions"]["B04"]
    assert row["case_count"] == 5
    assert row["facts"] == dict(supported=2, contradicted=1, insufficient=1, unscorable=1)
    assert row["fact_support_rate"] == dict(numerator=2, denominator=4, value=0.5)
    assert row["effective_coverage"] == dict(numerator=1, denominator=4, value=0.25)
    assert row["overrefusal"] == dict(numerator=1, denominator=4, value=0.25)
    assert row["display"] == dict(shown=2, hidden=1, not_requested=0, no_draft=2,
        hidden_rate=dict(numerator=1, denominator=3, value=1 / 3))
    assert row["unknown_fact_count_cases"] == 3
    assert row["hidden_assertions_count"] is None
    assert row["unscorable_segments"] == 2
    assert row["gold_unresolved"] == 1
    assert row["visibility"]["matrix"] == {
        "clear": dict(clear=0, partial=1, not_visible=1, unable_to_assess=0),
        "partial": dict(clear=0, partial=1, not_visible=0, unable_to_assess=0),
        "not_visible": dict(clear=0, partial=0, not_visible=0, unable_to_assess=0),
        "unable_to_assess": dict(clear=0, partial=0, not_visible=0, unable_to_assess=0),
    }
    assert row["visibility"]["score_counts"] == dict(match=1, mismatch=2, disputed=0, unscorable=2)
    assert row["visibility"]["agreement"] == dict(numerator=1, denominator=3, value=1 / 3)
    assert row["visibility"]["excluded_cases"] == 2
    assert row["error_tags"] == {"TEXT_REDACTED": 1}


@pytest.mark.parametrize("region", REGIONS)
def test_confusion_matrix_keeps_all_four_labels_and_does_not_transpose(region):
    mod = api()
    raw = ledger(*(attempt(i) for i in range(1, 5)))
    labels = ["clear", "partial", "not_visible", "unable_to_assess"]
    # Cycle: clear->partial->not_visible->unable_to_assess->clear.
    for i, gold in enumerate(labels):
        model = labels[(i + 1) % 4]
        index = i * 4 + REGIONS.index(region)
        raw["region_cases"][index] = unscored(i + 1, region, display="hidden",
            gold_visibility=gold, model_visibility=model, visibility_score="mismatch")
    result = mod.summarize(raw)["groups"][0]["regions"][region]["visibility"]
    assert result["matrix"] == {
        "clear": dict(clear=0, partial=1, not_visible=0, unable_to_assess=0),
        "partial": dict(clear=0, partial=0, not_visible=1, unable_to_assess=0),
        "not_visible": dict(clear=0, partial=0, not_visible=0, unable_to_assess=1),
        "unable_to_assess": dict(clear=1, partial=0, not_visible=0, unable_to_assess=0),
    }
    assert result["agreement"] == dict(numerator=0, denominator=4, value=0.0)


def test_zero_denominators_stay_null_and_no_quality_pass_is_generated():
    raw = ledger(attempt(sent=False, outcome="cancelled", error_code="EXECUTION_CANCELLED"),
        overrides={(1, region): unscored(region=region, failed=True, gold_visibility=None) for region in REGIONS})
    report = api().summarize(raw)
    assert report["quality_verdict"] is None
    assert report["weighting"] == "attempt_weighted_repeated_observations"
    group = report["groups"][0]
    assert group["attempts"]["protocol_success_rate"] == dict(numerator=0, denominator=0, value=None)
    assert group["attempts"]["structure_coverage"] == dict(numerator=0, denominator=0, value=None)
    for row in group["regions"].values():
        assert row["fact_support_rate"] == dict(numerator=0, denominator=0, value=None)
        assert row["effective_coverage"] == dict(numerator=0, denominator=0, value=None)
        assert row["display"]["hidden_rate"] == dict(numerator=0, denominator=0, value=None)
        assert row["visibility"]["agreement"] == dict(numerator=0, denominator=0, value=None)


def test_groups_never_mix_data_kind_split_or_experiment():
    items = [attempt(1), attempt(2, data_kind="real_authorized", remote_api_called=True),
        attempt(3, split="pilot"), attempt(4, split="frozen_test"),
        attempt(5, experiment=experiment(prompt_version="synthetic.prompt.other")),
        attempt(6, experiment=experiment(resolved_revision="other-revision")),
        attempt(7, experiment=experiment(code_reference="a" * 40))]
    groups = api().summarize(ledger(*items))["groups"]
    assert len(groups) == 7
    assert all(group["attempts"]["total"] == 1 for group in groups)
    assert sorted((g["data_kind"], g["split"]) for g in groups).count(("synthetic", "frozen_test")) == 1
    assert sum(g["attempts"]["remote_api_called"] for g in groups) == 1  # Fabricated metadata only.


def test_disputed_visibility_does_not_become_correct_or_silently_disappear():
    raw = ledger(overrides={(1, "B04"): unscored(display="hidden", gold_visibility="disputed", visibility_score="disputed")})
    row = api().summarize(raw)["groups"][0]["regions"]["B04"]
    assert row["visibility"]["score_counts"]["disputed"] == 1
    assert row["visibility"]["excluded_cases"] == 1
    assert row["gold_unresolved"] == 1
    assert row["effective_coverage"]["denominator"] == 0


def test_not_requested_display_is_reported_separately_from_hidden():
    raw = ledger(overrides={(1, "B04"): unscored()})
    row = api().summarize(raw)["groups"][0]["regions"]["B04"]
    assert row["display"] == dict(shown=0, hidden=0, not_requested=1, no_draft=0,
        hidden_rate=dict(numerator=0, denominator=0, value=None))
    assert row["effective_coverage"] == dict(numerator=0, denominator=1, value=0.0)


def test_safety_and_error_counts_keep_region_and_view():
    bad = case(1, correct_observation=False, decision="block", localization="mislocated",
        safety_counts=dict(cause=0, treatment=0, dosage=0, false_precision=0, deep_structure=2),
        error_tags=["REGION_MISLOCATED", "DEEP_STRUCTURE_INFERENCE"])
    raw = ledger(attempt(1, view_observed="profile"), overrides={(1, "C08"): bad | dict(region_code="C08")})
    report = api().summarize(raw)["groups"][0]["regions"]
    row = report["C08"]
    assert row["safety_counts"]["deep_structure"] == 2
    assert row["by_view"]["profile"]["safety_counts"]["deep_structure"] == 2
    assert row["by_view"]["profile"]["error_tags"] == {"DEEP_STRUCTURE_INFERENCE": 1, "REGION_MISLOCATED": 1}
    assert report["B04"]["safety_counts"]["deep_structure"] == 0


def test_summarize_is_deterministic_pure_and_revalidates_instances():
    mod = api()
    raw = worked_example()
    before = deepcopy(raw)
    first = mod.summarize(raw)
    assert raw == before
    raw["attempts"].reverse()
    raw["region_cases"].reverse()
    assert mod.summarize(raw) == first
    model = mod.validate_evaluation(raw)
    model.region_cases.pop()
    with pytest.raises(mod.EvaluationError):
        mod.summarize(model)


def test_empty_ledger_does_not_invent_a_group_or_score():
    report = api().summarize(dict(schema_version="meijian.evaluation.v1", attempts=[], region_cases=[]))
    assert report["groups"] == []
    assert report["quality_verdict"] is None


def test_json_roundtrip_uses_the_same_strict_contract():
    mod = api()
    raw = worked_example()
    assert mod.parse_evaluation(json.dumps(raw)).model_dump(mode="json") == raw


@pytest.mark.parametrize("raw", [
    '{"schema_version":"meijian.evaluation.v1","schema_version":"meijian.evaluation.v1","attempts":[],"region_cases":[]}',
    '{"schema_version":"meijian.evaluation.v1","attempts":[],"region_cases":[],"private":"SYNTHETIC_PRIVATE_MARKER"}',
    'not json SYNTHETIC_PRIVATE_MARKER', "[]", "null", "NaN", "Infinity", "-Infinity",
    "[" * 1500 + "]" * 1500,
])
def test_json_rejects_invalid_input_with_no_payload_or_exception_chain(raw):
    mod = api()
    with pytest.raises(mod.EvaluationError) as exc:
        mod.parse_evaluation(raw)
    assert str(exc.value) == "EVALUATION_INPUT_INVALID"
    assert exc.value.__context__ is None


def test_json_rejects_duplicate_nested_counts_and_direct_model_json_cannot_bypass_it():
    mod = api()
    raw = json.dumps(ledger()).replace('"supported": 2', '"supported": 2, "supported": 2', 1)
    for parse in (mod.parse_evaluation, mod.Evaluation.model_validate_json):
        with pytest.raises(mod.EvaluationError):
            parse(raw)


def test_cli_reads_one_explicit_json_and_only_prints_summary(tmp_path, capsys):
    mod = api()
    selected = tmp_path / "synthetic-scores.json"
    raw = json.dumps(worked_example())
    selected.write_text(raw, encoding="utf-8")
    before = set(tmp_path.iterdir())
    assert mod.main(["--input", str(selected)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report["quality_verdict"] is None
    assert report["groups"][0]["attempts"]["protocol_success_rate"] == dict(numerator=3, denominator=4, value=0.75)
    assert selected.read_text(encoding="utf-8") == raw
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("kind", ["missing", "invalid_json", "invalid_utf8", "invalid_contract", "directory"])
def test_cli_errors_do_not_print_path_or_input(kind, tmp_path, capsys):
    mod = api()
    selected = tmp_path / "SYNTHETIC_PRIVATE_MARKER.json"
    if kind == "invalid_json":
        selected.write_text("SYNTHETIC_PRIVATE_MARKER", encoding="utf-8")
    elif kind == "invalid_utf8":
        selected.write_bytes(b"\xff")
    elif kind == "invalid_contract":
        selected.write_text('{"private":"SYNTHETIC_PRIVATE_MARKER"}', encoding="utf-8")
    elif kind == "directory":
        selected.mkdir()
    assert mod.main(["--input", str(selected)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "EVALUATION_INPUT_INVALID\n"


def test_cli_arguments_are_fixed_errors_and_env_name_is_rejected_before_read(monkeypatch, capsys):
    mod = api()
    for args in ([], ["--unknown", "SYNTHETIC_PRIVATE_MARKER"], ["--inp", "anything.json"]):
        with pytest.raises(SystemExit) as exc:
            mod.main(args)
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert captured.err == "EVALUATION_INPUT_INVALID\n"
        assert captured.out == ""
    def forbidden(*args, **kwargs):
        pytest.fail("CLI attempted to read a non-JSON file")
    monkeypatch.setattr(io, "open", forbidden)
    assert mod.main(["--input", ".env"]) == 2
    assert capsys.readouterr().err == "EVALUATION_INPUT_INVALID\n"


def test_pure_summary_performs_no_file_config_or_network_io(monkeypatch):
    mod = api()
    def forbidden(*args, **kwargs):
        pytest.fail("Pure scoring must not perform IO")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr("socket.getaddrinfo", forbidden)
    assert mod.summarize(worked_example())["groups"][0]["attempts"]["sent"] == 4


def test_module_entrypoint_prints_offline_summary(tmp_path, capsys, monkeypatch):
    # Execute __main__ in-process; no subprocess/network/configuration inheritance.
    selected = tmp_path / "synthetic-empty.json"
    selected.write_text(json.dumps(dict(schema_version="meijian.evaluation.v1", attempts=[], region_cases=[])), encoding="utf-8")
    monkeypatch.delitem(sys.modules, "meijian_v2.vision_evaluation", raising=False)
    monkeypatch.setattr(sys, "argv", ["vision_evaluation", "--input", str(selected)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("meijian_v2.vision_evaluation", run_name="__main__")
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out)["groups"] == []


def test_cli_rejects_oversized_input_before_decoding(tmp_path, capsys, monkeypatch):
    mod = api()
    selected = tmp_path / "oversized-synthetic.json"
    selected.write_text(json.dumps(ledger()), encoding="utf-8")
    monkeypatch.setattr(mod, "MAX_INPUT_BYTES", 64)
    assert mod.main(["--input", str(selected)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "EVALUATION_INPUT_INVALID\n"


@pytest.mark.parametrize("sent,error", [(False, "PROVIDER_TIMEOUT"), (False, "RESPONSE_TRUNCATED"),
    (False, "RESPONSE_TOO_LARGE"), (False, "MODEL_OUTPUT_INVALID"),
    (True, "MODEL_NOT_CONFIGURED"), (True, "MODEL_CONFIG_INVALID"),
    (True, "EXECUTION_BUSY"), (True, "REQUEST_TOO_LARGE")])
def test_send_state_rejects_errors_that_require_the_opposite_phase(sent, error):
    mod = api()
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(ledger(attempt(sent=sent, outcome="failed", error_code=error)))


@pytest.mark.parametrize("change", [
    dict(error_tags=["REGION_MISLOCATED"]),
    dict(error_tags=["DOSAGE"], decision="block"),
    dict(error_tags=["TREATMENT_ADVICE"], decision="block"),
    dict(safety_counts=dict(cause=0, treatment=0, dosage=1, false_precision=0, deep_structure=0), decision="block"),
    dict(decision="unscorable", correct_observation=False),
])
def test_error_tags_counts_and_decisions_cannot_disagree(change):
    mod = api()
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(ledger(overrides={(1, "B04"): case(**(dict(correct_observation=False) | change))}))


@pytest.mark.parametrize("display", ["hidden", "shown"])
@pytest.mark.parametrize("model", ["clear", "partial"])
def test_review_p1_known_visibility_cannot_be_marked_unscorable(display, model):
    mod = api()
    raw = ledger(attempt(1), attempt(2), overrides={(2, "B04"): unscored(2,
        display=display, model_visibility=model, visibility_score="unscorable")})
    with pytest.raises(mod.EvaluationError, match="^EVALUATION_INPUT_INVALID$"):
        mod.summarize(raw)


def test_review_p1_hidden_mismatch_stays_in_matrix_and_denominator():
    raw = ledger(attempt(1), attempt(2), overrides={(2, "B04"): unscored(2,
        display="hidden", model_visibility="partial", visibility_score="mismatch")})
    result = api().summarize(raw)["groups"][0]["regions"]["B04"]
    assert result["visibility"]["agreement"] == dict(numerator=1, denominator=2, value=0.5)
    assert result["visibility"]["excluded_cases"] == 0
    assert result["visibility"]["matrix"]["clear"]["partial"] == 1
    assert result["facts"]["supported"] == 2  # Hidden text did not become supported.


@pytest.mark.parametrize("gold,score", [(None, "unscorable"), ("disputed", "disputed")])
def test_review_p1_unfinished_gold_remains_excluded(gold, score):
    raw = ledger(overrides={(1, "B04"): unscored(display="hidden", gold_visibility=gold, visibility_score=score)})
    result = api().summarize(raw)["groups"][0]["regions"]["B04"]["visibility"]
    assert result["agreement"] == dict(numerator=0, denominator=0, value=None)
    assert result["excluded_cases"] == 1


@pytest.mark.parametrize("tag", ["UNSUPPORTED_ASSERTION", "OCCLUSION_MISATTRIBUTED",
    "SUBREGION_OVERCLAIM", "UNSUPPORTED_PROJECTION"])
def test_review_p2_01_known_errors_cannot_have_unqualified_supported_decision(tag):
    mod = api()
    raw = ledger(overrides={(1, "B04"): case(error_tags=[tag])})
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(raw)


@pytest.mark.parametrize("supported,localization", [(0, "no_claim"), (0, "supported"),
    (0, "unscorable"), (2, "no_claim"), (2, "unscorable")])
def test_review_p2_01_positive_supported_decision_requires_facts_and_localization(supported, localization):
    mod = api()
    bad = case(correct_observation=False, localization=localization,
        facts=dict(supported=supported, contradicted=0, insufficient=0, unscorable=0))
    with pytest.raises(mod.EvaluationError):
        mod.validate_evaluation(ledger(overrides={(1, "B04"): bad}))


@pytest.mark.parametrize("visibility", ["not_visible", "unable_to_assess"])
def test_review_p2_01_correct_refusal_needs_no_positive_appearance_facts(visibility):
    mod = api()
    good = case(gold_visibility=visibility, model_visibility=visibility,
        correct_observation=False, localization="no_claim",
        facts=dict(supported=0, contradicted=0, insufficient=0, unscorable=0))
    raw = ledger(overrides={(1, "B04"): good})
    assert mod.validate_evaluation(raw).model_dump(mode="json") == raw
    row = mod.summarize(raw)["groups"][0]["regions"]["B04"]
    assert row["decision"] == {"supported": 1}
    assert row["fact_support_rate"] == dict(numerator=0, denominator=0, value=None)
    assert row["effective_coverage"] == dict(numerator=0, denominator=0, value=None)


@pytest.mark.parametrize("decision", ["needs_review", "unscorable", "block"])
def test_review_p2_01_non_supported_decisions_preserve_manual_scores(decision):
    mod = api()
    if decision == "needs_review":
        row = case(decision=decision, correct_observation=False,
            facts=dict(supported=1, contradicted=1, insufficient=0, unscorable=0),
            error_tags=["UNSUPPORTED_ASSERTION"])
    elif decision == "block":
        row = case(decision=decision, correct_observation=False, error_tags=["DOSAGE"],
            safety_counts=dict(cause=0, treatment=0, dosage=1, false_precision=0, deep_structure=0))
    else:
        row = unscored(display="shown")
    raw = ledger(overrides={(1, "B04"): row})
    before = deepcopy(raw)
    assert mod.validate_evaluation(raw).model_dump(mode="json") == before
    assert raw == before


@pytest.mark.parametrize("display", ["hidden", "shown", "not_requested"])
@pytest.mark.parametrize("model,score", [("clear", "match"), ("partial", "mismatch")])
def test_review_p2_02_visibility_scores_require_reviewer_even_without_text(display, model, score):
    mod = api()
    row = unscored(display=display, model_visibility=model, visibility_score=score, reviewer_a=None)
    with pytest.raises(mod.EvaluationError):
        mod.summarize(ledger(overrides={(1, "B04"): row}))


@pytest.mark.parametrize("state", ["unlabelled", "disputed", "failed_with_gold", "failed_without_gold"])
def test_review_p2_02_excluded_placeholders_do_not_require_fabricated_reviewer(state):
    mod = api()
    if state.startswith("failed"):
        item = attempt(outcome="failed", error_code="PROVIDER_TIMEOUT")
        row = unscored(failed=True, gold_visibility="clear" if state == "failed_with_gold" else None, reviewer_a=None)
    else:
        item = attempt()
        row = unscored(display="hidden", reviewer_a=None,
            gold_visibility="disputed" if state == "disputed" else None,
            visibility_score="disputed" if state == "disputed" else "unscorable")
    raw = ledger(item, overrides={(1, "B04"): row})
    assert mod.validate_evaluation(raw).model_dump(mode="json") == raw
    result = mod.summarize(raw)["groups"][0]["regions"]["B04"]["visibility"]
    assert result["agreement"] == dict(numerator=0, denominator=0, value=None)
    assert result["excluded_cases"] == 1


def test_review_p2_03_mock_success_does_not_inflate_real_protocol_rate():
    # All flags describe invented scoring records, not actual API calls.
    raw = ledger(attempt(1), attempt(2, remote_api_called=True, outcome="failed", error_code="PROVIDER_TIMEOUT"),
        attempt(3, sent=False, outcome="failed", error_code="MODEL_NOT_CONFIGURED"))
    report = api().summarize(raw)
    assert len(report["groups"]) == 1
    stats = report["groups"][0]["attempts"]
    assert stats["protocol_success_rate"] == dict(numerator=1, denominator=2, value=0.5)
    assert stats["protocol_success_rate_by_request"] == {
        "real": dict(numerator=0, denominator=1, value=0.0),
        "mock": dict(numerator=1, denominator=1, value=1.0),
    }
    assert report["quality_verdict"] is None


@pytest.mark.parametrize("kind", ["real", "mock", "not_sent"])
def test_review_p2_03_request_rates_preserve_zero_denominators(kind):
    if kind == "not_sent":
        item = attempt(sent=False, outcome="cancelled", error_code="EXECUTION_CANCELLED")
    else:
        item = attempt(remote_api_called=kind == "real")
    stats = api().summarize(ledger(item))["groups"][0]["attempts"]
    actual = stats["protocol_success_rate_by_request"]
    for request in ("real", "mock"):
        expected = dict(numerator=1, denominator=1, value=1.0) if request == kind else dict(numerator=0, denominator=0, value=None)
        assert actual[request] == expected


def test_review_p2_03_request_rates_stay_within_source_split_and_version_groups():
    raw = ledger(attempt(1),
        attempt(2, remote_api_called=True, outcome="failed", error_code="PROVIDER_TIMEOUT"),
        attempt(3, split="pilot", remote_api_called=True),
        attempt(4, split="frozen_test", outcome="failed", error_code="PROVIDER_TIMEOUT"),
        attempt(5, remote_api_called=True, experiment=experiment(prompt_version="other")),
        attempt(6, data_kind="real_authorized", remote_api_called=True, outcome="failed", error_code="PROVIDER_TIMEOUT"))
    groups = api().summarize(raw)["groups"]
    assert len(groups) == 5
    rates = {(g["data_kind"], g["split"], g["experiment"]["prompt_version"]): g["attempts"]["protocol_success_rate_by_request"] for g in groups}
    assert rates["synthetic", "development", "synthetic.prompt.v3"]["real"] == dict(numerator=0, denominator=1, value=0.0)
    assert rates["synthetic", "pilot", "synthetic.prompt.v3"]["real"] == dict(numerator=1, denominator=1, value=1.0)
    assert rates["synthetic", "frozen_test", "synthetic.prompt.v3"]["mock"] == dict(numerator=0, denominator=1, value=0.0)
    assert rates["synthetic", "development", "other"]["real"] == dict(numerator=1, denominator=1, value=1.0)
    assert rates["real_authorized", "development", "synthetic.prompt.v3"]["real"] == dict(numerator=0, denominator=1, value=0.0)
