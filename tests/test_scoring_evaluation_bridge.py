"""Synthetic metadata only; no real photos, replies, keys, or model calls."""

from copy import deepcopy
import importlib
import io

import pytest

from test_annotation_contract import disagreement, time_at, uid
from test_model_scoring_contract import bundle, conflict, next_version, review, score, unscored
from meijian_v2.vision_evaluation import summarize, validate_evaluation

REGIONS = ("B04", "B07", "B08", "C08")


def api():
    try:
        return importlib.import_module("meijian_v2.scoring_evaluation_bridge")
    except ModuleNotFoundError:
        pytest.fail("Offline scoring evaluation bridge is not implemented")


def build(raw, gold, version=1, **kwargs):
    return api().build_evaluation_bridge(raw, gold_data=gold, scoring_version=version, **kwargs)


def invalid(raw, gold, version=1, **kwargs):
    with pytest.raises(api().ScoringBridgeInputError) as exc:
        build(raw, gold, version, **kwargs)
    assert str(exc.value) == "SCORING_BRIDGE_INPUT_INVALID"
    assert exc.value.__context__ is None and exc.value.__cause__ is None


def replace_scores(raw, new, region="B04"):
    for row in raw["reviews"]:
        if row["region_code"] == region:
            row["scores"] = deepcopy(new)
    for row in raw["adjudications"]:
        if row["region_code"] == region:
            row["final_scores"] = deepcopy(new)


def failed_run(raw, run_id, outcome="failed", sent=True):
    item = next(row for row in raw["attempts"] if row["run_id"] == run_id)
    item.update(outcome=outcome, sent=sent, remote_api_called=False,
        error_code="EXECUTION_CANCELLED" if outcome == "cancelled" else
        "PROVIDER_TIMEOUT" if sent else "MODEL_NOT_CONFIGURED")
    raw["reviews"] = [row for row in raw["reviews"] if row["run_id"] != run_id]
    raw["adjudications"] = [row for row in raw["adjudications"] if row["run_id"] != run_id]
    for row in raw["model_regions"]:
        if row["run_id"] == run_id:
            row.update(model_visibility=None, additional_view_model=None,
                display_status="not_requested", reviewer_a=None, reviewer_b=None)


def add_retest(raw, number):
    """Same synthetic photo, distinct run; no deduplication is allowed."""
    original = uid(1)
    new_id = uid(number)
    raw["attempts"].append(raw["attempts"][0] | dict(run_id=new_id))
    raw["scoring_versions"][-1]["run_ids"].append(new_id)
    raw["model_regions"].extend([row | dict(run_id=new_id)
        for row in list(raw["model_regions"]) if row["run_id"] == original])
    for field, id_field in (("reviews", "review_id"), ("adjudications", "adjudication_id")):
        for old in list(raw[field]):
            if old["run_id"] != original:
                continue
            new = old | dict(run_id=new_id, **{id_field: uid(int(old[id_field], 16) + number * 10000)})
            if field == "adjudications":
                new.update(review_a_id=uid(int(old["review_a_id"], 16) + number * 10000),
                    review_b_id=uid(int(old["review_b_id"], 16) + number * 10000))
            raw[field].append(new)


def test_frozen_agreement_exports_exact_expected_fields_and_sources():
    raw, gold = bundle(frozen=True)
    before = deepcopy((raw, gold))
    result = build(raw, gold)
    assert isinstance(result, api().BridgeResult) and result.status == "ready"
    assert result.source.dataset_id == uid(1) and result.source.dataset_version == "v1"
    assert result.source.gold_version == result.source.scoring_version == 1
    assert (result.attempt_counts.success, result.attempt_counts.failed, result.attempt_counts.cancelled) == (1, 0, 0)
    assert result.blocked_counts.unfrozen_versions == result.blocked_counts.disputed_regions == 0
    assert result.blocked_counts.missing_final_regions == result.blocked_counts.blocked_success_attempts == 0
    evaluation = result.evaluation
    assert validate_evaluation(evaluation) == evaluation
    assert evaluation.attempts[0].model_dump(mode="python") == raw["attempts"][0]
    expected = dict(run_id=uid(1), region_code="B04", gold_visibility="clear", model_visibility="clear",
        visibility_score="match", additional_view_model="not_needed", display_status="shown",
        reviewer_a=uid(801), reviewer_b=uid(802), adjudicated=False,
        facts=dict(supported=2, contradicted=0, insufficient=0, unscorable=0),
        unscorable_segments=0, localization="supported", uncertainty_quality="appropriate",
        additional_view_assessed="appropriate", correct_observation=True, error_tags=[],
        safety_counts=dict(cause=0, treatment=0, dosage=0, false_precision=0, deep_structure=0), decision="supported")
    assert evaluation.region_cases[0].model_dump(mode="python") == expected
    assert [row.region_code for row in evaluation.region_cases] == list(REGIONS)
    assert set(evaluation.model_dump()) == {"schema_version", "attempts", "region_cases"}
    assert (raw, gold) == before


@pytest.mark.parametrize("decision", ["supported", "needs_review", "unscorable", "block"])
def test_resolved_decisions_are_preserved_including_safety_block(decision):
    raw, gold = bundle(frozen=True)
    scores = score()
    if decision == "needs_review":
        scores = score(decision=decision, correct_observation=False,
            facts=dict(supported=1, contradicted=1, insufficient=0, unscorable=0), error_tags=["UNSUPPORTED_ASSERTION"])
    elif decision == "unscorable":
        scores = unscored()
    elif decision == "block":
        scores = score(decision=decision, correct_observation=False, error_tags=["DOSAGE"],
            safety_counts=dict(cause=0, treatment=0, dosage=1, false_precision=0, deep_structure=0))
    replace_scores(raw, scores)
    result = build(raw, gold)
    assert result.status == "ready"
    assert result.evaluation.region_cases[0].decision == decision
    assert result.evaluation.region_cases[0].model_dump(mode="python")["facts"] == scores["facts"]


def test_third_reviewer_flag_uses_model_scoring_resolution():
    raw, gold = conflict()
    raw["scoring_versions"][0].update(status="frozen", frozen_at=time_at(8))
    result = build(raw, gold)
    assert result.evaluation.region_cases[0].adjudicated is True
    assert result.evaluation.region_cases[0].reviewer_a == uid(801)
    assert result.evaluation.region_cases[0].reviewer_b == uid(802)
    assert all(not row.adjudicated for row in result.evaluation.region_cases[1:])


@pytest.mark.parametrize("display", ["hidden", "shown", "not_requested"])
def test_unscorable_text_preserves_nulls_segments_and_visibility(display):
    raw, gold = bundle(frozen=True)
    raw["model_regions"][0]["display_status"] = display
    replace_scores(raw, unscored(hidden=display == "hidden"))
    result = build(raw, gold)
    case = result.evaluation.region_cases[0]
    assert result.status == "ready"
    assert case.facts is case.safety_counts is None
    assert case.unscorable_segments == 2 and case.visibility_score == "match"
    assert case.error_tags == (["TEXT_REDACTED"] if display == "hidden" else [])
    stats = summarize(result.evaluation)["groups"][0]["regions"]["B04"]
    assert stats["visibility"]["agreement"] == dict(numerator=1, denominator=1, value=1.0)
    assert stats["fact_support_rate"] == dict(numerator=0, denominator=0, value=None)


def test_known_zero_fact_counts_are_not_replaced_by_unknown():
    raw, gold = bundle(frozen=True)
    replace_scores(raw, score(decision="needs_review", correct_observation=False, localization="no_claim",
        facts=dict(supported=0, contradicted=0, insufficient=0, unscorable=0)))
    case = build(raw, gold).evaluation.region_cases[0]
    assert case.facts is not None and case.facts.supported == 0


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
@pytest.mark.parametrize("sent", [False, True])
def test_all_failure_or_cancellation_exports_four_exact_placeholders(outcome, sent):
    raw, gold = bundle(frozen=True)
    failed_run(raw, uid(1), outcome, sent)
    result = build(raw, gold)
    assert result.status == "ready" and result.attempt_counts.success == 0
    assert getattr(result.attempt_counts, outcome) == 1
    assert len(result.evaluation.attempts) == 1 and len(result.evaluation.region_cases) == 4
    assert result.evaluation.attempts[0].model_dump(mode="python") == raw["attempts"][0]
    expected = dict(run_id=uid(1), region_code="B04", gold_visibility="clear", model_visibility=None,
        visibility_score="unscorable", additional_view_model=None, display_status="not_requested",
        facts=None, safety_counts=None, unscorable_segments=0, localization="unscorable",
        uncertainty_quality="unscorable", additional_view_assessed="unknown", correct_observation=False,
        error_tags=[], decision="unscorable", reviewer_a=None, reviewer_b=None, adjudicated=False)
    assert result.evaluation.region_cases[0].model_dump(mode="python") == expected


def test_mixed_attempts_preserve_retests_failure_denominators_and_hand_calculated_summary():
    raw, gold = bundle(frozen=True)
    add_retest(raw, 2)
    add_retest(raw, 3)
    add_retest(raw, 4)
    failed_run(raw, uid(2), "failed", True)
    failed_run(raw, uid(3), "cancelled", False)
    failed_run(raw, uid(4), "cancelled", True)
    # Fabricated remote metadata, no actual request; same synthetic photo.
    raw["attempts"][0]["remote_api_called"] = True
    raw["attempts"][1]["remote_api_called"] = True
    result = build(raw, gold)
    assert (result.attempt_counts.success, result.attempt_counts.failed, result.attempt_counts.cancelled) == (1, 1, 2)
    assert len(result.evaluation.attempts) == 4 and len(result.evaluation.region_cases) == 16
    report = summarize(result.evaluation)
    assert report["quality_verdict"] is None
    group = report["groups"][0]
    assert group["attempts"]["protocol_success_rate"] == dict(numerator=1, denominator=3, value=1/3)
    assert group["attempts"]["protocol_success_rate_by_request"] == {
        "real": dict(numerator=1, denominator=2, value=0.5), "mock": dict(numerator=0, denominator=1, value=0.0)}
    assert group["attempts"]["by_outcome"] == {"success": 1, "failed": 1, "cancelled": 2}
    assert group["attempts"]["unique_photos"] == 1
    assert group["attempts"]["repeated_attempts"] == 3
    region = group["regions"]["B04"]
    assert region["visibility"]["matrix"]["clear"]["clear"] == 1
    assert region["visibility"]["score_counts"] == dict(match=1, mismatch=0, disputed=0, unscorable=3)
    assert region["effective_coverage"] == dict(numerator=1, denominator=4, value=0.25)


def test_experiment_versions_remain_separate_in_02h_summary():
    raw, gold = bundle(frozen=True)
    add_retest(raw, 2)
    raw["attempts"][1]["experiment"] = raw["attempts"][1]["experiment"] | dict(prompt_version="synthetic.other")
    result = build(raw, gold)
    groups = summarize(result.evaluation)["groups"]
    assert len(groups) == 2
    assert {g["experiment"]["prompt_version"] for g in groups} == {"synthetic.prompt.v3", "synthetic.other"}
    assert all(g["attempts"]["total"] == 1 for g in groups)


def test_output_lists_are_new_and_cannot_mutate_source_records():
    from meijian_v2.model_scoring_contract import validate_scoring_bundle
    raw, gold = bundle(frozen=True)
    raw["model_regions"][0]["display_status"] = "hidden"
    replace_scores(raw, unscored(hidden=True))
    source = validate_scoring_bundle(raw, gold_bundle=gold)
    before = source.model_dump(mode="python")
    evaluation = build(source, gold).evaluation
    assert isinstance(evaluation.attempts, list) and isinstance(evaluation.region_cases[0].error_tags, list)
    evaluation.attempts.clear()
    evaluation.region_cases[0].error_tags.append("DOSAGE")
    assert source.model_dump(mode="python") == before


def test_bridge_calls_real_source_and_destination_validators_in_order(monkeypatch):
    from meijian_v2 import annotation_contract, model_scoring_contract, vision_evaluation
    raw, gold = bundle(frozen=True)
    mod = api()
    calls = []
    def spy(module, name, label):
        original = getattr(module, name)
        def wrapped(*args, **kwargs):
            calls.append(label)
            return original(*args, **kwargs)
        monkeypatch.setattr(module, name, wrapped)
    spy(annotation_contract, "validate_bundle", "gold")
    spy(model_scoring_contract, "validate_scoring_bundle", "scoring")
    spy(vision_evaluation, "validate_evaluation", "evaluation")
    assert mod.build_evaluation_bridge(raw, gold_data=gold, scoring_version=1).status == "ready"
    assert calls == ["gold", "scoring", "evaluation"]


def test_bridge_is_pure_without_file_or_network_io(monkeypatch):
    raw, gold = bundle(frozen=True)
    mod = api()
    def forbidden(*args, **kwargs):
        pytest.fail("Offline bridge attempted IO")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.getaddrinfo", forbidden)
    assert mod.build_evaluation_bridge(raw, gold_data=gold, scoring_version=1).status == "ready"


@pytest.mark.parametrize("version", [True, False, "1", 1.0, 0, -1, None, 2, 999])
def test_scoring_version_must_be_explicit_existing_strict_positive_integer(version):
    raw, gold = bundle(frozen=True)
    invalid(raw, gold, version)


def gold_dispute(*, failed=False):
    raw, _ = bundle(frozen=True)
    gold = disagreement(disputed=True)
    gold["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    raw["model_regions"][0]["gold_visibility"] = "disputed"
    if failed:
        failed_run(raw, uid(1))
    else:
        replace_scores(raw, unscored())
        raw["adjudications"][0].update(status="disputed", final_scores=None)
    return raw, gold


def later_draft():
    raw, gold = next_version()
    raw["scoring_versions"][1].update(status="draft", frozen_at=None)
    raw["reviews"].append(review(999, revision=2, supersedes_review_id=uid(101), submitted_at=time_at(9),
        scores=score(decision="needs_review", correct_observation=False,
            facts=dict(supported=1, contradicted=0, insufficient=1, unscorable=0))))
    raw["adjudications"][4].update(review_a_id=uid(999), resolution_method="third_reviewer",
        adjudicator_id=uid(803), status="disputed", final_scores=None)
    return raw, gold


def test_legal_complete_draft_blocks_without_losing_attempt_counts_or_building_evaluation(monkeypatch):
    from meijian_v2 import vision_evaluation
    raw, gold = bundle()
    mod = api()
    def forbidden(*args, **kwargs):
        pytest.fail("Blocked output must not construct or summarize an Evaluation")
    monkeypatch.setattr(vision_evaluation, "validate_evaluation", forbidden)
    monkeypatch.setattr(vision_evaluation, "summarize", forbidden)
    before = deepcopy((raw, gold))
    result = mod.build_evaluation_bridge(raw, gold_data=gold, scoring_version=1)
    assert result.status == "blocked" and result.evaluation is None
    assert result.attempt_counts.success == 1
    counts = result.blocked_counts
    assert (counts.unfrozen_versions, counts.disputed_regions, counts.missing_final_regions, counts.blocked_success_attempts) == (1, 0, 0, 0)
    assert (raw, gold) == before


@pytest.mark.parametrize("has_draft_review", [False, True])
def test_legal_draft_missing_process_reports_regions_and_affected_attempts(has_draft_review):
    raw, gold = bundle()
    raw.update(reviews=[], adjudications=[])
    if has_draft_review:
        raw["reviews"] = [review(999, submission_status="draft", submitted_at=None, scores=None)]
    result = build(raw, gold)
    assert result.status == "blocked" and result.evaluation is None
    counts = result.blocked_counts
    assert (counts.unfrozen_versions, counts.disputed_regions, counts.missing_final_regions, counts.blocked_success_attempts) == (1, 0, 4, 1)


@pytest.mark.parametrize("frozen", [False, True])
def test_scoring_disputed_blocks_whole_batch_once_per_region(frozen):
    raw, gold = conflict(disputed=True)
    if frozen:
        raw["scoring_versions"][0].update(status="frozen", frozen_at=time_at(8))
    before = deepcopy((raw, gold))
    result = build(raw, gold)
    assert result.status == "blocked" and result.evaluation is None
    counts = result.blocked_counts
    assert (counts.unfrozen_versions, counts.disputed_regions, counts.missing_final_regions, counts.blocked_success_attempts) == (0 if frozen else 1, 1, 0, 1)
    assert (raw, gold) == before


def test_blocked_counts_have_distinct_version_region_and_attempt_units():
    raw, gold = conflict(disputed=True)
    add_retest(raw, 2)
    add_retest(raw, 3)
    failed_run(raw, uid(3))
    removed = {(uid(1), "B07"), (uid(1), "B08"), (uid(2), "C08")}
    raw["adjudications"] = [row for row in raw["adjudications"] if (row["run_id"], row["region_code"]) not in removed]
    result = build(raw, gold)
    counts = result.blocked_counts
    assert (counts.unfrozen_versions, counts.disputed_regions, counts.missing_final_regions, counts.blocked_success_attempts) == (1, 2, 3, 2)
    assert (result.attempt_counts.success, result.attempt_counts.failed, result.attempt_counts.cancelled) == (2, 1, 0)
    assert result.status == "blocked" and result.evaluation is None


@pytest.mark.parametrize("failed", [False, True])
def test_gold_disputed_success_blocks_but_failure_placeholder_remains_exportable(failed):
    raw, gold = gold_dispute(failed=failed)
    result = build(raw, gold)
    if failed:
        assert result.status == "ready"
        case = result.evaluation.region_cases[0]
        assert case.gold_visibility == "disputed" and case.visibility_score == "unscorable"
        assert case.facts is None and result.blocked_counts.disputed_regions == 0
        assert result.blocked_counts.blocked_success_attempts == 0
    else:
        assert result.status == "blocked" and result.evaluation is None
        assert result.blocked_counts.disputed_regions == 1
        assert result.blocked_counts.missing_final_regions == 0


def test_selected_old_frozen_survives_new_draft_dispute_and_later_submitted_review():
    raw, gold = later_draft()
    old = build(raw, gold, 1)
    assert old.status == "ready" and old.source.scoring_version == 1
    assert old.evaluation.region_cases[0].facts.supported == 2
    assert old.evaluation.region_cases[0].adjudicated is False
    new = build(raw, gold, 2)
    assert new.status == "blocked" and new.source.scoring_version == 2
    assert new.blocked_counts.unfrozen_versions == new.blocked_counts.disputed_regions == 1


def test_new_version_only_run_is_excluded_from_old_version_counts_and_output():
    raw, gold = next_version()
    add_retest(raw, 2)
    raw["adjudications"] = [row for row in raw["adjudications"]
        if not (row["scoring_version"] == 1 and row["run_id"] == uid(2))]
    old = build(raw, gold, 1)
    new = build(raw, gold, 2)
    assert old.attempt_counts.success == 1 and new.attempt_counts.success == 2
    assert [row.run_id for row in old.evaluation.attempts] == [uid(1)]
    assert [row.run_id for row in new.evaluation.attempts] == [uid(1), uid(2)]
    assert len(old.evaluation.region_cases) == 4 and len(new.evaluation.region_cases) == 8


def test_later_draft_review_does_not_replace_frozen_submitted_pair():
    raw, gold = bundle(frozen=True)
    raw["reviews"].append(review(999, revision=2, supersedes_review_id=uid(101),
        submission_status="draft", submitted_at=None, scores=None))
    assert build(raw, gold).status == "ready"


@pytest.mark.parametrize("latest_disputed", [False, True])
def test_only_effective_adjudication_revision_is_exported_or_counted(latest_disputed):
    raw, gold = conflict(disputed=not latest_disputed)
    old = raw["adjudications"][0]
    raw["adjudications"].append(old | dict(adjudication_id=uid(999), revision=2,
        supersedes_adjudication_id=old["adjudication_id"], adjudicated_at=time_at(7),
        status="disputed" if latest_disputed else "resolved",
        final_scores=None if latest_disputed else score(facts=dict(supported=3, contradicted=0, insufficient=0, unscorable=0))))
    raw["scoring_versions"][0].update(status="frozen", frozen_at=time_at(8))
    result = build(raw, gold)
    assert result.blocked_counts.disputed_regions == int(latest_disputed)
    if latest_disputed:
        assert result.status == "blocked" and result.evaluation is None
    else:
        assert result.status == "ready" and len(result.evaluation.region_cases) == 4
        assert result.evaluation.region_cases[0].facts.supported == 3


def test_bound_gold_version_wins_over_newer_gold_labels():
    from test_annotation_contract import revised_bundle
    raw, _ = bundle(frozen=True)
    gold = revised_bundle()  # Gold v2 B04=partial, bound Gold v1 B04=clear.
    result = build(raw, gold)
    assert result.source.gold_version == 1
    assert result.evaluation.region_cases[0].gold_visibility == "clear"


def test_gold_c_participation_does_not_set_model_agreement_adjudicated_flag():
    raw, gold = bundle(frozen=True)
    # Gold needs C for a scope difference, but model-score A/B agree independently.
    gold["annotations"][1]["observation_scope"] = ["nasolabial_junction"]
    gold["adjudications"][0].update(resolution_method="third_reviewer", adjudicator_id=uid(503),
        reason_code="observation_scope_difference")
    case = build(raw, gold).evaluation.region_cases[0]
    assert case.adjudicated is False and (case.reviewer_a, case.reviewer_b) == (uid(801), uid(802))


@pytest.mark.parametrize("mutation", ["missing_adjudication", "resolved_null", "missing_snapshot", "wrong_gold_ref",
    "draft_gold", "unregistered_run", "bad_later_draft", "remote_permission"])
def test_illegal_sources_are_errors_instead_of_legal_blocked_results(mutation):
    raw, gold = bundle(frozen=True)
    if mutation == "missing_adjudication":
        raw["adjudications"].pop()
    elif mutation == "resolved_null":
        raw["adjudications"][0]["final_scores"] = None
    elif mutation == "missing_snapshot":
        raw["model_regions"].pop()
    elif mutation == "wrong_gold_ref":
        raw["model_regions"][0]["gold_adjudication_id"] = uid(999)
    elif mutation == "draft_gold":
        gold["gold_versions"][0].update(status="draft", frozen_at=None)
    elif mutation == "unregistered_run":
        raw["attempts"].append(raw["attempts"][0] | dict(run_id=uid(2)))
    elif mutation == "bad_later_draft":
        raw, gold = later_draft()
        raw["reviews"][-1]["revision"] = True
    else:
        gold["samples"][0].update(data_kind="real_authorized", authorization_ref=uid(700), remote_transfer_permission="unknown")
        raw["attempts"][0].update(data_kind="real_authorized", remote_api_called=True)
    invalid(raw, gold)


def test_both_trusted_previous_snapshots_are_checked_and_legal_history_passes():
    previous, previous_gold = bundle(frozen=True)
    current, gold = next_version()
    result = build(current, gold, 2, previous_scoring=previous, previous_gold=previous_gold)
    assert result.status == "ready" and result.source.scoring_version == 2
    previous["scoring_versions"][0]["frozen_at"] = time_at(9)
    invalid(current, gold, 2, previous_scoring=previous, previous_gold=previous_gold)


def test_gold_previous_overwrite_is_rejected_even_if_scoring_snapshot_is_valid():
    raw, gold = bundle(frozen=True)
    previous = deepcopy(gold)
    previous["gold_versions"][0]["frozen_at"] = time_at(4)
    invalid(raw, gold, previous_gold=previous)


@pytest.mark.parametrize("target", ["gold", "scoring", "previous_gold", "previous_scoring"])
def test_tampered_pydantic_instances_at_all_input_boundaries_are_revalidated(target):
    from meijian_v2.annotation_contract import validate_bundle
    from meijian_v2.model_scoring_contract import validate_scoring_bundle
    raw, gold = bundle(frozen=True)
    parsed_gold = validate_bundle(gold)
    parsed_scoring = validate_scoring_bundle(raw, gold_bundle=gold)
    if target in {"gold", "previous_gold"}:
        object.__setattr__(parsed_gold.adjudications[0], "final_visibility", "SYNTHETIC_PRIVATE_MARKER")
    else:
        object.__setattr__(parsed_scoring.reviews[0].scores.facts, "supported", "SYNTHETIC_PRIVATE_MARKER")
    invalid(parsed_scoring if target == "scoring" else raw,
        parsed_gold if target == "gold" else gold,
        previous_gold=parsed_gold if target == "previous_gold" else None,
        previous_scoring=parsed_scoring if target == "previous_scoring" else None)


@pytest.mark.parametrize("target", ["gold", "scoring", "previous_gold", "previous_scoring"])
def test_sensitive_malformed_inputs_have_only_fixed_error_without_chains(target):
    raw, gold = bundle()
    bad = {"private": "SYNTHETIC_PRIVATE_MARKER"}
    invalid(bad if target == "scoring" else raw, bad if target == "gold" else gold,
        previous_gold=bad if target == "previous_gold" else None,
        previous_scoring=bad if target == "previous_scoring" else None)


def test_destination_validator_rejection_is_sanitized_and_not_bypassed(monkeypatch):
    from meijian_v2 import vision_evaluation
    raw, gold = bundle(frozen=True)
    mod = api()
    original = vision_evaluation.validate_evaluation
    def rejected(data):
        original(data)  # Exercise real mapping before simulating a destination rejection.
        raise ValueError("SYNTHETIC_PRIVATE_MARKER")
    monkeypatch.setattr(vision_evaluation, "validate_evaluation", rejected)
    with pytest.raises(mod.ScoringBridgeInputError) as exc:
        mod.build_evaluation_bridge(raw, gold_data=gold, scoring_version=1)
    assert str(exc.value) == "SCORING_BRIDGE_INPUT_INVALID" and exc.value.__context__ is None


def test_source_json_uses_existing_strict_parser_and_does_not_get_silently_repaired():
    from meijian_v2.model_scoring_contract import validate_scoring_bundle
    raw, gold = bundle(frozen=True)
    text = validate_scoring_bundle(raw, gold_bundle=gold).model_dump_json()
    assert build(text, gold).status == "ready"
    invalid(text.replace('"revision":1', '"revision":1,"revision":1', 1), gold)


@pytest.mark.parametrize("visibility", ["partial", "not_visible", "unable_to_assess"])
def test_hidden_visibility_mismatch_stays_in_02h_matrix_and_denominator(visibility):
    raw, gold = bundle(frozen=True)
    raw["model_regions"][0].update(model_visibility=visibility, display_status="hidden")
    replace_scores(raw, unscored(hidden=True))
    result = build(raw, gold)
    region = summarize(result.evaluation)["groups"][0]["regions"]["B04"]
    assert result.evaluation.region_cases[0].visibility_score == "mismatch"
    assert region["visibility"]["matrix"]["clear"][visibility] == 1
    assert region["visibility"]["agreement"] == dict(numerator=0, denominator=1, value=0.0)
    assert region["unknown_fact_count_cases"] == 1


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_unfrozen_all_failure_version_blocks_only_for_version_status(outcome):
    raw, gold = bundle()
    failed_run(raw, uid(1), outcome)
    result = build(raw, gold)
    counts = result.blocked_counts
    assert result.status == "blocked" and result.evaluation is None
    assert (counts.unfrozen_versions, counts.disputed_regions, counts.missing_final_regions, counts.blocked_success_attempts) == (1, 0, 0, 0)
    assert getattr(result.attempt_counts, outcome) == 1


def test_history_inputs_are_unchanged_and_selected_run_order_is_preserved():
    previous, previous_gold = bundle(frozen=True)
    current, gold = next_version()
    add_retest(current, 2)
    current["adjudications"] = [row for row in current["adjudications"]
        if not (row["scoring_version"] == 1 and row["run_id"] == uid(2))]
    current["scoring_versions"][1]["run_ids"].reverse()
    before = deepcopy((current, gold, previous, previous_gold))
    result = build(current, gold, 2, previous_scoring=previous, previous_gold=previous_gold)
    assert [row.run_id for row in result.evaluation.attempts] == [uid(2), uid(1)]
    assert [(row.run_id, row.region_code) for row in result.evaluation.region_cases] == [
        (uid(2), "B04"), (uid(2), "B07"), (uid(2), "B08"), (uid(2), "C08"),
        (uid(1), "B04"), (uid(1), "B07"), (uid(1), "B08"), (uid(1), "C08")]
    assert (current, gold, previous, previous_gold) == before


def p201_failure_gold_disputes(outcome, regions, *, mixed=False):
    from test_annotation_contract import bundle as annotation_bundle
    raw, gold = bundle(frozen=True)
    run_id, photo_id = uid(1), uid(101)
    if mixed:
        gold = annotation_bundle(photos=2)
        gold["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
        add_retest(raw, 2)
        run_id, photo_id = uid(2), uid(102)
        raw["attempts"][1]["photo_id"] = photo_id
    for row in gold["annotations"]:
        if row["photo_id"] == photo_id and row["region_code"] in regions and row["reviewer_id"] == uid(502):
            row.update(visibility="partial", quality_limitations=["blur"])
    for row in gold["adjudications"]:
        if row["photo_id"] == photo_id and row["region_code"] in regions:
            row.update(resolution_method="third_reviewer", adjudicator_id=uid(503),
                status="disputed", final_visibility="disputed", final_visible_subregions=None,
                final_occlusion=None, final_quality_limitations=None, final_observation_scope=None,
                reason_code="insufficient_evidence")
    gold_rows = {row["region_code"]: row for row in gold["adjudications"] if row["photo_id"] == photo_id}
    for row in raw["model_regions"]:
        if row["run_id"] == run_id:
            target = gold_rows[row["region_code"]]
            row.update(gold_adjudication_id=target["adjudication_id"], gold_visibility=target["final_visibility"])
    failed_run(raw, run_id, outcome)
    return raw, gold


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
@pytest.mark.parametrize("regions", [("B04",), ("B04", "B07", "C08")])
@pytest.mark.parametrize("mixed", [False, True])
def test_p201_gold_disputed_failure_regions_are_informational_and_keep_ready(outcome, regions, mixed):
    raw, gold = p201_failure_gold_disputes(outcome, regions, mixed=mixed)
    before = deepcopy((raw, gold))
    result = build(raw, gold)
    counts = result.blocked_counts
    assert counts.gold_disputed_failure_regions == len(regions)
    assert (counts.unfrozen_versions, counts.disputed_regions, counts.missing_final_regions, counts.blocked_success_attempts) == (0, 0, 0, 0)
    assert result.status == "ready"
    assert result.attempt_counts.success == int(mixed)
    assert getattr(result.attempt_counts, outcome) == 1
    evaluation = validate_evaluation(result.evaluation)
    assert len(evaluation.region_cases) == (8 if mixed else 4)
    placeholders = [row for row in evaluation.region_cases if row.gold_visibility == "disputed"]
    assert len(placeholders) == len(regions)
    assert all(row.visibility_score == "unscorable" and row.facts is None for row in placeholders)
    assert (raw, gold) == before


@pytest.mark.parametrize("success_disputed", [False, True])
def test_p201_non_failure_gold_disputes_do_not_increment_informational_count(success_disputed):
    raw, gold = gold_dispute() if success_disputed else bundle(frozen=True)
    result = build(raw, gold)
    assert result.blocked_counts.gold_disputed_failure_regions == 0
    assert result.status == ("blocked" if success_disputed else "ready")
    assert result.blocked_counts.disputed_regions == int(success_disputed)


def test_p201_informational_count_uses_selected_version_runs_only():
    raw, gold = p201_failure_gold_disputes("cancelled", ("B04", "B07", "C08"), mixed=True)
    raw["scoring_versions"][0]["run_ids"] = [uid(1)]
    raw["scoring_versions"].append(dict(scoring_version=2, supersedes_scoring_version=1,
        run_ids=[uid(1), uid(2)], status="frozen", frozen_at=time_at(12)))
    for row in list(raw["adjudications"]):
        raw["adjudications"].append(row | dict(adjudication_id=uid(int(row["adjudication_id"], 16) + 1000),
            scoring_version=2, adjudicated_at=time_at(11)))
    old, new = build(raw, gold, 1), build(raw, gold, 2)
    assert old.status == new.status == "ready"
    assert old.blocked_counts.gold_disputed_failure_regions == 0
    assert new.blocked_counts.gold_disputed_failure_regions == 3
