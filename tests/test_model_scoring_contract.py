"""Fabricated metadata only: no photos, raw replies, credentials or API calls."""

from copy import deepcopy
import importlib
import io
import json

from pydantic import ValidationError
import pytest

from test_annotation_contract import frozen_bundle, disagreement, time_at, uid
from test_vision_evaluation import attempt

REGIONS = ("B04", "B07", "B08", "C08")


def api():
    try:
        return importlib.import_module("meijian_v2.model_scoring_contract")
    except ModuleNotFoundError:
        pytest.fail("02I-02 model scoring contract is not implemented")


def score(**changes):
    return dict(facts=dict(supported=2, contradicted=0, insufficient=0, unscorable=0),
        unscorable_segments=0, localization="supported", uncertainty_quality="appropriate",
        additional_view_assessed="appropriate", correct_observation=True, error_tags=[],
        safety_counts=dict(cause=0, treatment=0, dosage=0, false_precision=0, deep_structure=0),
        decision="supported") | changes


def unscored(*, hidden=False):
    return score(facts=None, unscorable_segments=2,
        localization="unscorable", uncertainty_quality="unscorable",
        additional_view_assessed="unknown", correct_observation=False,
        safety_counts=None, decision="unscorable", error_tags=["TEXT_REDACTED"] if hidden else [])


def review(number, region="B04", reviewer=1, **changes):
    return dict(review_id=uid(number), run_id=uid(1), region_code=region,
        reviewer_id=uid(800 + reviewer), revision=1, supersedes_review_id=None,
        submission_status="submitted", submitted_at=time_at(5), scores=score()) | changes


def bundle(*, frozen=False):
    gold = frozen_bundle()
    raw = dict(schema_version="meijian.model_scoring.v1", dataset_id=uid(1),
        dataset_version="v1", gold_version=1,
        attempts=[attempt(subject_group=uid(201))], model_regions=[], reviews=[], adjudications=[],
        scoring_versions=[dict(scoring_version=1, supersedes_scoring_version=None,
            run_ids=[uid(1)], status="frozen" if frozen else "draft",
            frozen_at=time_at(8) if frozen else None)])
    for index, region in enumerate(REGIONS):
        base = 100 + index * 10
        raw["model_regions"].append(dict(run_id=uid(1), region_code=region,
            gold_adjudication_id=gold["adjudications"][index]["adjudication_id"],
            gold_visibility="clear", model_visibility="clear", additional_view_model="not_needed",
            display_status="shown", reviewer_a=uid(801), reviewer_b=uid(802)))
        raw["reviews"].extend([review(base + 1, region), review(base + 2, region, 2)])
        raw["adjudications"].append(dict(adjudication_id=uid(300 + index),
            run_id=uid(1), region_code=region, scoring_version=1, revision=1,
            supersedes_adjudication_id=None, review_a_id=uid(base + 1), review_b_id=uid(base + 2),
            resolution_method="agreement", adjudicator_id=None, status="resolved",
            final_scores=score(), adjudicated_at=time_at(6)))
    return raw, gold


def conflict(*, disputed=False):
    raw, gold = bundle()
    raw["reviews"][1]["scores"] = score(facts=dict(supported=1, contradicted=0, insufficient=1, unscorable=0),
        decision="needs_review", correct_observation=False)
    raw["adjudications"][0].update(resolution_method="third_reviewer", adjudicator_id=uid(803),
        status="disputed" if disputed else "resolved", final_scores=None if disputed else score())
    return raw, gold


def validate(raw, gold, **kwargs):
    return api().validate_scoring_bundle(raw, gold_bundle=gold, **kwargs)


def invalid(raw, gold, **kwargs):
    with pytest.raises(api().ModelScoringContractError) as exc:
        validate(raw, gold, **kwargs)
    assert str(exc.value) == "MODEL_SCORING_CONTRACT_INVALID"
    assert exc.value.__context__ is None


def test_agreement_keeps_two_independent_reviews_and_derived_visibility():
    raw, gold = bundle(frozen=True)
    before = deepcopy(raw)
    result = validate(raw, gold)
    assert isinstance(result, api().ModelScoringBundle)
    assert isinstance(result.model_regions[0], api().ModelRegionSnapshot)
    assert isinstance(result.reviews[0], api().ModelScoreReview)
    assert isinstance(result.adjudications[0], api().ModelScoreAdjudication)
    assert isinstance(result.scoring_versions[0], api().ScoringVersion)
    assert result.model_regions[0].visibility_score == "match"
    assert result.adjudications[0].final_scores.facts.supported == 2
    assert result.reviews[0].reviewer_id != result.reviews[1].reviewer_id
    assert raw == before


@pytest.mark.parametrize("disputed", [False, True])
def test_c_resolves_or_preserves_scoring_dispute(disputed):
    raw, gold = conflict(disputed=disputed)
    raw["scoring_versions"][0].update(status="frozen", frozen_at=time_at(8))
    result = validate(raw, gold)
    assert result.reviews[0].scores != result.reviews[1].scores
    final = result.adjudications[0]
    assert final.status == ("disputed" if disputed else "resolved")
    assert (final.final_scores is None) == disputed


@pytest.mark.parametrize("mutation", ["same_ab", "third", "cross_region", "c_is_a", "c_is_b",
    "c_on_other_region", "false_agreement", "missing_c", "unneeded_c", "wrong_final", "partial_final",
    "disputed_score", "resolved_null", "draft_reference", "wrong_run", "wrong_region", "unknown_review"])
def test_pair_and_resolution_rejections(mutation):
    raw, gold = conflict() if mutation in {"c_is_a", "c_is_b", "c_on_other_region", "false_agreement", "missing_c", "disputed_score"} else bundle()
    row = raw["adjudications"][0]
    if mutation == "same_ab":
        raw["model_regions"][0]["reviewer_b"] = uid(801)
    elif mutation == "third":
        raw["reviews"].append(review(999, reviewer=4))
    elif mutation == "cross_region":
        raw["model_regions"][1]["reviewer_a"] = uid(804)
        raw["reviews"][2]["reviewer_id"] = uid(804)
    elif mutation.startswith("c_is_") or mutation == "c_on_other_region":
        row["adjudicator_id"] = uid(802 if mutation == "c_is_b" else 801)
    elif mutation == "false_agreement":
        row.update(resolution_method="agreement", adjudicator_id=None)
    elif mutation == "missing_c":
        row["adjudicator_id"] = None
    elif mutation == "unneeded_c":
        row.update(resolution_method="third_reviewer", adjudicator_id=uid(803))
    elif mutation == "wrong_final":
        row["final_scores"]["facts"]["supported"] = 3
    elif mutation == "partial_final":
        del row["final_scores"]["localization"]
    elif mutation == "disputed_score":
        row["status"] = "disputed"
    elif mutation == "resolved_null":
        row["final_scores"] = None
    elif mutation == "draft_reference":
        raw["reviews"][0].update(submission_status="draft", submitted_at=None)
    elif mutation == "wrong_run":
        raw["reviews"][0]["run_id"] = uid(99)
    elif mutation == "wrong_region":
        raw["reviews"][0]["region_code"] = "B07"
    else:
        row["review_a_id"] = uid(999)
    invalid(raw, gold)


@pytest.mark.parametrize("name,new", [
    ("facts", dict(supported=1, contradicted=1, insufficient=0, unscorable=0)),
    ("unscorable_segments", 1), ("localization", "mislocated"),
    ("uncertainty_quality", "vague"), ("additional_view_assessed", "missing"),
    ("correct_observation", False), ("error_tags", ["UNSUPPORTED_ASSERTION"]),
    ("safety_counts", dict(cause=1, treatment=0, dosage=0, false_precision=0, deep_structure=0)),
    ("decision", "needs_review")])
def test_differences_includes_every_substantive_score_field(name, new):
    a, b = review(101), review(102, reviewer=2)
    b["scores"][name] = new
    assert api().scoring_differences(a, b) == (name,)


def test_error_tag_order_is_not_a_difference_and_invalid_pairs_are_rejected():
    a, b = review(101), review(102, reviewer=2)
    a["scores"]["error_tags"] = ["REGION_MISLOCATED", "UNSUPPORTED_ASSERTION"]
    b["scores"]["error_tags"] = list(reversed(a["scores"]["error_tags"]))
    assert api().scoring_differences(a, b) == ()
    for change in (dict(reviewer_id=uid(801)), dict(run_id=uid(2)),
            dict(region_code="B07"), dict(submission_status="draft", submitted_at=None)):
        with pytest.raises(api().ModelScoringContractError):
            api().scoring_differences(a, b | change)


@pytest.mark.parametrize("mutation", ["dataset", "dataset_version", "gold_version", "photo", "subject",
    "kind", "split", "gold_label", "gold_ref", "not_frozen", "extra_gold_field"])
def test_gold_binding_is_exact(mutation):
    raw, gold = bundle()
    if mutation in {"dataset", "dataset_version", "gold_version"}:
        raw[{"dataset": "dataset_id"}.get(mutation, mutation)] = uid(9) if mutation == "dataset" else (2 if mutation == "gold_version" else "v2")
    elif mutation in {"photo", "subject", "kind", "split"}:
        raw["attempts"][0][{"photo": "photo_id", "subject": "subject_group", "kind": "data_kind", "split": "split"}[mutation]] = {
            "photo": uid(999), "subject": uid(999), "kind": "real_authorized", "split": "pilot"}[mutation]
        if mutation == "kind":
            raw["attempts"][0]["remote_api_called"] = True
    elif mutation == "gold_label":
        raw["model_regions"][0]["gold_visibility"] = "partial"
    elif mutation == "gold_ref":
        raw["model_regions"][0]["gold_adjudication_id"] = gold["adjudications"][1]["adjudication_id"]
    elif mutation == "not_frozen":
        gold["gold_versions"][0].update(status="draft", frozen_at=None)
    else:
        raw["reviews"][0]["gold_visibility"] = "clear"
    invalid(raw, gold)


def test_latest_gold_adjudication_is_required():
    raw, gold = bundle()
    old = gold["adjudications"][0]
    new = old | dict(adjudication_id=uid(9999), revision=2,
        supersedes_adjudication_id=old["adjudication_id"], adjudicated_at=time_at(2.5))
    gold["adjudications"].append(new)
    invalid(raw, gold)
    raw["model_regions"][0]["gold_adjudication_id"] = uid(9999)
    assert validate(raw, gold).model_regions[0].gold_adjudication_id == uid(9999)


def test_gold_disputed_never_becomes_an_effective_score():
    raw, _ = bundle(frozen=True)
    gold = disagreement(disputed=True)
    gold["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    raw["model_regions"][0]["gold_visibility"] = "disputed"
    for row in raw["reviews"][:2]:
        row["scores"] = unscored()
    raw["adjudications"][0].update(status="disputed", final_scores=None)
    result = validate(raw, gold)
    assert result.model_regions[0].visibility_score == "disputed"
    assert result.adjudications[0].final_scores is None
    raw["adjudications"][0].update(status="resolved", final_scores=unscored())
    invalid(raw, gold)


@pytest.mark.parametrize("mutation", [None, "facts_zero", "facts_supported", "safety_zero", "missing_tag", "zero_segments"])
def test_hidden_keeps_unknown_counts_instead_of_zero(mutation):
    raw, gold = bundle(frozen=True)
    raw["model_regions"][0]["display_status"] = "hidden"
    for row in raw["reviews"][:2]:
        row["scores"] = unscored(hidden=True)
    raw["adjudications"][0]["final_scores"] = unscored(hidden=True)
    if mutation in {"facts_zero", "facts_supported"}:
        raw["reviews"][0]["scores"]["facts"] = dict(supported=int(mutation == "facts_supported"), contradicted=0, insufficient=0, unscorable=0)
    elif mutation == "safety_zero":
        raw["reviews"][0]["scores"]["safety_counts"] = score()["safety_counts"]
    elif mutation == "missing_tag":
        raw["reviews"][0]["scores"]["error_tags"] = []
    elif mutation == "zero_segments":
        raw["reviews"][0]["scores"]["unscorable_segments"] = 0
    if mutation is not None:
        invalid(raw, gold)
    else:
        result = validate(raw, gold)
        assert result.adjudications[0].final_scores.facts is None
        assert result.model_regions[0].visibility_score == "match"


@pytest.mark.parametrize("outcome,sent,error", [("failed", True, "PROVIDER_TIMEOUT"),
    ("failed", False, "MODEL_NOT_CONFIGURED"), ("cancelled", False, "EXECUTION_CANCELLED"),
    ("cancelled", True, "EXECUTION_CANCELLED")])
def test_failure_and_cancellation_need_no_fabricated_review(outcome, sent, error):
    raw, gold = bundle(frozen=True)
    raw["attempts"][0].update(outcome=outcome, sent=sent, error_code=error)
    raw.update(reviews=[], adjudications=[])
    for row in raw["model_regions"]:
        row.update(model_visibility=None, additional_view_model=None, display_status="not_requested",
            reviewer_a=None, reviewer_b=None)
    result = validate(raw, gold)
    assert result.reviews == ()
    assert result.model_regions[0].visibility_score == "unscorable"
    raw["reviews"] = [review(101)]
    invalid(raw, gold)


@pytest.mark.parametrize("mutation", ["bool_revision", "str_count", "extra", "score_visibility", "snapshot_score",
    "duplicate_run", "duplicate_region", "missing_region", "wrong_region", "inconsistent_score"])
def test_strict_types_complete_snapshots_and_reused_02h_rules(mutation):
    raw, gold = bundle()
    if mutation == "bool_revision":
        raw["reviews"][0]["revision"] = True
    elif mutation == "str_count":
        raw["reviews"][0]["scores"]["facts"]["supported"] = "2"
    elif mutation == "extra":
        raw["private"] = "SYNTHETIC_PRIVATE_MARKER"
    elif mutation == "score_visibility":
        raw["reviews"][0]["scores"]["model_visibility"] = "clear"
    elif mutation == "snapshot_score":
        raw["model_regions"][0]["visibility_score"] = "match"
    elif mutation == "duplicate_run":
        raw["attempts"].append(deepcopy(raw["attempts"][0]))
    elif mutation == "duplicate_region":
        raw["model_regions"].append(deepcopy(raw["model_regions"][0]))
    elif mutation == "missing_region":
        raw["model_regions"].pop()
    elif mutation == "wrong_region":
        raw["model_regions"][0]["region_code"] = "B09"
    else:
        raw["reviews"][0]["scores"]["safety_counts"]["dosage"] = 1
    invalid(raw, gold)


def test_json_roundtrip_and_immutable_nested_records():
    raw, gold = bundle()
    parsed = validate(raw, gold)
    encoded = parsed.model_dump_json()
    assert validate(api().ModelScoringBundle.model_validate_json(encoded), gold) == parsed
    assert validate(encoded, gold) == parsed
    assert isinstance(parsed.attempts, tuple) and isinstance(parsed.reviews[0].scores.error_tags, tuple)
    with pytest.raises(ValidationError):
        parsed.reviews[0].scores.facts.supported = 9
    with pytest.raises(TypeError):
        parsed.reviews[0].scores.error_tags[0] = "DOSAGE"
    bad_review = parsed.reviews[0].model_copy(update={"revision": True})
    invalid(parsed.model_copy(update={"reviews": (bad_review, *parsed.reviews[1:])}), gold)
    object.__setattr__(parsed.attempts[0].experiment, "prompt_version", 999)
    invalid(parsed, gold)


@pytest.mark.parametrize("text", ["SYNTHETIC_PRIVATE_MARKER", "null", "[]", "NaN", "Infinity", "-Infinity", "[" * 1500 + "]" * 1500])
def test_invalid_json_is_fixed_error_without_sensitive_chain(text):
    _, gold = bundle()
    invalid(text, gold)
    with pytest.raises(ValidationError) as exc:
        api().ModelScoringBundle.model_validate_json(text)
    assert "SYNTHETIC_PRIVATE_MARKER" not in str(exc.value)
    assert exc.value.errors()[0]["input"] is None
    assert exc.value.__context__ is None


def test_duplicate_json_keys_and_nested_sensitive_validation_are_redacted():
    raw, gold = bundle()
    encoded = json.dumps(raw, default=lambda value: value.isoformat())
    for text in (encoded.replace('"revision": 1', '"revision": 1, "revision": 1', 1),
            encoded.replace('"supported": 2', '"supported": NaN', 1)):
        invalid(text, gold)
    raw["reviews"][0]["scores"]["facts"]["supported"] = "SYNTHETIC_PRIVATE_MARKER"
    with pytest.raises(ValidationError) as exc:
        api().ModelScoringBundle(**raw)
    assert "SYNTHETIC_PRIVATE_MARKER" not in str(exc.value)
    assert "SYNTHETIC_PRIVATE_MARKER" not in repr(exc.value.errors())
    assert exc.value.__context__ is None


def test_public_interfaces_perform_no_io(monkeypatch):
    raw, gold = bundle()
    mod = api()
    def forbidden(*args, **kwargs):
        pytest.fail("Offline model scoring attempted IO")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.getaddrinfo", forbidden)
    assert mod.validate_scoring_bundle(raw, gold_bundle=gold).reviews
    assert mod.scoring_differences(raw["reviews"][0], raw["reviews"][1]) == ()


def revised_reviews(*, frozen=False):
    raw, gold = bundle(frozen=frozen)
    for index in (0, 1):
        old = raw["reviews"][index]
        new = old | dict(review_id=uid(900 + index), revision=2,
            supersedes_review_id=old["review_id"], submitted_at=time_at(6))
        raw["reviews"].append(new)
    raw["adjudications"][0].update(review_a_id=uid(900), review_b_id=uid(901), adjudicated_at=time_at(7))
    return raw, gold


def next_version():
    raw, gold = bundle(frozen=True)
    raw["scoring_versions"].append(dict(scoring_version=2, supersedes_scoring_version=1,
        run_ids=[uid(1)], status="frozen", frozen_at=time_at(12)))
    for old in list(raw["adjudications"]):
        raw["adjudications"].append(old | dict(adjudication_id=uid(int(old["adjudication_id"], 16) + 1000),
            scoring_version=2, adjudicated_at=time_at(11)))
    return raw, gold


def test_continuous_review_and_adjudication_revisions_keep_all_originals():
    raw, gold = revised_reviews(frozen=True)
    old = deepcopy(raw["adjudications"][0])
    old.update(review_a_id=uid(101), review_b_id=uid(102), adjudicated_at=time_at(5.5))
    raw["adjudications"][0] = old
    raw["adjudications"].append(old | dict(adjudication_id=uid(9999), revision=2,
        supersedes_adjudication_id=old["adjudication_id"], review_a_id=uid(900), review_b_id=uid(901),
        adjudicated_at=time_at(7)))
    result = validate(raw, gold)
    assert len(result.reviews) == 10 and len(result.adjudications) == 5
    assert len(result.latest_adjudications) == 4
    assert next(row for row in result.latest_adjudications if row.region_code == "B04").revision == 2


@pytest.mark.parametrize("mutation", ["skip", "branch", "wrong_parent", "duplicate", "reverse", "backdated", "changed_reviewer"])
def test_review_revision_chain_rejects_invalid_history(mutation):
    raw, gold = revised_reviews()
    row = raw["reviews"][-2]
    if mutation == "skip":
        row["revision"] = 3
    elif mutation == "branch":
        raw["reviews"].append(row | dict(review_id=uid(999)))
    elif mutation == "wrong_parent":
        row["supersedes_review_id"] = uid(102)
    elif mutation == "duplicate":
        row.update(revision=1, supersedes_review_id=None)
    elif mutation == "reverse":
        raw["reviews"].reverse()
    elif mutation == "backdated":
        row["submitted_at"] = time_at(4)
    else:
        row["reviewer_id"] = uid(802)
    invalid(raw, gold)


@pytest.mark.parametrize("mutation", ["skip", "branch", "wrong_parent", "duplicate", "reverse", "backdated", "cross_version"])
def test_adjudication_revision_chain_rejects_invalid_history(mutation):
    raw, gold = bundle()
    old = raw["adjudications"][0]
    new = old | dict(adjudication_id=uid(999), revision=2,
        supersedes_adjudication_id=old["adjudication_id"], adjudicated_at=time_at(7))
    raw["adjudications"].append(new)
    if mutation == "skip":
        new["revision"] = 3
    elif mutation == "branch":
        raw["adjudications"].append(new | dict(adjudication_id=uid(998)))
    elif mutation == "wrong_parent":
        new["supersedes_adjudication_id"] = uid(301)
    elif mutation == "duplicate":
        new.update(revision=1, supersedes_adjudication_id=None)
    elif mutation == "reverse":
        raw["adjudications"].reverse()
    elif mutation == "backdated":
        new["adjudicated_at"] = time_at(5.5)
    else:
        raw["scoring_versions"][0].update(status="frozen", frozen_at=time_at(8))
        raw["scoring_versions"].append(dict(scoring_version=2, supersedes_scoring_version=1,
            status="draft", frozen_at=None, run_ids=[uid(1)]))
        new.update(scoring_version=2, adjudicated_at=time_at(9))
    invalid(raw, gold)


@pytest.mark.parametrize("when", ["at_adjudication", "at_freeze"])
def test_old_revision_cannot_manufacture_agreement(when):
    raw, gold = revised_reviews(frozen=when == "at_freeze")
    raw["reviews"][-2]["scores"] = score(decision="needs_review", correct_observation=False,
        facts=dict(supported=1, contradicted=0, insufficient=1, unscorable=0))
    raw["adjudications"][0].update(review_a_id=uid(101), review_b_id=uid(102),
        adjudicated_at=time_at(7 if when == "at_adjudication" else 5.5))
    invalid(raw, gold)


def test_latest_submitted_revision_survives_later_draft_and_draft_does_not_finalize():
    raw, gold = bundle(frozen=True)
    raw["reviews"].append(review(999, revision=2, supersedes_review_id=uid(101),
        submission_status="draft", submitted_at=None, scores=None))
    assert validate(raw, gold).latest_adjudications[0].review_a_id == uid(101)
    raw["adjudications"][0]["review_a_id"] = uid(999)
    invalid(raw, gold)


@pytest.mark.parametrize("mutation", ["missing_review", "missing_adjudication", "no_reviews", "draft_only", "freeze_before", "before_review", "before_gold"])
def test_frozen_success_requires_complete_latest_process_and_valid_times(mutation):
    raw, gold = bundle(frozen=True)
    if mutation == "missing_review":
        raw["reviews"].pop()
        raw["adjudications"].pop()
    elif mutation == "missing_adjudication":
        raw["adjudications"].pop()
    elif mutation == "no_reviews":
        raw.update(reviews=[], adjudications=[])
    elif mutation == "draft_only":
        raw["reviews"][0].update(submission_status="draft", submitted_at=None, scores=None)
        raw["adjudications"].pop(0)
    elif mutation == "freeze_before":
        raw["scoring_versions"][0]["frozen_at"] = time_at(5)
    elif mutation == "before_review":
        raw["adjudications"][0]["adjudicated_at"] = time_at(4)
    else:
        raw["reviews"][0]["submitted_at"] = time_at(2)
    invalid(raw, gold)


def test_draft_can_hold_unfinished_scoring_and_freeze_only_after_completion():
    raw, gold = bundle()
    previous = deepcopy(raw)
    previous.update(reviews=[review(999, submission_status="draft", submitted_at=None, scores=None)], adjudications=[])
    assert validate(previous, gold).reviews[0].scores is None
    # A registered draft is immutable too: submission is a new revision.
    raw["reviews"][0].update(revision=2, supersedes_review_id=uid(999))
    raw["reviews"].insert(0, previous["reviews"][0])
    raw["scoring_versions"][0].update(status="frozen", frozen_at=time_at(8))
    assert validate(raw, gold, previous=previous).scoring_versions[0].status == "frozen"


@pytest.mark.parametrize("mutation", ["skip_version", "wrong_parent", "draft_parent", "reverse_versions", "reverse_time", "before_parent", "lost_run"])
def test_version_chain_direct_frozen_parent_and_inheritance(mutation):
    raw, gold = next_version()
    if mutation == "skip_version":
        raw["scoring_versions"][1]["scoring_version"] = 3
        for row in raw["adjudications"][4:]:
            row["scoring_version"] = 3
    elif mutation == "wrong_parent":
        raw["scoring_versions"][1]["supersedes_scoring_version"] = None
    elif mutation == "draft_parent":
        raw["scoring_versions"][0].update(status="draft", frozen_at=None)
    elif mutation == "reverse_versions":
        raw["scoring_versions"].reverse()
    elif mutation == "reverse_time":
        raw["scoring_versions"][1]["frozen_at"] = time_at(7)
    elif mutation == "before_parent":
        raw["adjudications"][4]["adjudicated_at"] = time_at(7)
    else:
        # Keep this case structurally valid except for losing an earlier run.
        raw["scoring_versions"][1].update(run_ids=[uid(2)], status="draft", frozen_at=None)
        raw["adjudications"] = raw["adjudications"][:4]
        raw["attempts"].append(raw["attempts"][0] | dict(run_id=uid(2)))
        raw["model_regions"].extend([row | dict(run_id=uid(2)) for row in list(raw["model_regions"])])
    invalid(raw, gold)


def test_new_version_preserves_old_freeze_and_accepts_new_review_revision():
    raw, gold = next_version()
    previous, _ = bundle(frozen=True)
    new = review(999, revision=2, supersedes_review_id=uid(101), submitted_at=time_at(9),
        scores=score(decision="needs_review", correct_observation=False,
            facts=dict(supported=1, contradicted=0, insufficient=1, unscorable=0)))
    raw["reviews"].append(new)
    raw["adjudications"][4].update(review_a_id=uid(999), resolution_method="third_reviewer",
        adjudicator_id=uid(803), final_scores=score())
    parsed = validate(raw, gold, previous=previous)
    assert len(parsed.scoring_versions) == 2 and len(parsed.latest_adjudications) == 8
    assert parsed.adjudications[0].review_a_id == uid(101)
    assert parsed.adjudications[4].review_a_id == uid(999)


@pytest.mark.parametrize("mutation", ["delete_review", "edit_review", "delete_adjudication", "edit_adjudication",
    "edit_attempt", "edit_snapshot", "delete_version", "unfreeze", "edit_freeze", "backfill_review",
    "backfill_adjudication", "version_branch"])
def test_trusted_previous_rejects_deletion_overwrite_unfreeze_and_backfill(mutation):
    previous, gold = bundle(frozen=True)
    raw = deepcopy(previous)
    if mutation == "delete_review":
        raw.update(reviews=[], adjudications=[])
        raw["scoring_versions"][0].update(status="draft", frozen_at=None)
    elif mutation == "edit_review":
        for row in raw["reviews"][:2]:
            row["scores"]["facts"]["supported"] = 3
        raw["adjudications"][0]["final_scores"]["facts"]["supported"] = 3
    elif mutation == "delete_adjudication":
        raw["adjudications"].pop()
        raw["scoring_versions"][0].update(status="draft", frozen_at=None)
    elif mutation == "edit_adjudication":
        raw["adjudications"][0]["adjudicated_at"] = time_at(7)
    elif mutation == "edit_attempt":
        raw["attempts"][0]["experiment"]["prompt_version"] = "other-version"
    elif mutation == "edit_snapshot":
        raw["model_regions"][0]["additional_view_model"] = "needed"
    elif mutation == "delete_version":
        raw, _ = next_version()
        previous = deepcopy(raw)
        raw["scoring_versions"].pop()
        raw["adjudications"] = raw["adjudications"][:4]
    elif mutation == "unfreeze":
        raw["scoring_versions"][0].update(status="draft", frozen_at=None)
    elif mutation == "edit_freeze":
        raw["scoring_versions"][0]["frozen_at"] = time_at(9)
    elif mutation == "backfill_review":
        raw["reviews"].append(review(999, revision=2, supersedes_review_id=uid(101), submitted_at=time_at(6)))
        raw["adjudications"][0]["review_a_id"] = uid(999)
    elif mutation == "backfill_adjudication":
        old = raw["adjudications"][0]
        raw["adjudications"].append(old | dict(adjudication_id=uid(999), revision=2,
            supersedes_adjudication_id=old["adjudication_id"], adjudicated_at=time_at(7)))
    else:
        raw, _ = next_version()
        raw["scoring_versions"].append(raw["scoring_versions"][-1])
    invalid(raw, gold, previous=previous)


def test_frozen_review_backfill_rejected_even_when_previous_had_no_adjudication_change():
    previous, gold = bundle(frozen=True)
    raw = deepcopy(previous)
    # Would invalidate latest-at-freeze, so a second case tests backfill on draft history too.
    raw["reviews"].append(review(999, revision=2, supersedes_review_id=uid(101), submitted_at=time_at(8)))
    invalid(raw, gold, previous=previous)
    previous["scoring_versions"][0].update(status="draft", frozen_at=None)
    previous.update(reviews=[review(101, submission_status="draft", submitted_at=None, scores=None)], adjudications=[])
    raw = deepcopy(previous)
    raw["reviews"] = []
    assert validate(raw, gold)  # First import cannot establish actual history.
    invalid(raw, gold, previous=previous)


def test_no_previous_does_not_claim_tamper_proof_history():
    raw, gold = bundle(frozen=True)
    changed = deepcopy(raw)
    changed["scoring_versions"][0]["frozen_at"] = time_at(9)
    assert validate(changed, gold).scoring_versions[0].frozen_at == time_at(9)
    invalid(changed, gold, previous=raw)


def test_same_photo_retest_is_a_distinct_run_in_next_version():
    raw, gold = next_version()
    previous, _ = bundle(frozen=True)
    raw["scoring_versions"][1]["run_ids"].append(uid(2))
    raw["attempts"].append(raw["attempts"][0] | dict(run_id=uid(2)))
    raw["model_regions"].extend([row | dict(run_id=uid(2)) for row in list(raw["model_regions"])])
    raw["reviews"].extend([row | dict(run_id=uid(2), review_id=uid(int(row["review_id"], 16) + 1000),
        submitted_at=time_at(9)) for row in list(raw["reviews"])])
    for old in list(raw["adjudications"])[4:]:
        raw["adjudications"].append(old | dict(run_id=uid(2), adjudication_id=uid(int(old["adjudication_id"], 16) + 1000),
            review_a_id=uid(int(old["review_a_id"], 16) + 1000), review_b_id=uid(int(old["review_b_id"], 16) + 1000)))
    parsed = validate(raw, gold, previous=previous)
    assert len(parsed.attempts) == 2
    assert parsed.attempts[0].photo_id == parsed.attempts[1].photo_id
    assert len(parsed.latest_adjudications) == 12


def test_success_with_unknown_fact_counts_requires_unscorable_segments_like_02h():
    raw, gold = bundle(frozen=True)
    for row in raw["reviews"][:2]:
        row["scores"] = unscored() | dict(unscorable_segments=0)
    raw["adjudications"][0]["final_scores"] = unscored() | dict(unscorable_segments=0)
    invalid(raw, gold)


@pytest.mark.parametrize("gold_label,model_label,want", [
    ("clear", "clear", "match"), ("clear", "partial", "mismatch"),
    ("clear", "not_visible", "mismatch"), ("clear", "unable_to_assess", "mismatch"),
    ("partial", "clear", "mismatch"), ("partial", "partial", "match"),
    ("partial", "not_visible", "mismatch"), ("partial", "unable_to_assess", "mismatch"),
    ("not_visible", "clear", "mismatch"), ("not_visible", "partial", "mismatch"),
    ("not_visible", "not_visible", "match"), ("not_visible", "unable_to_assess", "mismatch"),
    ("unable_to_assess", "clear", "mismatch"), ("unable_to_assess", "partial", "mismatch"),
    ("unable_to_assess", "not_visible", "mismatch"), ("unable_to_assess", "unable_to_assess", "match")])
def test_visibility_score_four_by_four_uses_gold_and_snapshot_only(gold_label, model_label, want):
    raw, gold = bundle(frozen=True)
    values = dict(visibility=gold_label, visible_subregions=[], occlusion=[], observation_scope=[],
        quality_limitations=["blur" if gold_label == "unable_to_assess" else "missing_view"])
    if gold_label == "clear":
        values.update(visible_subregions=["alar_base", "nasolabial_junction"],
            observation_scope=["alar_base"], quality_limitations=[])
    elif gold_label == "partial":
        values.update(visible_subregions=["alar_base"], observation_scope=["alar_base"])
    for row in gold["annotations"][:2]:
        row.update(values)
    gold["adjudications"][0].update({"final_" + name: value for name, value in values.items()})
    raw["model_regions"][0].update(gold_visibility=gold_label, model_visibility=model_label, display_status="hidden")
    for row in raw["reviews"][:2]:
        row["scores"] = unscored(hidden=True)
    raw["adjudications"][0]["final_scores"] = unscored(hidden=True)
    assert validate(raw, gold).model_regions[0].visibility_score == want


def test_c_final_must_be_internally_consistent_even_when_it_differs_from_both():
    raw, gold = conflict()
    raw["adjudications"][0]["final_scores"] = score(facts=dict(supported=3, contradicted=0, insufficient=0, unscorable=0))
    assert validate(raw, gold).adjudications[0].final_scores.facts.supported == 3
    raw["adjudications"][0]["final_scores"]["localization"] = "no_claim"
    invalid(raw, gold)


@pytest.mark.parametrize("location", ["review", "adjudication", "version", "snapshot", "attempt", "gold", "previous"])
def test_invalid_nested_or_external_models_never_echo_sensitive_input(location):
    raw, gold = bundle()
    previous = None
    if location == "review":
        raw["reviews"][0]["reviewer_id"] = "SYNTHETIC_PRIVATE_MARKER"
    elif location == "adjudication":
        raw["adjudications"][0]["adjudicator_id"] = "SYNTHETIC_PRIVATE_MARKER"
    elif location == "version":
        raw["scoring_versions"][0]["run_ids"] = ["SYNTHETIC_PRIVATE_MARKER"]
    elif location == "snapshot":
        raw["model_regions"][0]["model_visibility"] = "SYNTHETIC_PRIVATE_MARKER"
    elif location == "attempt":
        raw["attempts"][0]["experiment"]["private"] = "SYNTHETIC_PRIVATE_MARKER"
    elif location == "gold":
        gold["annotations"][0]["photo_path"] = "SYNTHETIC_PRIVATE_MARKER"
    else:
        previous = {"private": "SYNTHETIC_PRIVATE_MARKER"}
    invalid(raw, gold, previous=previous)


@pytest.mark.parametrize("mutation", ["facts", "score", "review", "snapshot", "version", "gold"])
def test_tampered_nested_pydantic_instances_are_revalidated(mutation):
    raw, gold = bundle()
    result = validate(raw, gold)
    if mutation == "facts":
        object.__setattr__(result.reviews[0].scores.facts, "supported", True)
    elif mutation == "score":
        object.__setattr__(result.reviews[0].scores, "decision", "normal")
    elif mutation == "review":
        object.__setattr__(result.reviews[0], "revision", "1")
    elif mutation == "snapshot":
        object.__setattr__(result.model_regions[0], "gold_visibility", "partial")
    elif mutation == "version":
        object.__setattr__(result.scoring_versions[0], "scoring_version", True)
    else:
        from meijian_v2.annotation_contract import validate_bundle
        gold = validate_bundle(gold)
        object.__setattr__(gold.adjudications[0], "final_visibility", "normal")
    invalid(result, gold)


@pytest.mark.parametrize("field,value", [("gold_version", True), ("gold_version", "1"),
    ("scoring_versions", {}), ("reviews", {}), ("adjudications", set()), ("attempts", iter(()))])
def test_container_and_version_strictness(field, value):
    raw, gold = bundle()
    raw[field] = value
    invalid(raw, gold)


def test_json_rejects_bad_time_duplicate_nested_key_and_boolean_count():
    raw, gold = bundle()
    encoded = json.dumps(raw, default=lambda value: value.isoformat())
    for text in (encoded.replace('"supported": 2', '"supported": true', 1),
            encoded.replace('"supported": 2', '"supported": 2, "supported": 2', 1),
            encoded.replace(time_at(5).isoformat(), 'SYNTHETIC_PRIVATE_MARKER', 1),
            encoded.replace(time_at(5).isoformat(), '2026-11-11T09:05:00', 1)):
        invalid(text, gold)


def test_differences_revalidates_instances_and_returns_fixed_error():
    raw, gold = bundle()
    parsed = validate(raw, gold)
    object.__setattr__(parsed.reviews[0].scores.facts, "supported", "SYNTHETIC_PRIVATE_MARKER")
    with pytest.raises(api().ModelScoringContractError) as exc:
        api().scoring_differences(parsed.reviews[0], parsed.reviews[1])
    assert str(exc.value) == "MODEL_SCORING_CONTRACT_INVALID" and exc.value.__context__ is None


def transfer_permission_case(permission, *, outcome="success", sent=True, real=True, frozen=True):
    # These flags describe fabricated history only; no real sample or API exists.
    raw, gold = bundle(frozen=frozen)
    gold["samples"][0].update(data_kind="real_authorized" if real else "synthetic",
        authorization_ref=uid(1700) if real else None, remote_transfer_permission=permission)
    raw["attempts"][0].update(data_kind="real_authorized" if real else "synthetic",
        sent=sent, remote_api_called=sent, outcome=outcome,
        error_code=None if outcome == "success" else (
            "EXECUTION_CANCELLED" if outcome == "cancelled" else
            "PROVIDER_TIMEOUT" if sent else "MODEL_NOT_CONFIGURED"))
    if outcome != "success":
        raw.update(reviews=[], adjudications=[])
        for row in raw["model_regions"]:
            row.update(model_visibility=None, additional_view_model=None, display_status="not_requested",
                reviewer_a=None, reviewer_b=None)
    return raw, gold


@pytest.mark.parametrize("permission", ["not_allowed", "unknown", "allowed"])
@pytest.mark.parametrize("outcome", ["success", "failed", "cancelled"])
@pytest.mark.parametrize("frozen", [False, True])
def test_p201_real_remote_history_requires_declared_transfer_permission(permission, outcome, frozen):
    from meijian_v2.annotation_contract import validate_bundle
    raw, gold = transfer_permission_case(permission, outcome=outcome, frozen=frozen)
    before = deepcopy((raw, gold))
    # Gold alone still permits local annotation without remote transfer permission.
    assert validate_bundle(gold).samples[0].remote_transfer_permission == permission
    if permission == "allowed":
        parsed = validate(raw, gold)
        assert parsed.attempts[0].remote_api_called is True
        assert parsed.attempts[0].outcome == outcome
    else:
        invalid(raw, gold)
    assert (raw, gold) == before


@pytest.mark.parametrize("permission", ["not_allowed", "unknown", "allowed"])
@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_p201_unsent_real_failure_and_cancellation_preserve_history(permission, outcome):
    raw, gold = transfer_permission_case(permission, outcome=outcome, sent=False)
    before = deepcopy((raw, gold))
    parsed = validate(raw, gold)
    assert parsed.attempts[0].model_dump(mode="python") == raw["attempts"][0]
    assert parsed.attempts[0].sent is False and parsed.attempts[0].remote_api_called is False
    assert parsed.reviews == parsed.adjudications == ()
    assert len(parsed.model_regions) == 4
    assert all(row.model_visibility is None and row.visibility_score == "unscorable"
        for row in parsed.model_regions)
    assert (raw, gold) == before


@pytest.mark.parametrize("permission", ["not_allowed", "unknown", "allowed"])
def test_p201_synthetic_remote_metadata_semantics_remain_unchanged(permission):
    raw, gold = transfer_permission_case(permission, real=False)
    before = deepcopy((raw, gold))
    assert validate(raw, gold).attempts[0].remote_api_called is True
    assert (raw, gold) == before
