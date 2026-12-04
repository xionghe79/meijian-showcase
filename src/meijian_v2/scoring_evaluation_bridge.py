"""Pure offline conversion of one explicit scoring version into 02H Evaluation.

Source validators own all annotation/scoring semantics. No file, configuration,
network IO, automatic summary, or visual-quality verdict belongs in this module.
"""

from dataclasses import dataclass
from typing import Literal

from . import annotation_contract, model_scoring_contract, vision_evaluation


class ScoringBridgeInputError(ValueError):
    def __init__(self):
        super().__init__("SCORING_BRIDGE_INPUT_INVALID")


@dataclass(frozen=True, slots=True)
class BridgeSource:
    dataset_id: str
    dataset_version: str
    gold_version: int
    scoring_version: int


@dataclass(frozen=True, slots=True)
class AttemptCounts:
    success: int
    failed: int
    cancelled: int


@dataclass(frozen=True, slots=True)
class BlockedCounts:
    unfrozen_versions: int
    disputed_regions: int
    missing_final_regions: int
    blocked_success_attempts: int
    gold_disputed_failure_regions: int


@dataclass(frozen=True, slots=True)
class BridgeResult:
    status: Literal["ready", "blocked"]
    source: BridgeSource
    attempt_counts: AttemptCounts
    blocked_counts: BlockedCounts
    evaluation: vision_evaluation.Evaluation | None


def _region_case(snapshot, gold_visibility, adjudication, *, success):
    common = dict(run_id=snapshot.run_id, region_code=snapshot.region_code,
        gold_visibility=gold_visibility, model_visibility=snapshot.model_visibility,
        visibility_score=snapshot.visibility_score, additional_view_model=snapshot.additional_view_model,
        display_status=snapshot.display_status, reviewer_a=snapshot.reviewer_a, reviewer_b=snapshot.reviewer_b)
    if not success:
        # Explicit no-draft placeholders; null counts are never fabricated zeros.
        return dict(common, facts=None, safety_counts=None, unscorable_segments=0,
            localization="unscorable", uncertainty_quality="unscorable", additional_view_assessed="unknown",
            correct_observation=False, error_tags=[], decision="unscorable", adjudicated=False)
    scores = adjudication.final_scores.model_dump(mode="python")
    scores["error_tags"] = list(adjudication.final_scores.error_tags)
    return dict(common, **scores, adjudicated=adjudication.resolution_method == "third_reviewer")


def _blocked_counts(version, attempts, heads, gold_heads):
    disputed, missing, affected = 0, 0, set()
    gold_disputed_failures = 0
    for item in attempts:
        if item.outcome != "success":
            gold_disputed_failures += sum(gold_heads[item.photo_id, region].final_visibility == "disputed"
                for region in vision_evaluation.REGIONS)
            continue
        for region in vision_evaluation.REGIONS:
            final = heads.get((version.scoring_version, item.run_id, region))
            if final is not None and final.status == "disputed":
                disputed += 1
                affected.add(item.run_id)
            elif final is None or final.final_scores is None:
                missing += 1
                affected.add(item.run_id)
    return BlockedCounts(int(version.status != "frozen"), disputed, missing, len(affected), gold_disputed_failures)


def _build(scoring_data, gold_data, scoring_version, previous_scoring, previous_gold):
    # Validate the entire source history before selecting any version or run.
    gold = annotation_contract.validate_bundle(gold_data, previous=previous_gold)
    scoring = model_scoring_contract.validate_scoring_bundle(scoring_data,
        gold_bundle=gold, previous=previous_scoring)
    if type(scoring_version) is not int or scoring_version < 1:
        raise ScoringBridgeInputError()
    version = next((row for row in scoring.scoring_versions if row.scoring_version == scoring_version), None)
    if version is None:
        raise ScoringBridgeInputError()
    attempts_by_id = {row.run_id: row for row in scoring.attempts}
    attempts = [attempts_by_id[run_id] for run_id in version.run_ids]
    source = BridgeSource(scoring.dataset_id, scoring.dataset_version, scoring.gold_version, scoring_version)
    counts = AttemptCounts(*(sum(row.outcome == outcome for row in attempts)
        for outcome in ("success", "failed", "cancelled")))
    heads = {(row.scoring_version, row.run_id, row.region_code): row for row in scoring.latest_adjudications}
    gold_heads = {(row.photo_id, row.region_code): row for row in gold.latest_adjudications
        if row.gold_version == scoring.gold_version}
    blocked = _blocked_counts(version, attempts, heads, gold_heads)
    if blocked.unfrozen_versions or blocked.blocked_success_attempts:
        return BridgeResult("blocked", source, counts, blocked, None)
    snapshots = {(row.run_id, row.region_code): row for row in scoring.model_regions}
    cases = []
    for item in attempts:
        for region in vision_evaluation.REGIONS:
            key = (item.run_id, region)
            cases.append(_region_case(snapshots[key], gold_heads[item.photo_id, region].final_visibility,
                heads.get((scoring_version, *key)), success=item.outcome == "success"))
    evaluation = vision_evaluation.validate_evaluation(dict(schema_version="meijian.evaluation.v1",
        attempts=list(attempts), region_cases=cases))
    return BridgeResult("ready", source, counts, blocked, evaluation)


def build_evaluation_bridge(scoring_data, *, gold_data, scoring_version,
        previous_scoring=None, previous_gold=None) -> BridgeResult:
    """Revalidate both sources and trusted histories; never mutate or persist inputs."""
    try:
        return _build(scoring_data, gold_data, scoring_version, previous_scoring, previous_gold)
    except (ValueError, TypeError, RecursionError):
        pass
    # Raise outside the handler so neither source payload nor exception chains leak.
    raise ScoringBridgeInputError()
