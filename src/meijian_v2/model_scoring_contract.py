"""02I-02: image-free, offline model scoring submissions and adjudications.

Identity, timestamps and model metadata are declarations, not proof of blind
review or visual accuracy. No configuration, file or network IO belongs here.
"""

from collections import defaultdict
from datetime import datetime
import json
from typing import Annotated, Literal, get_origin

from pydantic import (AwareDatetime, BaseModel, ConfigDict, Field, ValidationError,
    field_validator, model_validator)

from .annotation_contract import PositiveInt, validate_bundle
from .vision_evaluation import (AnonymousId, Attempt, ErrorTag, FactCounts,
    REGIONS, Region, RegionCase, SafetyCounts, Version, Visibility)

ERROR = "MODEL_SCORING_CONTRACT_INVALID"


class ModelScoringContractError(ValueError):
    def __init__(self):
        super().__init__(ERROR)


def _require(condition):
    if not condition:
        raise ModelScoringContractError()


def _redacted_error(title):
    return ValidationError.from_exception_data(title, [{"type": "value_error", "loc": (),
        "input": None, "ctx": {"error": ValueError(ERROR)}}])


def _decode(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            if key in {"submitted_at", "adjudicated_at", "frozen_at"} and type(value) is str:
                value = datetime.fromisoformat(value)
            result[key] = value
        return result

    def constant(value):
        raise ModelScoringContractError()

    _require(type(raw) is str)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True,
        hide_input_in_errors=True, validate_default=True, revalidate_instances="always")

    @field_validator("*", mode="before")
    @classmethod
    def check_arrays(cls, value, info):
        if get_origin(cls.model_fields[info.field_name].annotation) is tuple:
            _require(type(value) in {list, tuple})
        return value

    @model_validator(mode="wrap")
    @classmethod
    def redact_validation(cls, value, handler):
        try:
            return handler(value)
        except (ValueError, TypeError, RecursionError):
            pass
        raise _redacted_error(cls.__name__)

    @classmethod
    def model_validate(cls, obj, **kwargs):
        try:
            if isinstance(obj, BaseModel):
                obj = obj.model_dump(mode="python", warnings=False)
            return super().model_validate(obj, **kwargs)
        except (ValueError, TypeError, RecursionError):
            pass
        raise _redacted_error(cls.__name__)

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        try:
            return cls.model_validate(_decode(json_data), **kwargs)
        except (ValueError, TypeError, RecursionError):
            pass
        raise _redacted_error(cls.__name__)


class ScoreFields(_Record):
    """02H scoring dimensions; contextual semantics are checked by RegionCase."""

    facts: FactCounts | None
    unscorable_segments: Annotated[int, Field(ge=0, le=2)]
    localization: RegionCase.model_fields["localization"].annotation
    uncertainty_quality: RegionCase.model_fields["uncertainty_quality"].annotation
    additional_view_assessed: RegionCase.model_fields["additional_view_assessed"].annotation
    correct_observation: bool
    error_tags: Annotated[tuple[ErrorTag, ...], Field(strict=False, max_length=11)]
    safety_counts: SafetyCounts | None
    decision: RegionCase.model_fields["decision"].annotation

    @model_validator(mode="after")
    def check_tags(self):
        _require(len(self.error_tags) == len(set(self.error_tags)))
        return self


class ModelRegionSnapshot(_Record):
    run_id: AnonymousId
    region_code: Region
    gold_adjudication_id: AnonymousId
    gold_visibility: Visibility | Literal["disputed"]
    model_visibility: Visibility | None
    additional_view_model: RegionCase.model_fields["additional_view_model"].annotation
    display_status: RegionCase.model_fields["display_status"].annotation
    reviewer_a: AnonymousId | None
    reviewer_b: AnonymousId | None

    @property
    def visibility_score(self):
        """Derived, never accepted as an independently editable input."""
        if self.model_visibility is None:
            return "unscorable"
        if self.gold_visibility == "disputed":
            return "disputed"
        return "match" if self.gold_visibility == self.model_visibility else "mismatch"


class ModelScoreReview(_Record):
    review_id: AnonymousId
    run_id: AnonymousId
    region_code: Region
    reviewer_id: AnonymousId
    revision: PositiveInt
    supersedes_review_id: AnonymousId | None
    submission_status: Literal["draft", "submitted"]
    submitted_at: AwareDatetime | None
    scores: ScoreFields | None

    @model_validator(mode="after")
    def check_submission(self):
        _require((self.submission_status == "submitted") == (self.submitted_at is not None))
        _require(self.submission_status == "draft" or self.scores is not None)
        return self


class ModelScoreAdjudication(_Record):
    adjudication_id: AnonymousId
    run_id: AnonymousId
    region_code: Region
    scoring_version: PositiveInt
    revision: PositiveInt
    supersedes_adjudication_id: AnonymousId | None
    review_a_id: AnonymousId
    review_b_id: AnonymousId
    resolution_method: Literal["agreement", "third_reviewer"]
    adjudicator_id: AnonymousId | None
    status: Literal["resolved", "disputed"]
    final_scores: ScoreFields | None
    adjudicated_at: AwareDatetime

    @model_validator(mode="after")
    def check_resolution(self):
        _require((self.status == "disputed") == (self.final_scores is None))
        _require((self.resolution_method == "agreement") == (self.adjudicator_id is None))
        return self


class ScoringVersion(_Record):
    scoring_version: PositiveInt
    supersedes_scoring_version: PositiveInt | None
    run_ids: Annotated[tuple[AnonymousId, ...], Field(strict=False, min_length=1)]
    status: Literal["draft", "frozen"]
    frozen_at: AwareDatetime | None

    @model_validator(mode="after")
    def check_status(self):
        _require((self.status == "frozen") == (self.frozen_at is not None))
        _require(len(self.run_ids) == len(set(self.run_ids)))
        return self


def _index(rows, field):
    result = {getattr(row, field): row for row in rows}
    _require(len(result) == len(rows))
    return result


def _score_differences(a, b):
    return tuple(name for name in ScoreFields.model_fields if
        (set(a.error_tags) != set(b.error_tags) if name == "error_tags"
         else getattr(a, name) != getattr(b, name)))


def _pair_differences(a, b):
    _require((a.run_id, a.region_code) == (b.run_id, b.region_code))
    _require(a.review_id != b.review_id and a.reviewer_id != b.reviewer_id)
    _require(a.submission_status == b.submission_status == "submitted")
    return _score_differences(a.scores, b.scores)


def scoring_differences(review_a, review_b) -> tuple[str, ...]:
    """Compare all human scoring dimensions; snapshot fields cannot be overridden."""
    try:
        return _pair_differences(ModelScoreReview.model_validate(review_a),
            ModelScoreReview.model_validate(review_b))
    except (ValueError, TypeError, RecursionError):
        pass
    raise ModelScoringContractError()


def _check_score(scores, snapshot, reviewer):
    # Reuse the frozen 02H scoring semantics without exporting or inventing a case.
    # 02H Evaluation additionally requires a segment placeholder on successful
    # attempts with unknown fact counts (RegionCase alone cannot know outcome).
    _require(scores.facts is not None or scores.unscorable_segments > 0)
    RegionCase.model_validate(dict(run_id=snapshot.run_id, region_code=snapshot.region_code,
        gold_visibility=snapshot.gold_visibility, model_visibility=snapshot.model_visibility,
        visibility_score=snapshot.visibility_score, additional_view_model=snapshot.additional_view_model,
        display_status=snapshot.display_status, reviewer_a=reviewer, reviewer_b=None, adjudicated=False,
        **scores.model_dump(mode="json")))


def _review_key(row):
    return (row.run_id, row.region_code, row.reviewer_id)


def _review_histories(rows):
    histories = defaultdict(list)
    for row in rows:
        records = histories[_review_key(row)]
        prior = records[-1] if records else None
        _require(row.revision == len(records) + 1)
        _require(row.supersedes_review_id == (prior.review_id if prior else None))
        if row.submission_status == "submitted":
            submitted = [item for item in records if item.submission_status == "submitted"]
            _require(not submitted or row.submitted_at >= submitted[-1].submitted_at)
        records.append(row)
    return histories


def _adjudication_histories(rows):
    histories = defaultdict(list)
    for row in rows:
        records = histories[(row.scoring_version, row.run_id, row.region_code)]
        prior = records[-1] if records else None
        _require(row.revision == len(records) + 1)
        _require(row.supersedes_adjudication_id == (prior.adjudication_id if prior else None))
        _require(prior is None or row.adjudicated_at >= prior.adjudicated_at)
        records.append(row)
    return histories


def _require_latest(row, at, histories):
    eligible = [item for item in histories[_review_key(row)]
        if item.submission_status == "submitted" and item.submitted_at <= at]
    _require(bool(eligible) and eligible[-1].review_id == row.review_id)


class ModelScoringBundle(_Record):
    schema_version: Literal["meijian.model_scoring.v1"]
    dataset_id: AnonymousId
    dataset_version: Version
    gold_version: PositiveInt
    attempts: Annotated[tuple[Attempt, ...], Field(strict=False)]
    model_regions: Annotated[tuple[ModelRegionSnapshot, ...], Field(strict=False)]
    reviews: Annotated[tuple[ModelScoreReview, ...], Field(strict=False)]
    adjudications: Annotated[tuple[ModelScoreAdjudication, ...], Field(strict=False)]
    scoring_versions: Annotated[tuple[ScoringVersion, ...], Field(strict=False, min_length=1)]

    @property
    def latest_adjudications(self) -> tuple[ModelScoreAdjudication, ...]:
        """One effective head per version/run/region, retaining all original rows."""
        return tuple(records[-1] for records in _adjudication_histories(self.adjudications).values())

    @model_validator(mode="after")
    def check_links(self):
        attempts = _index(self.attempts, "run_id")
        reviews = _index(self.reviews, "review_id")
        versions = _index(self.scoring_versions, "scoring_version")
        _index(self.adjudications, "adjudication_id")
        histories = _review_histories(self.reviews)
        latest = self.latest_adjudications
        prior_version = None
        for number, version in enumerate(self.scoring_versions, 1):
            _require(version.scoring_version == number)
            _require(version.supersedes_scoring_version == (number - 1 if number > 1 else None))
            if prior_version is not None:
                _require(prior_version.status == "frozen")
                _require(set(prior_version.run_ids) <= set(version.run_ids))
                _require(version.frozen_at is None or version.frozen_at >= prior_version.frozen_at)
            prior_version = version
        snapshots, pairs = {}, {}
        for row in self.model_regions:
            key = (row.run_id, row.region_code)
            _require(key not in snapshots and row.run_id in attempts)
            snapshots[key] = row
            item = attempts[row.run_id]
            if item.outcome == "success":
                _require(row.model_visibility is not None and row.additional_view_model is not None)
                _require(row.reviewer_a is not None and row.reviewer_b is not None
                    and row.reviewer_a != row.reviewer_b)
                pair = (row.reviewer_a, row.reviewer_b)
                _require(item.photo_id not in pairs or pairs[item.photo_id] == pair)
                pairs[item.photo_id] = pair
            else:
                _require(row.model_visibility is None and row.additional_view_model is None
                    and row.display_status == "not_requested"
                    and row.reviewer_a is None and row.reviewer_b is None)
        _require(len(snapshots) == len(attempts) * 4)
        _require(set(attempts) == {run for version in self.scoring_versions for run in version.run_ids})
        for row in self.reviews:
            key = (row.run_id, row.region_code)
            _require(key in snapshots and attempts[row.run_id].outcome == "success")
            snapshot = snapshots[key]
            _require(row.reviewer_id in {snapshot.reviewer_a, snapshot.reviewer_b})
            if row.scores is not None:
                _check_score(row.scores, snapshot, row.reviewer_id)
        for row in self.adjudications:
            key = (row.run_id, row.region_code)
            _require(key in snapshots and attempts[row.run_id].outcome == "success")
            _require(row.scoring_version in versions and row.run_id in versions[row.scoring_version].run_ids)
            _require(row.review_a_id in reviews and row.review_b_id in reviews)
            snapshot = snapshots[key]
            a, b = reviews[row.review_a_id], reviews[row.review_b_id]
            _require((a.run_id, a.region_code) == key)
            _require((a.reviewer_id, b.reviewer_id) == (snapshot.reviewer_a, snapshot.reviewer_b))
            differences = _pair_differences(a, b)
            _require_latest(a, row.adjudicated_at, histories)
            _require_latest(b, row.adjudicated_at, histories)
            if row.scoring_version > 1:
                _require(row.adjudicated_at >= versions[row.scoring_version - 1].frozen_at)
            if differences:
                _require(row.resolution_method == "third_reviewer")
                _require(row.adjudicator_id not in pairs[attempts[row.run_id].photo_id])
            else:
                _require(row.resolution_method == "agreement")
                if row.final_scores is not None:
                    _require(not _score_differences(a.scores, row.final_scores))
                _require(row.status == "resolved" or snapshot.gold_visibility == "disputed")
            if snapshot.gold_visibility == "disputed":
                _require(row.status == "disputed")
            if row.final_scores is not None:
                _check_score(row.final_scores, snapshot, row.adjudicator_id or a.reviewer_id)
        for version in self.scoring_versions:
            if version.status != "frozen":
                continue
            expected = {(run_id, region) for run_id in version.run_ids
                if attempts[run_id].outcome == "success" for region in REGIONS}
            rows = [row for row in latest if row.scoring_version == version.scoring_version]
            _require({(row.run_id, row.region_code) for row in rows} == expected)
            for row in rows:
                _require(row.adjudicated_at <= version.frozen_at)
                _require_latest(reviews[row.review_a_id], version.frozen_at, histories)
                _require_latest(reviews[row.review_b_id], version.frozen_at, histories)
        return self


def _check_gold(current, gold):
    _require((current.dataset_id, current.dataset_version) == (gold.dataset_id, gold.dataset_version))
    versions = _index(gold.gold_versions, "gold_version")
    _require(current.gold_version in versions and versions[current.gold_version].status == "frozen")
    frozen_at = versions[current.gold_version].frozen_at
    _require(all(row.submitted_at is None or row.submitted_at >= frozen_at for row in current.reviews))
    _require(all(row.adjudicated_at >= frozen_at for row in current.adjudications))
    _require(all(row.frozen_at is None or row.frozen_at >= frozen_at for row in current.scoring_versions))
    samples = _index(gold.samples, "photo_id")
    latest = {(row.photo_id, row.region_code): row for row in gold.latest_adjudications
        if row.gold_version == current.gold_version}
    attempts = _index(current.attempts, "run_id")
    for row in current.attempts:
        _require(row.photo_id in samples)
        sample = samples[row.photo_id]
        _require((row.subject_group, row.data_kind, row.split)
            == (sample.subject_group_id, sample.data_kind, sample.split))
        _require(sample.local_visual_review_allowed and sample.structured_label_storage_allowed)
        if row.data_kind == "real_authorized" and row.remote_api_called:
            _require(sample.remote_transfer_permission == "allowed")
    for row in current.model_regions:
        key = (attempts[row.run_id].photo_id, row.region_code)
        _require(key in latest)
        target = latest[key]
        _require((row.gold_adjudication_id, row.gold_visibility)
            == (target.adjudication_id, target.final_visibility))


def _check_update(previous, current):
    _require((previous.dataset_id, previous.dataset_version, previous.gold_version)
        == (current.dataset_id, current.dataset_version, current.gold_version))
    for field, identifier in (("attempts", "run_id"), ("reviews", "review_id"),
            ("adjudications", "adjudication_id")):
        old = _index(getattr(previous, field), identifier)
        new = _index(getattr(current, field), identifier)
        _require(all(key in new and value == new[key] for key, value in old.items()))
    snapshots = {(row.run_id, row.region_code): row for row in current.model_regions}
    _require(all(snapshots.get((row.run_id, row.region_code)) == row for row in previous.model_regions))
    versions = _index(current.scoring_versions, "scoring_version")
    old_review_ids = {row.review_id for row in previous.reviews}
    for old in previous.scoring_versions:
        _require(old.scoring_version in versions)
        new = versions[old.scoring_version]
        _require((old.scoring_version, old.supersedes_scoring_version, old.run_ids)
            == (new.scoring_version, new.supersedes_scoring_version, new.run_ids))
        if old.status == "frozen" or new.status == "draft":
            _require(old == new)
        if old.status != "frozen":
            continue
        _require({row.adjudication_id for row in previous.adjudications if row.scoring_version == old.scoring_version}
            == {row.adjudication_id for row in current.adjudications if row.scoring_version == old.scoring_version})
        for row in current.reviews:
            if row.review_id not in old_review_ids and row.run_id in old.run_ids and row.submitted_at is not None:
                _require(row.submitted_at > old.frozen_at)


def validate_scoring_bundle(data, *, gold_bundle, previous=None) -> ModelScoringBundle:
    """Pure validation; external Gold and trusted history are explicit inputs."""
    try:
        current = ModelScoringBundle.model_validate_json(data) if type(data) is str else ModelScoringBundle.model_validate(data)
        gold = validate_bundle(gold_bundle)
        _check_gold(current, gold)
        if previous is not None:
            old = ModelScoringBundle.model_validate_json(previous) if type(previous) is str else ModelScoringBundle.model_validate(previous)
            _check_gold(old, gold)
            _check_update(old, current)
        return current
    except (ValueError, TypeError, RecursionError):
        pass
    raise ModelScoringContractError()
