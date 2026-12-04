"""02I-01: image-free human annotations, adjudications and version validation.

Identifiers, permissions and times are declarations, not proof of blind review.
No file/configuration/network IO or model-output scoring belongs in this module.
"""

import json
from collections import defaultdict
from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

REGIONS = ("B04", "B07", "B08", "C08")
SUBREGIONS = {
    "B04": frozenset({"alar_base", "nasolabial_junction"}),
    "B07": frozenset({"nasal_root", "nasal_bridge", "nasal_dorsum"}),
    "B08": frozenset({"nasal_tip", "nasal_ala", "columella"}),
    "C08": frozenset({"chin"}),
}
SEMANTIC_FIELDS = ("visibility", "visible_subregions", "occlusion", "quality_limitations", "observation_scope")
Region = Literal["B04", "B07", "B08", "C08"]
Visibility = Literal["clear", "partial", "not_visible", "unable_to_assess"]
Subregion = Literal["alar_base", "nasolabial_junction", "nasal_root", "nasal_bridge",
    "nasal_dorsum", "nasal_tip", "nasal_ala", "columella", "chin"]
AnonymousId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Version = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")]
PositiveInt = Annotated[int, Field(ge=1)]


# Accept JSON/Python arrays as immutable tuples; item models and scalars stay strict.
Subregions = Annotated[tuple[Subregion, ...], Field(strict=False)]
QualityLimitations = Annotated[tuple[Literal["blur", "exposure", "low_resolution", "low_detail", "missing_view"], ...], Field(strict=False)]


class AnnotationContractError(ValueError):
    def __init__(self):
        super().__init__("ANNOTATION_CONTRACT_INVALID")


def _require(condition):
    if not condition:
        raise ValueError("ANNOTATION_CONTRACT_INVALID")


def _check_observation(region, visibility, visible_subregions, occlusion, quality_limitations, observation_scope):
    for values in (visible_subregions, occlusion, observation_scope):
        _require(len(values) == len(set(values)) and set(values) <= SUBREGIONS[region])
    _require(len(quality_limitations) == len(set(quality_limitations)))
    _require(set(observation_scope) <= set(visible_subregions))
    if visibility in {"clear", "partial"}:
        _require(bool(observation_scope))
        if visibility == "clear":
            _require(set(visible_subregions) == SUBREGIONS[region])
            _require("missing_view" not in quality_limitations)
        else:
            _require(bool(occlusion or quality_limitations))
    else:
        _require(not visible_subregions and not observation_scope)
        if visibility == "not_visible":
            _require("missing_view" in quality_limitations or set(occlusion) == SUBREGIONS[region])
        elif visibility == "unable_to_assess":
            _require(bool(occlusion or set(quality_limitations) - {"missing_view"}))


def _require_authorization_ref(sample, real_source):
    granted = (sample.local_visual_review_allowed or sample.structured_label_storage_allowed
        or sample.remote_transfer_permission == "allowed")
    _require(not real_source or not granted or sample.authorization_ref is not None)


def _redacted_error(title):
    return ValidationError.from_exception_data(title, [{"type": "value_error", "loc": (),
        "input": None, "ctx": {"error": ValueError("ANNOTATION_CONTRACT_INVALID")}}])


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True,
        hide_input_in_errors=True, validate_default=True, revalidate_instances="always")

    @model_validator(mode="wrap")
    @classmethod
    def redact_validation(cls, value, handler):
        try:
            return handler(value)
        except ValueError:
            pass
        raise _redacted_error(cls.__name__)

    @classmethod
    def model_validate(cls, obj, **kwargs):
        try:
            if isinstance(obj, BaseModel):
                obj = obj.model_dump(mode="python", warnings=False)
            return super().model_validate(obj, **kwargs)
        except ValueError:
            pass
        raise _redacted_error(cls.__name__)

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        def pairs(items):
            result = {}
            for key, value in items:
                _require(key not in result)
                if key in {"submitted_at", "adjudicated_at", "frozen_at"} and type(value) is str:
                    value = datetime.fromisoformat(value)
                result[key] = value
            return result

        def constant(value):
            raise ValueError("ANNOTATION_CONTRACT_INVALID")

        try:
            # Decode declared ISO timestamps before payload-redacting wrap validation.
            return cls.model_validate(json.loads(json_data, object_pairs_hook=pairs, parse_constant=constant), **kwargs)
        except (ValueError, TypeError, RecursionError):
            pass
        raise _redacted_error(cls.__name__)


class SampleRegistration(_Record):
    dataset_id: AnonymousId
    dataset_version: Version
    photo_id: AnonymousId
    subject_group_id: AnonymousId
    data_kind: Literal["real_authorized", "synthetic"]
    split: Literal["development", "pilot", "frozen_test"]
    source_relation: Literal["original", "derived"]
    parent_photo_id: AnonymousId | None
    authorization_ref: AnonymousId | None = None
    view_declared: Literal["front", "left_oblique", "right_oblique", "left_profile", "right_profile", "unknown"] = "unknown"
    local_visual_review_allowed: bool
    structured_label_storage_allowed: bool
    remote_transfer_permission: Literal["not_allowed", "unknown", "allowed"]

    @model_validator(mode="after")
    def check_source(self):
        _require((self.parent_photo_id is None) == (self.source_relation == "original"))
        _require(self.parent_photo_id != self.photo_id)
        _require_authorization_ref(self, self.data_kind == "real_authorized")
        return self


class PhotoRegionAnnotation(_Record):
    annotation_id: AnonymousId
    dataset_id: AnonymousId
    dataset_version: Version
    photo_id: AnonymousId
    region_code: Region
    reviewer_id: AnonymousId
    rubric_version: Version
    revision: PositiveInt
    supersedes_annotation_id: AnonymousId | None
    submission_status: Literal["draft", "submitted"]
    visibility: Visibility | None
    visible_subregions: Subregions
    occlusion: Subregions
    quality_limitations: QualityLimitations
    observation_scope: Subregions
    submitted_at: AwareDatetime | None

    @model_validator(mode="after")
    def check_observation(self):
        _check_observation(self.region_code, **{name: getattr(self, name) for name in SEMANTIC_FIELDS})
        _require((self.submitted_at is not None) == (self.submission_status == "submitted"))
        if self.submission_status == "submitted":
            _require(self.visibility is not None)
        return self


class GoldAdjudication(_Record):
    adjudication_id: AnonymousId
    dataset_id: AnonymousId
    dataset_version: Version
    photo_id: AnonymousId
    region_code: Region
    revision: PositiveInt
    supersedes_adjudication_id: AnonymousId | None
    annotation_a_id: AnonymousId
    annotation_b_id: AnonymousId
    resolution_method: Literal["agreement", "third_reviewer"]
    adjudicator_id: AnonymousId | None
    final_visibility: Visibility | Literal["disputed"]
    final_visible_subregions: Subregions | None
    final_occlusion: Subregions | None
    final_quality_limitations: QualityLimitations | None
    final_observation_scope: Subregions | None
    reason_code: Literal["agreement", "visibility_difference", "visible_subregions_difference",
        "occlusion_difference", "quality_limitations_difference", "observation_scope_difference",
        "multiple_differences", "insufficient_evidence"]
    gold_version: PositiveInt
    status: Literal["resolved", "disputed"]
    adjudicated_at: AwareDatetime

    @model_validator(mode="after")
    def check_resolution(self):
        _require((self.status == "disputed") == (self.final_visibility == "disputed"))
        values = {name: getattr(self, "final_" + name) for name in SEMANTIC_FIELDS}
        if self.status == "disputed":
            _require(all(values[name] is None for name in SEMANTIC_FIELDS[1:]))
        else:
            _require(all(value is not None for value in values.values()))
            _check_observation(self.region_code, **values)
        if self.resolution_method == "agreement":
            _require(self.adjudicator_id is None and self.status == "resolved" and self.reason_code == "agreement")
        else:
            _require(self.adjudicator_id is not None and self.reason_code != "agreement")
            _require((self.reason_code == "insufficient_evidence") == (self.status == "disputed"))
        return self


class GoldVersion(_Record):
    gold_version: PositiveInt
    supersedes_gold_version: PositiveInt | None
    status: Literal["draft", "frozen"]
    frozen_at: AwareDatetime | None

    @model_validator(mode="after")
    def check_status(self):
        _require((self.status == "frozen") == (self.frozen_at is not None))
        return self


def _index(rows, field):
    result = {getattr(row, field): row for row in rows}
    _require(len(result) == len(rows))
    return result


def _annotation_key(row):
    return (row.dataset_id, row.dataset_version, row.photo_id, row.region_code, row.rubric_version, row.reviewer_id)


def _annotation_history(rows):
    histories = defaultdict(list)
    for row in rows:
        histories[_annotation_key(row)].append(row)
    for records in histories.values():
        records.sort(key=lambda row: row.revision)
        previous, last_submitted = None, None
        for revision, row in enumerate(records, 1):
            _require(row.revision == revision)
            _require(row.supersedes_annotation_id == (previous.annotation_id if previous else None))
            if row.submission_status == "submitted":
                _require(last_submitted is None or row.submitted_at >= last_submitted)
                last_submitted = row.submitted_at
            previous = row
    return histories


def _require_latest(row, at, histories):
    eligible = [item for item in histories[_annotation_key(row)]
        if item.submission_status == "submitted" and item.submitted_at <= at]
    _require(bool(eligible) and eligible[-1].annotation_id == row.annotation_id)


def _latest_adjudications(rows):
    histories = defaultdict(list)
    for row in rows:
        histories[(row.dataset_id, row.dataset_version, row.gold_version, row.photo_id, row.region_code)].append(row)
    latest = []
    for records in histories.values():
        records.sort(key=lambda row: row.revision)
        previous = None
        for revision, row in enumerate(records, 1):
            _require(row.revision == revision)
            _require(row.supersedes_adjudication_id == (previous.adjudication_id if previous else None))
            _require(previous is None or row.adjudicated_at >= previous.adjudicated_at)
            previous = row
        latest.append(records[-1])
    return tuple(latest)


def _require_pair_at(a, b, at, histories):
    reviewers = {key[-1] for key, records in histories.items()
        if key[:-1] == _annotation_key(a)[:-1] and any(
            item.submission_status == "submitted" and item.submitted_at <= at for item in records)}
    _require(reviewers == {a.reviewer_id, b.reviewer_id})
    _require_latest(a, at, histories)
    _require_latest(b, at, histories)


def _pair_differences(a, b):
    _require(_annotation_key(a)[:-1] == _annotation_key(b)[:-1])
    _require(a.annotation_id != b.annotation_id and a.reviewer_id != b.reviewer_id)
    _require(a.submission_status == b.submission_status == "submitted")
    return tuple(name for name in SEMANTIC_FIELDS if
        (getattr(a, name) != getattr(b, name) if name == "visibility"
         else set(getattr(a, name)) != set(getattr(b, name))))


def annotation_differences(a, b) -> tuple[str, ...]:
    """Names of differing substantive fields; never overwrite either submission."""
    try:
        return _pair_differences(PhotoRegionAnnotation.model_validate(a), PhotoRegionAnnotation.model_validate(b))
    except ValueError:
        pass
    raise AnnotationContractError()


class AnnotationBundle(_Record):
    schema_version: Literal["meijian.annotation.v1"]
    dataset_id: AnonymousId
    dataset_version: Version
    rubric_version: Literal["v0.1"]
    samples: Annotated[tuple[SampleRegistration, ...], Field(strict=False)]
    annotations: Annotated[tuple[PhotoRegionAnnotation, ...], Field(strict=False)]
    adjudications: Annotated[tuple[GoldAdjudication, ...], Field(strict=False)]
    gold_versions: Annotated[tuple[GoldVersion, ...], Field(strict=False)]

    @property
    def latest_adjudications(self) -> tuple[GoldAdjudication, ...]:
        """One effective head per Gold/photo/region; adjudications retains all history."""
        return _latest_adjudications(self.adjudications)

    @model_validator(mode="after")
    def check_links(self):
        samples = _index(self.samples, "photo_id")
        annotations = _index(self.annotations, "annotation_id")
        versions = _index(self.gold_versions, "gold_version")
        histories = _annotation_history(self.annotations)
        _index(self.adjudications, "adjudication_id")
        latest = self.latest_adjudications
        last_frozen = None
        for number, version in enumerate(sorted(self.gold_versions, key=lambda row: row.gold_version), 1):
            _require(version.gold_version == number)
            _require(version.supersedes_gold_version == (number - 1 if number > 1 else None))
            if number > 1:
                _require(versions[number - 1].status == "frozen")
            if version.status == "frozen":
                _require(last_frozen is None or version.frozen_at >= last_frozen)
                last_frozen = version.frozen_at
        for row in (*self.samples, *self.annotations, *self.adjudications):
            _require((row.dataset_id, row.dataset_version) == (self.dataset_id, self.dataset_version))
        subjects = {}
        permission_rank = {"not_allowed": 0, "unknown": 1, "allowed": 2}
        for row in self.samples:
            _require(row.subject_group_id not in subjects or subjects[row.subject_group_id] == row.split)
            subjects[row.subject_group_id] = row.split
            if row.parent_photo_id is not None:
                _require(row.parent_photo_id in samples)
                parent = samples[row.parent_photo_id]
                _require((row.subject_group_id, row.split) == (parent.subject_group_id, parent.split))
                _require(parent.data_kind != "synthetic" or row.data_kind == "synthetic")
                _require(not row.local_visual_review_allowed or parent.local_visual_review_allowed)
                _require(not row.structured_label_storage_allowed or parent.structured_label_storage_allowed)
                _require(permission_rank[row.remote_transfer_permission] <= permission_rank[parent.remote_transfer_permission])
            seen, current = set(), row
            real_source = row.data_kind == "real_authorized"
            while current.parent_photo_id is not None:
                _require(current.photo_id not in seen and current.parent_photo_id in samples)
                seen.add(current.photo_id)
                current = samples[current.parent_photo_id]
                real_source = real_source or current.data_kind == "real_authorized"
            _require_authorization_ref(row, real_source)
        photo_reviewers = defaultdict(set)
        for row in self.annotations:
            _require(row.photo_id in samples and row.rubric_version == self.rubric_version)
            sample = samples[row.photo_id]
            _require(sample.local_visual_review_allowed and sample.structured_label_storage_allowed)
            if row.submission_status == "submitted":
                photo_reviewers[row.photo_id].add(row.reviewer_id)
        _require(all(len(reviewers) <= 2 for reviewers in photo_reviewers.values()))
        for row in self.adjudications:
            _require(row.photo_id in samples and row.gold_version in versions)
            if row.gold_version > 1:
                _require(row.adjudicated_at >= versions[row.gold_version - 1].frozen_at)
            _require(row.annotation_a_id in annotations and row.annotation_b_id in annotations)
            a, b = annotations[row.annotation_a_id], annotations[row.annotation_b_id]
            _require((a.photo_id, a.region_code) == (row.photo_id, row.region_code))
            differences = _pair_differences(a, b)
            _require_pair_at(a, b, row.adjudicated_at, histories)
            if differences:
                _require(row.resolution_method == "third_reviewer")
                _require(row.adjudicator_id not in photo_reviewers[row.photo_id])
                _require(row.reason_code == "insufficient_evidence" or row.reason_code in
                    {name + "_difference" for name in differences} or
                    (row.reason_code == "multiple_differences" and len(differences) > 1))
            else:
                _require(row.resolution_method == "agreement" and row.final_visibility == a.visibility)
                _require(all(set(getattr(row, "final_" + name)) == set(getattr(a, name))
                    for name in SEMANTIC_FIELDS[1:]))
        expected = {(photo_id, region) for photo_id in samples for region in REGIONS}
        for version in self.gold_versions:
            if version.status != "frozen":
                continue
            rows = [row for row in latest if row.gold_version == version.gold_version]
            _require(bool(expected) and {(row.photo_id, row.region_code) for row in rows} == expected)
            for row in rows:
                _require(row.adjudicated_at <= version.frozen_at)
                _require_pair_at(annotations[row.annotation_a_id], annotations[row.annotation_b_id],
                    version.frozen_at, histories)
        return self


def _check_update(previous, current):
    _require((previous.dataset_id, previous.dataset_version, previous.rubric_version)
        == (current.dataset_id, current.dataset_version, current.rubric_version))
    for field, identifier in (("samples", "photo_id"), ("annotations", "annotation_id"),
            ("adjudications", "adjudication_id")):
        old = _index(getattr(previous, field), identifier)
        new = _index(getattr(current, field), identifier)
        _require(all(key in new and value == new[key] for key, value in old.items()))
    old_versions = _index(previous.gold_versions, "gold_version")
    new_versions = _index(current.gold_versions, "gold_version")
    for number, old in old_versions.items():
        _require(number in new_versions)
        new = new_versions[number]
        if old.status == "frozen":
            _require({row.adjudication_id for row in previous.adjudications if row.gold_version == number}
                == {row.adjudication_id for row in current.adjudications if row.gold_version == number})
        if old.status == "frozen" or new.status == "draft":
            _require(new == old)
        else:
            _require(new.gold_version == old.gold_version
                and new.supersedes_gold_version == old.supersedes_gold_version)
    if any(row.status == "frozen" for row in previous.gold_versions):
        _require({row.photo_id for row in previous.samples} == {row.photo_id for row in current.samples})


def validate_bundle(data, *, previous=None) -> AnnotationBundle:
    """Validate internally; only a trusted previous detects cross-snapshot overwrites.

    Initial imports may omit previous. A single JSON snapshot is not tamper-proof.
    No IO or implicit Gold generation.
    """
    try:
        current = AnnotationBundle.model_validate(data)
        if previous is not None:
            _check_update(AnnotationBundle.model_validate(previous), current)
        return current
    except ValueError:
        pass
    raise AnnotationContractError()
