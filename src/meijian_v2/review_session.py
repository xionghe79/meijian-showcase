"""J0: bounded, synthetic-only, in-memory human exercise (not authentication).

Normal callers receive role-filtered projections. Private attributes are not a
security boundary against arbitrary Python code in this same process.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import wraps
from io import BytesIO
from threading import RLock
from uuid import uuid4

from PIL import Image, ImageDraw

from .annotation_contract import REGIONS, SUBREGIONS, validate_bundle
from .model_scoring_contract import ScoreFields, scoring_differences, validate_scoring_bundle
from .scoring_evaluation_bridge import build_evaluation_bridge

SCENARIOS = ("standard", "hidden", "failed", "cancelled")


class ReviewSessionError(ValueError):
    def __init__(self):
        super().__init__("REVIEW_SESSION_INVALID")


def _require(condition):
    if not condition:
        raise ReviewSessionError()


def _now():
    return datetime.now(timezone.utc)


def _id():
    return uuid4().hex


def _guard(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            try:
                return method(self, *args, **kwargs)
            except (ValueError, TypeError, KeyError, RecursionError):
                pass
            raise ReviewSessionError()
    return call


@dataclass(frozen=True)
class RegionEvidence:
    region_code: str
    model_visibility: str | None
    additional_view_model: str | None
    display_status: str
    description: str | None
    uncertainty: str | None


@dataclass(frozen=True)
class ReviewView:
    mode: str
    scenario: str
    role: str
    sealed: bool
    outcome: str
    image_png: bytes
    regions: tuple[RegionEvidence, ...]
    scoring_version: int
    opinions_exposed: bool
    first_independent_scoring: bool


@dataclass(frozen=True)
class Comparison:
    region_code: str
    scores_a: ScoreFields
    scores_b: ScoreFields
    differences: tuple[str, ...]


@dataclass(frozen=True)
class _State:
    bundle: object
    sealed: frozenset[str]
    at: datetime
    c_evidence_viewed: bool = False
    opinions_exposed: bool = False


def _synthetic_image():
    # A schematic, never a facial measurement or evidence bounding box.
    with Image.new("RGB", (420, 420), "#f6f7fa") as image:
        draw = ImageDraw.Draw(image)
        draw.text((16, 14), "SYNTHETIC SCHEMATIC / NOT A REAL PHOTO", fill="#23324d")
        draw.ellipse((90, 48, 330, 382), fill="#f3d8bd", outline="#685b51", width=3)
        draw.arc((126, 135, 176, 155), 180, 350, fill="#685b51", width=3)
        draw.arc((244, 135, 294, 155), 190, 360, fill="#685b51", width=3)
        draw.line((210, 157, 196, 228, 222, 228), fill="#685b51", width=3)
        draw.arc((173, 272, 247, 295), 0, 180, fill="#685b51", width=3)
        for code, box, color in (
            ("B07", (197, 161, 223, 208), "#a7c6ed"),
            ("B08", (183, 214, 237, 240), "#c8a8dd"),
            ("B04", (162, 246, 258, 264), "#9fcdbb"),
            ("C08", (174, 320, 246, 352), "#e7bd78")):
            draw.rounded_rectangle(box, radius=5, fill=color, outline="#685b51")
            draw.text((box[2] + 8, box[1]), code, fill="#23324d")
        with BytesIO() as output:
            image.save(output, format="PNG")
            return output.getvalue()


def _synthetic_bundles(scenario):
    dataset, photo, subject, run = (_id() for _ in range(4))
    gold_reviewers = (_id(), _id())
    reviewers = {role: _id() for role in ("A", "B", "C")}
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    gold = dict(schema_version="meijian.annotation.v1", dataset_id=dataset,
        dataset_version="synthetic.j0.v1", rubric_version="v0.1", samples=[dict(
            dataset_id=dataset, dataset_version="synthetic.j0.v1", photo_id=photo,
            subject_group_id=subject, data_kind="synthetic", split="development",
            source_relation="original", parent_photo_id=None, authorization_ref=None,
            view_declared="front", local_visual_review_allowed=True,
            structured_label_storage_allowed=True, remote_transfer_permission="not_allowed")],
        annotations=[], adjudications=[], gold_versions=[dict(gold_version=1,
            supersedes_gold_version=None, status="frozen", frozen_at=epoch + timedelta(seconds=2))])
    for region in REGIONS:
        annotation_ids = (_id(), _id())
        visible = sorted(SUBREGIONS[region])
        for reviewer, identifier in zip(gold_reviewers, annotation_ids):
            gold["annotations"].append(dict(annotation_id=identifier, dataset_id=dataset,
                dataset_version="synthetic.j0.v1", photo_id=photo, region_code=region,
                reviewer_id=reviewer, rubric_version="v0.1", revision=1, supersedes_annotation_id=None,
                submission_status="submitted", visibility="clear", visible_subregions=visible,
                occlusion=[], quality_limitations=[], observation_scope=visible, submitted_at=epoch))
        gold["adjudications"].append(dict(adjudication_id=_id(), dataset_id=dataset,
            dataset_version="synthetic.j0.v1", photo_id=photo, region_code=region, revision=1,
            supersedes_adjudication_id=None, annotation_a_id=annotation_ids[0], annotation_b_id=annotation_ids[1],
            resolution_method="agreement", adjudicator_id=None, final_visibility="clear",
            final_visible_subregions=visible, final_occlusion=[], final_quality_limitations=[],
            final_observation_scope=visible, reason_code="agreement", gold_version=1, status="resolved",
            adjudicated_at=epoch + timedelta(seconds=1)))
    gold = validate_bundle(gold)
    success = scenario not in {"failed", "cancelled"}
    attempt = dict(run_id=run, photo_id=photo, subject_group=subject, data_kind="synthetic",
        split="development", view_observed="front", view_declared="front", mirror_declared="unknown",
        sent=scenario != "cancelled", remote_api_called=False,
        outcome="success" if success else scenario,
        error_code=None if success else "PROVIDER_TIMEOUT" if scenario == "failed" else "EXECUTION_CANCELLED",
        experiment=dict(requested_model="synthetic-model", resolved_revision=None,
            prompt_version="synthetic.j0.v1", validator_version="synthetic.j0.v1",
            preprocess_version="synthetic.j0.v1", freeze_version="v0.1",
            code_reference="7a3a04b1a19a7ce102383d1ad17eb41f913f3261"))
    snapshots, evidence = [], []
    for region, final in zip(REGIONS, gold.adjudications):
        hidden = success and scenario == "hidden" and region == "B04"
        display = "hidden" if hidden else "shown" if success else "not_requested"
        snapshots.append(dict(run_id=run, region_code=region, gold_adjudication_id=final.adjudication_id,
            gold_visibility=final.final_visibility, model_visibility="clear" if success else None,
            additional_view_model="not_needed" if success else None, display_status=display,
            reviewer_a=reviewers["A"] if success else None, reviewer_b=reviewers["B"] if success else None))
        evidence.append(RegionEvidence(region, "clear" if success else None, "not_needed" if success else None,
            display, f"{region}：标色区域可见，轮廓呈圆角。" if display == "shown" else None,
            "仅描述合成示意图；不能外推真人外观或医学意义。" if display == "shown" else None))
    raw = dict(schema_version="meijian.model_scoring.v1", dataset_id=dataset,
        dataset_version="synthetic.j0.v1", gold_version=1, attempts=[attempt], model_regions=snapshots,
        reviews=[], adjudications=[], scoring_versions=[dict(scoring_version=1,
            supersedes_scoring_version=None, run_ids=[run], status="draft", frozen_at=None)])
    return gold, validate_scoring_bundle(raw, gold_bundle=gold), tuple(evidence), reviewers


class ReviewSession:
    """One synthetic attempt; all updates validate a complete candidate first.

    Serialized by one lock for this tiny local session. Revisions are bounded
    to 20 rounds and 20 adjudications/round to keep retained history bounded.
    """

    def __init__(self, scenario="standard"):
        _require(type(scenario) is str and scenario in SCENARIOS)
        self._lock = RLock()
        self._scenario = scenario
        self._role = "A"
        self._gold, bundle, self._evidence, self._reviewers = _synthetic_bundles(scenario)
        self._image_png = _synthetic_image()
        self._state = _State(bundle, frozenset(), self._gold.gold_versions[0].frozen_at)

    def _open(self):
        _require(self._state is not None)

    def _c(self):
        self._open()
        _require(self._role == "C")
        _require(self._state.bundle.attempts[0].outcome != "success" or self._state.sealed == {"A", "B"})

    def _stamp(self):
        at = _now()
        _require(isinstance(at, datetime) and at.tzinfo is not None and at.utcoffset() is not None)
        return max(at, self._state.at + timedelta(microseconds=1))

    def _candidate(self, raw):
        return validate_scoring_bundle(raw, gold_bundle=self._gold, previous=self._state.bundle)

    def _scores(self, region, value):
        _require(type(value) is dict)
        evidence = next(row for row in self._evidence if row.region_code == region)
        if evidence.display_status == "hidden":
            _require(not value)
            return dict(facts=None, unscorable_segments=2, localization="unscorable",
                uncertainty_quality="unscorable", additional_view_assessed="unknown", correct_observation=False,
                error_tags=["TEXT_REDACTED"], safety_counts=None, decision="unscorable")
        _require(set(value) == set(ScoreFields.model_fields) - {"unscorable_segments"})
        _require("TEXT_REDACTED" not in value["error_tags"])
        return ScoreFields.model_validate(dict(value,
            unscorable_segments=2 if value["facts"] is None else 0)).model_dump(mode="python")

    def _heads(self, region):
        rows = self._state.bundle.reviews
        return tuple(next(row for row in reversed(rows) if row.region_code == region
            and row.reviewer_id == self._reviewers[role]) for role in ("A", "B"))

    @_guard
    def switch_role(self, role):
        self._open()
        _require(type(role) is str and role in {"A", "B", "C"})
        self._role = role

    @_guard
    def view(self):
        self._open()
        version = self._state.bundle.scoring_versions[-1].scoring_version
        view = ReviewView("human_exercise", self._scenario, self._role, self._role in self._state.sealed,
            self._state.bundle.attempts[0].outcome, self._image_png, self._evidence,
            version, self._state.opinions_exposed, version == 1 and not self._state.opinions_exposed)
        if self._role == "C":
            self._state = replace(self._state, c_evidence_viewed=True)
        return view

    @_guard
    def submit(self, rows):
        self._open()
        _require(self._role in {"A", "B"} and self._role not in self._state.sealed)
        bundle = self._state.bundle
        _require(bundle.attempts[0].outcome == "success" and bundle.scoring_versions[-1].status == "draft")
        _require(type(rows) is dict and set(rows) == set(REGIONS))
        raw, at = bundle.model_dump(mode="python"), self._stamp()
        reviewer = self._reviewers[self._role]
        for region in REGIONS:
            history = [row for row in bundle.reviews if row.region_code == region and row.reviewer_id == reviewer]
            prior = history[-1] if history else None
            raw["reviews"] += (dict(review_id=_id(), run_id=bundle.attempts[0].run_id, region_code=region,
                reviewer_id=reviewer, revision=len(history) + 1, supersedes_review_id=prior.review_id if prior else None,
                submission_status="submitted", submitted_at=at, scores=self._scores(region, rows[region])),)
        candidate = self._candidate(raw)
        self._state = replace(self._state, bundle=candidate, sealed=self._state.sealed | {self._role}, at=at)

    @_guard
    def comparisons(self):
        self._c()
        if self._state.bundle.attempts[0].outcome != "success":
            return ()
        comparisons = tuple(Comparison(region, deepcopy(self._heads(region)[0].scores),
            deepcopy(self._heads(region)[1].scores), scoring_differences(*self._heads(region))) for region in REGIONS)
        self._state = replace(self._state, opinions_exposed=True)
        return comparisons

    @_guard
    def adjudicate(self, choices):
        self._c()
        _require(self._state.c_evidence_viewed)
        bundle = self._state.bundle
        _require(bundle.attempts[0].outcome == "success" and bundle.scoring_versions[-1].status == "draft")
        differences = {region for region in REGIONS if scoring_differences(*self._heads(region))}
        _require(type(choices) is dict and set(choices) == differences)
        version = bundle.scoring_versions[-1].scoring_version
        raw, at = bundle.model_dump(mode="python"), self._stamp()
        for region in REGIONS:
            a, b = self._heads(region)
            history = [r for r in bundle.adjudications if r.scoring_version == version and r.region_code == region]
            _require(len(history) < 20)
            prior = history[-1] if history else None
            changed = region in differences
            final = (None if choices[region] is None else self._scores(region, choices[region])) if changed else a.scores
            raw["adjudications"] += (dict(adjudication_id=_id(), run_id=a.run_id, region_code=region,
                scoring_version=version, revision=len(history) + 1,
                supersedes_adjudication_id=prior.adjudication_id if prior else None,
                review_a_id=a.review_id, review_b_id=b.review_id,
                resolution_method="third_reviewer" if changed else "agreement",
                adjudicator_id=self._reviewers["C"] if changed else None,
                status="disputed" if final is None else "resolved", final_scores=final, adjudicated_at=at),)
        candidate = self._candidate(raw)
        self._state = replace(self._state, bundle=candidate, at=at)

    @_guard
    def scoring_snapshot(self):
        self._c()
        snapshot = deepcopy(self._state.bundle)
        if snapshot.attempts[0].outcome == "success":
            self._state = replace(self._state, opinions_exposed=True)
        return snapshot

    @_guard
    def result(self):
        self._c()
        return build_evaluation_bridge(self._state.bundle, gold_data=self._gold,
            scoring_version=self._state.bundle.scoring_versions[-1].scoring_version)

    @_guard
    def freeze(self):
        self._c()
        bundle = self._state.bundle
        _require(bundle.scoring_versions[-1].status == "draft")
        raw, at = bundle.model_dump(mode="python"), self._stamp()
        raw["scoring_versions"][-1].update(status="frozen", frozen_at=at)
        candidate = self._candidate(raw)
        result = build_evaluation_bridge(candidate, gold_data=self._gold,
            scoring_version=candidate.scoring_versions[-1].scoring_version, previous_scoring=bundle)
        self._state = replace(self._state, bundle=candidate, at=at)
        return result

    @_guard
    def revise(self):
        self._c()
        bundle = self._state.bundle
        prior = bundle.scoring_versions[-1]
        _require(prior.status == "frozen" and prior.scoring_version < 20)
        raw, at = bundle.model_dump(mode="python"), self._stamp()
        raw["scoring_versions"] += (dict(scoring_version=prior.scoring_version + 1,
            supersedes_scoring_version=prior.scoring_version, run_ids=prior.run_ids, status="draft", frozen_at=None),)
        candidate = self._candidate(raw)
        self._state = replace(self._state, bundle=candidate, sealed=frozenset(), at=at, c_evidence_viewed=False)

    @_guard
    def close(self):
        self._state = self._gold = self._image_png = self._evidence = self._reviewers = None
        self._role = None
