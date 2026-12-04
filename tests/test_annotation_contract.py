"""Only fabricated annotation metadata; never photos, model replies or keys."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib
import json

from pydantic import ValidationError
import pytest

REGIONS = ("B04", "B07", "B08", "C08")
SUBREGIONS = {"B04": ["alar_base", "nasolabial_junction"],
    "B07": ["nasal_root", "nasal_bridge", "nasal_dorsum"],
    "B08": ["nasal_tip", "nasal_ala", "columella"], "C08": ["chin"]}


def api():
    try:
        return importlib.import_module("meijian_v2.annotation_contract")
    except ModuleNotFoundError:
        pytest.fail("02I-01 annotation contract is not implemented")


def uid(number):
    return f"{number:032x}"


def time_at(minutes):
    return datetime(2026, 11, 11, 9, tzinfo=timezone.utc) + timedelta(minutes=minutes)


def sample(number=1, **changes):
    return dict(dataset_id=uid(1), dataset_version="v1", photo_id=uid(100 + number),
        subject_group_id=uid(201), data_kind="synthetic", split="development",
        source_relation="original", parent_photo_id=None, view_declared="front",
        authorization_ref=None,
        local_visual_review_allowed=True, structured_label_storage_allowed=True,
        remote_transfer_permission="not_allowed") | changes


def annotation(number=101, region="B04", *, photo=1, reviewer=1, **changes):
    return dict(annotation_id=uid(number), dataset_id=uid(1), dataset_version="v1",
        photo_id=uid(100 + photo), region_code=region, reviewer_id=uid(500 + reviewer),
        rubric_version="v0.1", revision=1, supersedes_annotation_id=None,
        submission_status="submitted", visibility="clear",
        visible_subregions=list(SUBREGIONS[region]), occlusion=[], quality_limitations=[],
        observation_scope=[SUBREGIONS[region][0]], submitted_at=time_at(1)) | changes


def adjudication(number=3001, region="B04", *, photo=1, **changes):
    base = photo * 100 + REGIONS.index(region) * 10
    return dict(adjudication_id=uid(number), dataset_id=uid(1), dataset_version="v1",
        photo_id=uid(100 + photo), region_code=region,
        revision=1, supersedes_adjudication_id=None,
        annotation_a_id=uid(base + 1), annotation_b_id=uid(base + 2),
        resolution_method="agreement", adjudicator_id=None, final_visibility="clear",
        final_visible_subregions=list(SUBREGIONS[region]), final_occlusion=[], final_quality_limitations=[],
        final_observation_scope=[SUBREGIONS[region][0]], reason_code="agreement",
        gold_version=1, status="resolved", adjudicated_at=time_at(2)) | changes


def gold_version(number=1, **changes):
    return dict(gold_version=number, supersedes_gold_version=None if number == 1 else number - 1,
        status="draft", frozen_at=None) | changes


def bundle(photos=1):
    result = dict(schema_version="meijian.annotation.v1", dataset_id=uid(1),
        dataset_version="v1", rubric_version="v0.1", samples=[], annotations=[],
        adjudications=[], gold_versions=[gold_version()])
    for photo in range(1, photos + 1):
        result["samples"].append(sample(photo))
        for index, region in enumerate(REGIONS):
            for reviewer in (1, 2):
                result["annotations"].append(annotation(photo * 100 + index * 10 + reviewer,
                    region, photo=photo, reviewer=reviewer))
            result["adjudications"].append(adjudication(3000 + photo * 10 + index, region, photo=photo))
    return result


def encode(raw):
    return json.dumps(raw, default=lambda value: value.isoformat().replace("+00:00", "Z"))


def disagreement(*, disputed=False):
    raw = bundle()
    raw["annotations"][1].update(visibility="partial", visible_subregions=["alar_base"],
        quality_limitations=["missing_view"])
    raw["adjudications"][0].update(resolution_method="third_reviewer", adjudicator_id=uid(503),
        final_visibility="disputed" if disputed else "partial",
        final_visible_subregions=None if disputed else ["alar_base"],
        final_occlusion=None if disputed else [],
        final_quality_limitations=None if disputed else ["missing_view"],
        final_observation_scope=None if disputed else ["alar_base"],
        reason_code="insufficient_evidence" if disputed else "visibility_difference",
        status="disputed" if disputed else "resolved")
    return raw


def test_agreement_bundle_keeps_individual_submissions_and_json_roundtrip():
    mod = api()
    raw = bundle()
    parsed = mod.validate_bundle(raw)
    assert isinstance(parsed, mod.AnnotationBundle)
    assert isinstance(parsed.samples[0], mod.SampleRegistration)
    assert isinstance(parsed.annotations[0], mod.PhotoRegionAnnotation)
    assert isinstance(parsed.adjudications[0], mod.GoldAdjudication)
    assert parsed.model_dump(mode="json") == json.loads(encode(raw))
    assert mod.AnnotationBundle.model_validate_json(encode(raw)) == parsed
    assert parsed.annotations[0].reviewer_id != parsed.annotations[1].reviewer_id


@pytest.mark.parametrize("disputed", [False, True])
def test_third_person_resolution_or_disputed_preserves_original_labels(disputed):
    mod = api()
    raw = disagreement(disputed=disputed)
    before = deepcopy(raw)
    parsed = mod.validate_bundle(raw)
    assert parsed.annotations[0].visibility == "clear"
    assert parsed.annotations[1].visibility == "partial"
    assert parsed.adjudications[0].final_visibility == ("disputed" if disputed else "partial")
    assert raw == before


def test_difference_detection_compares_all_semantic_fields_but_not_set_order():
    mod = api()
    a = annotation(101, visible_subregions=["alar_base", "nasolabial_junction"], observation_scope=["alar_base", "nasolabial_junction"])
    b = annotation(102, reviewer=2, visible_subregions=["nasolabial_junction", "alar_base"], observation_scope=["nasolabial_junction", "alar_base"])
    assert mod.annotation_differences(a, b) == ()
    b.update(visibility="partial", visible_subregions=["alar_base"], observation_scope=["alar_base"],
        occlusion=["nasolabial_junction"], quality_limitations=["low_detail"])
    assert mod.annotation_differences(a, b) == ("visibility", "visible_subregions", "occlusion", "quality_limitations", "observation_scope")


@pytest.mark.parametrize("mutation", ["same_reviewer", "c_is_a", "c_is_b", "unknown_a", "same_annotation",
    "wrong_dataset", "wrong_version", "wrong_photo", "wrong_region", "different_rubric", "draft_reference"])
def test_rejects_invalid_pair_and_adjudication_references(mutation):
    mod = api()
    raw = disagreement()
    if mutation == "same_reviewer":
        raw["annotations"][1]["reviewer_id"] = uid(501)
    elif mutation.startswith("c_is_"):
        raw["adjudications"][0]["adjudicator_id"] = uid(501 if mutation == "c_is_a" else 502)
    elif mutation == "unknown_a":
        raw["adjudications"][0]["annotation_a_id"] = uid(9999)
    elif mutation == "same_annotation":
        raw["adjudications"][0]["annotation_b_id"] = uid(101)
    elif mutation == "wrong_dataset":
        raw["annotations"][1]["dataset_id"] = uid(2)
    elif mutation == "wrong_version":
        raw["annotations"][1]["dataset_version"] = "v2"
    elif mutation == "wrong_photo":
        raw["adjudications"][0]["photo_id"] = uid(9999)
    elif mutation == "wrong_region":
        raw["adjudications"][0].update(region_code="B07", final_observation_scope=["nasal_root"])
    elif mutation == "different_rubric":
        raw["annotations"][1]["rubric_version"] = "v0.2"
    else:
        raw["annotations"][1].update(submission_status="draft", submitted_at=None)
    with pytest.raises(mod.AnnotationContractError, match="^ANNOTATION_CONTRACT_INVALID$"):
        mod.validate_bundle(raw)


@pytest.mark.parametrize("mutation", ["false_agreement", "unneeded_c", "wrong_agreement_value", "wrong_scope",
    "missing_c", "wrong_reason", "disputed_with_scope", "resolved_disputed", "missing_annotation"])
def test_resolution_method_and_reason_must_match_actual_difference(mutation):
    mod = api()
    raw = disagreement() if mutation not in {"unneeded_c", "wrong_agreement_value", "wrong_scope"} else bundle()
    item = raw["adjudications"][0]
    if mutation == "false_agreement":
        item.update(resolution_method="agreement", adjudicator_id=None, reason_code="agreement")
    elif mutation == "unneeded_c":
        item.update(resolution_method="third_reviewer", adjudicator_id=uid(503), reason_code="visibility_difference")
    elif mutation == "wrong_agreement_value":
        item["final_visibility"] = "partial"
    elif mutation == "wrong_scope":
        item["final_observation_scope"] = ["nasolabial_junction"]
    elif mutation == "missing_c":
        item["adjudicator_id"] = None
    elif mutation == "wrong_reason":
        item["reason_code"] = "occlusion_difference"
    elif mutation == "disputed_with_scope":
        item.update(status="disputed", final_visibility="disputed", reason_code="insufficient_evidence")
    elif mutation == "resolved_disputed":
        item["final_visibility"] = "disputed"
    else:
        raw["annotations"].pop(0)
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(raw)


def test_incomplete_bundle_can_hold_registration_and_a_single_draft():
    mod = api()
    raw = bundle()
    raw.update(adjudications=[], gold_versions=[], annotations=[annotation(101,
        submission_status="draft", submitted_at=None, visibility=None,
        visible_subregions=[], observation_scope=[])])
    assert len(mod.validate_bundle(raw).annotations) == 1


@pytest.mark.parametrize("field", ["local_visual_review_allowed", "structured_label_storage_allowed"])
def test_local_review_and_storage_permissions_are_required(field):
    mod = api()
    raw = bundle()
    raw["samples"][0][field] = False
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(raw)


def test_remote_permission_is_not_a_gold_or_execution_permission():
    mod = api()
    for permission in ("not_allowed", "unknown", "allowed"):
        raw = bundle()
        raw["samples"][0]["remote_transfer_permission"] = permission
        assert mod.validate_bundle(raw).samples[0].remote_transfer_permission == permission


def test_same_subject_multi_photo_multi_view_stays_in_same_split():
    mod = api()
    raw = bundle(photos=2)
    raw["samples"][1]["view_declared"] = "left_profile"
    parsed = mod.validate_bundle(raw)
    assert len(parsed.adjudications) == 8
    assert {row.photo_id for row in parsed.adjudications} == {uid(101), uid(102)}


@pytest.mark.parametrize("mutation", ["subject_cross_split", "duplicate_photo", "missing_parent", "derived_cross_split",
    "derived_other_subject", "derived_privilege", "real_from_synthetic", "source_cycle"])
def test_sample_uniqueness_lineage_and_split_constraints(mutation):
    mod = api()
    raw = bundle(photos=2)
    a, b = raw["samples"]
    if mutation == "subject_cross_split":
        b["split"] = "frozen_test"
    elif mutation == "duplicate_photo":
        b["photo_id"] = a["photo_id"]
    else:
        a["data_kind"] = "real_authorized"
        a["authorization_ref"] = uid(700)
        b.update(source_relation="derived", parent_photo_id=a["photo_id"], authorization_ref=uid(700))
        if mutation == "missing_parent":
            b["parent_photo_id"] = uid(9999)
        elif mutation == "derived_cross_split":
            b["split"] = "pilot"
        elif mutation == "derived_other_subject":
            b["subject_group_id"] = uid(9999)
        elif mutation == "derived_privilege":
            b["remote_transfer_permission"] = "allowed"
        elif mutation == "real_from_synthetic":
            a["data_kind"], b["data_kind"] = "synthetic", "real_authorized"
        else:
            a.update(source_relation="derived", parent_photo_id=b["photo_id"], data_kind="synthetic")
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(raw)


def test_real_derived_synthetic_sample_preserves_parent_and_subject():
    mod = api()
    raw = bundle(photos=2)
    raw["samples"][0]["data_kind"] = "real_authorized"
    raw["samples"][0]["authorization_ref"] = uid(700)
    raw["samples"][1].update(source_relation="derived", parent_photo_id=uid(101), authorization_ref=uid(700))
    parsed = mod.validate_bundle(raw)
    assert parsed.samples[1].parent_photo_id == parsed.samples[0].photo_id
    assert parsed.samples[1].subject_group_id == parsed.samples[0].subject_group_id


@pytest.mark.parametrize("field,value", [("visibility", "normal"), ("region_code", "B09"),
    ("revision", True), ("revision", 0), ("revision", "1"), ("revision", 1.5),
    ("visible_subregions", ["chin"]), ("occlusion", ["eye"]),
    ("quality_limitations", ["diagnosis"]), ("submitted_at", datetime(2026, 11, 11)),
    ("observation_scope", []), ("reviewer_id", "SYNTHETIC_PRIVATE_MARKER")])
def test_strict_annotation_values_reject_bad_labels_counts_or_time(field, value):
    mod = api()
    raw = bundle()
    raw["annotations"][0][field] = value
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(raw)


def test_extra_sensitive_or_model_fields_are_rejected_without_echo():
    mod = api()
    for key in ("photo_path", "photo_bytes", "photo_hash", "model_output", "model_visibility"):
        raw = bundle()
        raw["annotations"][0][key] = "SYNTHETIC_PRIVATE_MARKER"
        with pytest.raises(mod.AnnotationContractError) as exc:
            mod.validate_bundle(raw)
        assert str(exc.value) == "ANNOTATION_CONTRACT_INVALID"
        assert exc.value.__context__ is None
    with pytest.raises(ValidationError) as exc:
        mod.PhotoRegionAnnotation(**(annotation() | {"private": "SYNTHETIC_PRIVATE_MARKER"}))
    assert "SYNTHETIC_PRIVATE_MARKER" not in str(exc.value)
    assert exc.value.errors()[0]["input"] is None


def frozen_bundle():
    raw = bundle()
    raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    return raw


def revised_bundle():
    raw = frozen_bundle()
    raw["annotations"].append(annotation(9001, revision=2, supersedes_annotation_id=uid(101),
        visibility="partial", visible_subregions=["alar_base"],
        quality_limitations=["missing_view"], submitted_at=time_at(5)))
    raw["gold_versions"].append(gold_version(2, status="frozen", frozen_at=time_at(7)))
    for old in list(raw["adjudications"]):
        new = old | dict(adjudication_id=uid(int(old["adjudication_id"], 16) + 1000),
            gold_version=2, adjudicated_at=time_at(6))
        if new["region_code"] == "B04":
            new.update(annotation_a_id=uid(9001), resolution_method="third_reviewer",
                adjudicator_id=uid(503), reason_code="visibility_difference", final_visibility="partial",
                final_visible_subregions=["alar_base"], final_quality_limitations=["missing_view"])
        raw["adjudications"].append(new)
    return raw


@pytest.mark.parametrize("mutation", ["duplicate_revision", "missing_previous", "skipped_revision",
    "wrong_previous", "changed_reviewer", "backdated_submission", "branch"])
def test_revision_history_is_contiguous_linked_and_non_branching(mutation):
    mod = api()
    raw = bundle()
    new = annotation(9001, revision=2, supersedes_annotation_id=uid(101), submitted_at=time_at(5))
    if mutation == "duplicate_revision":
        new.update(revision=1, supersedes_annotation_id=None)
    elif mutation == "missing_previous":
        new["supersedes_annotation_id"] = None
    elif mutation == "skipped_revision":
        new["revision"] = 3
    elif mutation == "wrong_previous":
        new["supersedes_annotation_id"] = uid(9999)
    elif mutation == "changed_reviewer":
        new["reviewer_id"] = uid(502)
    elif mutation == "backdated_submission":
        new["submitted_at"] = time_at(0)
    else:
        raw["annotations"].append(new)
        new = new | dict(annotation_id=uid(9002), revision=3)  # Still points to revision 1.
    raw["annotations"].append(new)
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(raw)


def test_new_revision_and_gold_version_keep_frozen_old_evidence():
    mod = api()
    before = mod.validate_bundle(frozen_bundle())
    raw = revised_bundle()
    after = mod.validate_bundle(raw, previous=before)
    assert len(after.annotations) == 9
    assert after.annotations[0] == before.annotations[0]
    assert after.adjudications[0] == before.adjudications[0]
    assert after.gold_versions[0] == before.gold_versions[0]
    assert after.adjudications[4].annotation_a_id == uid(9001)
    assert after.gold_versions[1].supersedes_gold_version == 1


def test_draft_opinion_is_submitted_as_a_new_revision_without_overwrite():
    mod = api()
    old = bundle()
    old.update(adjudications=[], gold_versions=[], annotations=[annotation(101,
        submission_status="draft", submitted_at=None, visibility=None,
        visible_subregions=[], observation_scope=[])])
    new = deepcopy(old)
    new["annotations"].append(annotation(9001, revision=2, supersedes_annotation_id=uid(101)))
    parsed = mod.validate_bundle(new, previous=old)
    assert parsed.annotations[0].submission_status == "draft"
    assert parsed.annotations[1].submission_status == "submitted"


@pytest.mark.parametrize("mutation", ["annotation", "adjudication", "sample", "freeze_time", "unfreeze", "discard_versions"])
def test_previous_snapshot_rejects_overwrite_or_deletion(mutation):
    mod = api()
    old = frozen_bundle()
    new = deepcopy(old)
    if mutation == "annotation":
        new["annotations"][0]["observation_scope"] = ["nasolabial_junction"]
        new["annotations"][1]["observation_scope"] = ["nasolabial_junction"]
        new["adjudications"][0]["final_observation_scope"] = ["nasolabial_junction"]
    elif mutation == "adjudication":
        new["adjudications"][0]["adjudicated_at"] = time_at(2.5)
    elif mutation == "sample":
        new["samples"][0]["remote_transfer_permission"] = "allowed"
    elif mutation == "freeze_time":
        new["gold_versions"][0]["frozen_at"] = time_at(4)
    elif mutation == "unfreeze":
        new["gold_versions"][0].update(status="draft", frozen_at=None)
    else:
        new.update(adjudications=[], gold_versions=[])
    mod.validate_bundle(new)  # Internally consistent; only the trusted previous catches replacement.
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(new, previous=old)


def test_update_does_not_allow_deleting_original_submissions_from_draft():
    mod = api()
    old = bundle()
    old["adjudications"] = []
    new = deepcopy(old)
    new["annotations"].pop()
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(new, previous=old)


@pytest.mark.parametrize("missing_region", REGIONS)
def test_freeze_rejects_any_missing_region_but_draft_allows_partial_work(missing_region):
    mod = api()
    raw = bundle()
    raw["adjudications"] = [row for row in raw["adjudications"] if row["region_code"] != missing_region]
    assert len(mod.validate_bundle(raw).adjudications) == 3
    raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(raw)


def test_freeze_requires_every_registered_photo_and_nonempty_dataset():
    mod = api()
    for raw in (bundle(photos=2), bundle()):
        if len(raw["samples"]) == 2:
            raw["adjudications"] = [row for row in raw["adjudications"] if row["photo_id"] == uid(101)]
        else:
            raw.update(samples=[], annotations=[], adjudications=[])
        raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
        with pytest.raises(mod.AnnotationContractError):
            mod.validate_bundle(raw)


def test_completed_draft_can_freeze_and_explicit_disputed_is_not_pass():
    mod = api()
    for raw in (bundle(), disagreement(disputed=True)):
        new = deepcopy(raw)
        new["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
        parsed = mod.validate_bundle(new, previous=raw)
        assert parsed.gold_versions[0].status == "frozen"
        assert parsed.adjudications[0].status == raw["adjudications"][0]["status"]
        assert "pass" not in parsed.model_dump_json().lower()


@pytest.mark.parametrize("mutation", ["stale_at_adjudication", "stale_at_freeze", "adjudicated_before_submission",
    "frozen_before_adjudication", "missing_gold_parent", "skipped_gold_version"])
def test_gold_version_chain_times_and_latest_submitted_references(mutation):
    mod = api()
    raw = revised_bundle()
    if mutation == "stale_at_adjudication":
        raw["adjudications"][4].update(annotation_a_id=uid(101), resolution_method="agreement",
            adjudicator_id=None, final_visibility="clear", reason_code="agreement",
            final_visible_subregions=list(SUBREGIONS["B04"]), final_quality_limitations=[])
    elif mutation == "stale_at_freeze":
        raw["gold_versions"] = [gold_version(1, status="frozen", frozen_at=time_at(8))]
        raw["adjudications"] = raw["adjudications"][:4]
    elif mutation == "adjudicated_before_submission":
        raw["adjudications"][4]["adjudicated_at"] = time_at(0)
    elif mutation == "frozen_before_adjudication":
        raw["gold_versions"][1]["frozen_at"] = time_at(4)
    elif mutation == "missing_gold_parent":
        raw["gold_versions"][1]["supersedes_gold_version"] = None
    else:
        raw["gold_versions"][1].update(gold_version=3, supersedes_gold_version=1)
        for row in raw["adjudications"][4:]:
            row["gold_version"] = 3
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(raw)


def test_frozen_dataset_membership_cannot_grow_in_place():
    mod = api()
    old = frozen_bundle()
    new = deepcopy(old)
    new["samples"].append(sample(2))
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(new, previous=old)


def test_models_are_deeply_immutable_and_revalidated_at_public_boundary():
    mod = api()
    parsed = mod.validate_bundle(bundle())
    with pytest.raises(ValidationError):
        parsed.annotations[0].visibility = "partial"
    with pytest.raises(TypeError):
        parsed.annotations[0].observation_scope[0] = "nasolabial_junction"
    assert isinstance(parsed.annotations, tuple)
    bad = parsed.model_copy(update={"annotations": (parsed.annotations[0].model_copy(update={"revision": True}), *parsed.annotations[1:])})
    with pytest.raises(mod.AnnotationContractError):
        mod.validate_bundle(bad)


@pytest.mark.parametrize("raw", ["not json SYNTHETIC_PRIVATE_MARKER", "NaN", "[" * 1500 + "]" * 1500])
def test_json_errors_do_not_echo_raw_input(raw):
    mod = api()
    with pytest.raises(ValidationError) as exc:
        mod.AnnotationBundle.model_validate_json(raw)
    assert "SYNTHETIC_PRIVATE_MARKER" not in str(exc.value)
    assert exc.value.errors()[0]["input"] is None


def test_json_rejects_duplicate_keys_and_boolean_revision():
    mod = api()
    for raw in (encode(bundle()).replace('"revision": 1', '"revision": 1, "revision": 1', 1),
                encode(bundle()).replace('"revision": 1', '"revision": true', 1)):
        with pytest.raises(ValidationError):
            mod.AnnotationBundle.model_validate_json(raw)


@pytest.mark.parametrize("region,missing", [("B04", "alar_base"), ("B04", "nasolabial_junction"),
    ("B07", "nasal_root"), ("B07", "nasal_bridge"), ("B07", "nasal_dorsum"),
    ("B08", "nasal_tip"), ("B08", "nasal_ala"), ("B08", "columella")])
def test_review_p1_01_clear_rejects_each_missing_key_subregion(region, missing):
    visible = [value for value in SUBREGIONS[region] if value != missing]
    raw = annotation(region=region, visible_subregions=visible, observation_scope=visible)
    with pytest.raises(ValidationError):
        api().PhotoRegionAnnotation.model_validate(raw)


def test_review_p1_01_nasal_tip_alone_cannot_claim_b08_clear():
    with pytest.raises(ValidationError):
        api().PhotoRegionAnnotation.model_validate(annotation(region="B08",
            visible_subregions=["nasal_tip"], observation_scope=["nasal_tip"]))


@pytest.mark.parametrize("region", REGIONS)
def test_review_p1_01_clear_visibility_and_observation_scope_are_independent(region):
    parsed = api().PhotoRegionAnnotation.model_validate(annotation(region=region))
    assert set(parsed.visible_subregions) == set(SUBREGIONS[region])
    assert parsed.observation_scope == (SUBREGIONS[region][0],)
    if region == "C08":
        with pytest.raises(ValidationError):
            api().PhotoRegionAnnotation.model_validate(annotation(region=region,
                visible_subregions=[], observation_scope=[]))


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("visibility", ["partial", "not_visible", "unable_to_assess"])
def test_review_p1_01_keeps_legal_non_clear_states(region, visibility):
    raw = annotation(region=region, visibility=visibility,
        visible_subregions=[SUBREGIONS[region][0]] if visibility == "partial" else [],
        observation_scope=[SUBREGIONS[region][0]] if visibility == "partial" else [],
        quality_limitations=["blur" if visibility == "unable_to_assess" else "missing_view"])
    assert api().PhotoRegionAnnotation.model_validate(raw).visibility == visibility


@pytest.mark.parametrize("submitted,disagrees", [(1, True), (2.5, True), (1, False), (2.5, False)])
def test_review_p1_02_freeze_cannot_ignore_third_submitted_reviewer(submitted, disagrees):
    raw = frozen_bundle()
    extra = annotation(8001, reviewer=4, submitted_at=time_at(submitted))
    if disagrees:
        extra.update(visibility="partial", visible_subregions=["alar_base"],
            quality_limitations=["missing_view"])
    raw["annotations"].append(extra)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


def test_review_p1_02_cannot_pick_two_agreeing_reviewers_from_three():
    raw = disagreement()
    raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    raw["annotations"].append(annotation(8001, reviewer=4))
    raw["adjudications"][0].update(annotation_b_id=uid(8001), resolution_method="agreement",
        adjudicator_id=None, final_visibility="clear", reason_code="agreement",
        final_visible_subregions=list(SUBREGIONS["B04"]), final_quality_limitations=[])
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


def test_review_p1_02_extra_draft_is_not_an_effective_submitted_opinion():
    raw = frozen_bundle()
    raw["annotations"].append(annotation(8001, reviewer=4, submission_status="draft", submitted_at=None,
        visibility=None, visible_subregions=[], observation_scope=[]))
    parsed = api().validate_bundle(raw)
    assert parsed.annotations[-1].submission_status == "draft"
    assert parsed.gold_versions[0].status == "frozen"


def test_review_p1_02_latest_submission_can_follow_a_new_draft_revision():
    raw = frozen_bundle()
    raw["annotations"].append(annotation(8001, revision=2, supersedes_annotation_id=uid(101),
        submission_status="draft", submitted_at=None, visibility=None,
        visible_subregions=[], observation_scope=[]))
    parsed = api().validate_bundle(raw)
    assert parsed.adjudications[0].annotation_a_id == uid(101)
    assert len(parsed.annotations) == 9


@pytest.mark.parametrize("pair", [(3, 4), (1, 3)])
def test_review_p2_01_photo_cannot_change_ab_pair_between_regions(pair):
    raw = frozen_bundle()
    for row, reviewer in zip(raw["annotations"][2:4], pair):
        row["reviewer_id"] = uid(500 + reviewer)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("other_region", ["B07", "B08", "C08"])
def test_review_p2_01_c_cannot_be_ab_on_another_region_of_same_photo(other_region):
    raw = disagreement()
    for row in raw["annotations"]:
        if row["region_code"] == other_region:
            row["reviewer_id"] = uid(503 if row["reviewer_id"] == uid(501) else 504)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


def test_review_p2_01_submitted_reviewer_assignment_stays_fixed_after_freeze():
    raw = frozen_bundle()
    raw["annotations"].append(annotation(8001, reviewer=4, submitted_at=time_at(5)))
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


def test_review_p2_01_different_photos_can_use_different_pairs_and_cross_photo_c():
    raw = bundle(photos=2)
    for row in raw["annotations"]:
        if row["photo_id"] == uid(102):
            row["reviewer_id"] = uid(503 if row["reviewer_id"] == uid(501) else 504)
    raw["annotations"][1].update(visibility="partial", visible_subregions=["alar_base"],
        quality_limitations=["missing_view"])
    raw["adjudications"][0].update(resolution_method="third_reviewer", adjudicator_id=uid(503),
        final_visibility="partial", reason_code="visibility_difference",
        final_visible_subregions=["alar_base"], final_quality_limitations=["missing_view"])
    raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    parsed = api().validate_bundle(raw)
    assert {r.reviewer_id for r in parsed.annotations if r.photo_id == uid(101)} == {uid(501), uid(502)}
    assert {r.reviewer_id for r in parsed.annotations if r.photo_id == uid(102)} == {uid(503), uid(504)}
    assert parsed.adjudications[0].adjudicator_id == uid(503)


def test_review_p2_01_ab_order_can_swap_without_changing_photo_assignment():
    raw = frozen_bundle()
    raw["adjudications"][1].update(annotation_a_id=uid(112), annotation_b_id=uid(111))
    assert api().validate_bundle(raw).gold_versions[0].status == "frozen"


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("limitations", [["blur"], ["exposure"], ["low_resolution"], ["low_detail"],
    ["blur", "exposure", "low_resolution", "low_detail"]])
def test_review_p2_02_not_visible_needs_absence_reason_not_only_bad_quality(region, limitations):
    with pytest.raises(ValidationError):
        api().PhotoRegionAnnotation.model_validate(annotation(region=region, visibility="not_visible",
            visible_subregions=[], observation_scope=[], quality_limitations=limitations))


@pytest.mark.parametrize("region", REGIONS)
def test_review_p2_02_missing_view_alone_does_not_explain_unable_to_assess(region):
    with pytest.raises(ValidationError):
        api().PhotoRegionAnnotation.model_validate(annotation(region=region, visibility="unable_to_assess",
            visible_subregions=[], observation_scope=[], quality_limitations=["missing_view"]))


@pytest.mark.parametrize("region", REGIONS)
def test_review_p2_02_partial_requires_reason_for_insufficient_key_area(region):
    with pytest.raises(ValidationError):
        api().PhotoRegionAnnotation.model_validate(annotation(region=region, visibility="partial",
            visible_subregions=[SUBREGIONS[region][0]]))


@pytest.mark.parametrize("region", ["B04", "B07", "B08"])
def test_review_p2_02_occlusion_of_one_subregion_does_not_prove_complete_absence(region):
    with pytest.raises(ValidationError):
        api().PhotoRegionAnnotation.model_validate(annotation(region=region, visibility="not_visible",
            visible_subregions=[], observation_scope=[], occlusion=[SUBREGIONS[region][0]],
            quality_limitations=["blur"]))


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("visibility,limitations,occluded", [
    ("not_visible", [], True), ("not_visible", ["missing_view", "blur"], False),
    ("unable_to_assess", ["missing_view", "blur"], False),
    ("unable_to_assess", [], True), ("partial", ["low_detail", "exposure"], False),
    ("partial", [], True), ("clear", ["low_detail"], False)])
def test_review_p2_02_reason_semantics_allow_multiple_conditions_and_shared_causes(
        region, visibility, limitations, occluded):
    observable = visibility in {"clear", "partial"}
    raw = annotation(region=region, visibility=visibility,
        visible_subregions=list(SUBREGIONS[region]) if observable else [],
        observation_scope=[SUBREGIONS[region][0]] if observable else [],
        occlusion=list(SUBREGIONS[region]) if occluded else [], quality_limitations=limitations)
    parsed = api().PhotoRegionAnnotation.model_validate(raw)
    assert parsed.visibility == visibility
    assert parsed.quality_limitations == tuple(limitations)


def test_review_p2_02_partial_occlusion_can_coexist_with_reliable_visible_portion():
    parsed = api().PhotoRegionAnnotation.model_validate(annotation(region="B08", visibility="partial",
        visible_subregions=["nasal_tip", "nasal_ala"], observation_scope=["nasal_tip"],
        occlusion=["nasal_ala", "columella"]))
    assert parsed.visibility == "partial"
    assert parsed.observation_scope == ("nasal_tip",)


def successor_bundle(*, adjudicated=4, status="frozen"):
    raw = frozen_bundle()
    raw["gold_versions"].append(gold_version(2, status=status,
        frozen_at=time_at(5) if status == "frozen" else None))
    raw["adjudications"].extend([row | dict(adjudication_id=uid(4000 + index), gold_version=2,
        adjudicated_at=time_at(adjudicated)) for index, row in enumerate(raw["adjudications"])])
    return raw


@pytest.mark.parametrize("next_status", ["draft", "frozen"])
def test_review_p2_03_successor_requires_frozen_predecessor(next_status):
    raw = successor_bundle(status=next_status)
    raw["gold_versions"][0].update(status="draft", frozen_at=None)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("next_status", ["draft", "frozen"])
def test_review_p2_03_successor_adjudication_cannot_predate_parent_freeze(next_status):
    raw = successor_bundle(adjudicated=2.5, status=next_status)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


def test_review_p2_03_cannot_skip_middle_draft_in_three_version_history():
    raw = successor_bundle(status="draft")
    raw["gold_versions"].append(gold_version(3, status="frozen", frozen_at=time_at(7)))
    raw["adjudications"].extend([row | dict(adjudication_id=uid(5000 + index), gold_version=3,
        adjudicated_at=time_at(6)) for index, row in enumerate(raw["adjudications"][4:])])
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("adjudicated", [3, 4])
def test_review_p2_03_frozen_predecessor_allows_successor_draft_then_freeze(adjudicated):
    old = frozen_bundle()
    draft = successor_bundle(adjudicated=adjudicated, status="draft")
    parsed_draft = api().validate_bundle(draft, previous=old)
    frozen = deepcopy(draft)
    frozen["gold_versions"][1].update(status="frozen", frozen_at=time_at(5))
    parsed = api().validate_bundle(frozen, previous=parsed_draft)
    assert parsed.gold_versions[0] == parsed_draft.gold_versions[0]
    assert parsed.gold_versions[1].status == "frozen"
    assert len(parsed.adjudications) == 8
    assert len(parsed.annotations) == 8


def test_review_p2_03_empty_successor_draft_cannot_bypass_draft_parent():
    raw = bundle()
    raw["gold_versions"].append(gold_version(2))
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("region", REGIONS)
def test_round2_p1_agreement_saves_all_five_semantic_fields(region):
    raw = bundle()
    before = deepcopy(raw)
    parsed = api().validate_bundle(raw)
    final = next(row for row in parsed.adjudications if row.region_code == region)
    assert final.final_visibility == "clear"
    assert set(final.final_visible_subregions) == set(SUBREGIONS[region])
    assert final.final_occlusion == ()
    assert final.final_quality_limitations == ()
    assert final.final_observation_scope == (SUBREGIONS[region][0],)
    assert raw == before


@pytest.mark.parametrize("field,value", [("visible_subregions", ["alar_base"]),
    ("occlusion", ["nasolabial_junction"]), ("quality_limitations", ["blur", "low_detail"])])
def test_round2_p1_third_reviewer_saves_complete_resolution_of_each_difference(field, value):
    raw = bundle()
    raw["annotations"][1][field] = value
    if field == "visible_subregions":
        raw["annotations"][1].update(visibility="partial", quality_limitations=["missing_view"])
    final = raw["adjudications"][0]
    final.update(resolution_method="third_reviewer", adjudicator_id=uid(503), reason_code=field + "_difference")
    # C's full result deliberately differs from both A and B.
    final.update(final_visibility="partial", final_visible_subregions=["alar_base"],
        final_occlusion=["nasolabial_junction"], final_quality_limitations=["low_detail"],
        final_observation_scope=["alar_base"])
    before = deepcopy(raw)
    parsed = api().validate_bundle(raw)
    assert parsed.adjudications[0].final_visible_subregions == ("alar_base",)
    assert parsed.adjudications[0].final_occlusion == ("nasolabial_junction",)
    assert parsed.adjudications[0].final_quality_limitations == ("low_detail",)
    assert raw == before


def test_round2_p1_disputed_retains_raw_opinions_without_definite_final_sets():
    raw = disagreement(disputed=True)
    parsed = api().validate_bundle(raw)
    final = parsed.adjudications[0]
    assert final.final_visibility == "disputed"
    assert final.final_visible_subregions is None
    assert final.final_occlusion is None
    assert final.final_quality_limitations is None
    assert final.final_observation_scope is None
    assert parsed.annotations[0].visibility == "clear"
    assert parsed.annotations[1].visibility == "partial"
    assert api().AnnotationBundle.model_validate_json(encode(raw)) == parsed


@pytest.mark.parametrize("field,value", [("visible_subregions", ["alar_base"]),
    ("occlusion", ["nasolabial_junction"]), ("quality_limitations", ["low_detail"]),
    ("observation_scope", ["nasolabial_junction"])])
def test_round2_p1_agreement_cannot_change_any_final_semantic_set(field, value):
    raw = bundle()
    if field == "visible_subregions":
        for opinion in raw["annotations"][:2]:
            opinion.update(visibility="partial", quality_limitations=["missing_view"])
        raw["adjudications"][0].update(final_visibility="partial", final_quality_limitations=["missing_view"])
    raw["adjudications"][0]["final_" + field] = value
    api().GoldAdjudication.model_validate(raw["adjudications"][0])  # Valid alone; contradicts agreement.
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("region", REGIONS)
def test_round2_p1_final_clear_needs_full_key_visibility(region):
    visible = SUBREGIONS[region][:-1]
    with pytest.raises(ValidationError):
        api().GoldAdjudication.model_validate(adjudication(region=region, final_visible_subregions=visible))


@pytest.mark.parametrize("changes", [
    dict(final_visibility="partial", final_visible_subregions=["alar_base"],
        final_observation_scope=["nasolabial_junction"], final_quality_limitations=["missing_view"]),
    dict(final_visible_subregions=["chin"]), dict(final_occlusion=["chin"]),
    dict(final_visible_subregions=["alar_base", "alar_base", "nasolabial_junction"]),
    dict(final_occlusion=["alar_base", "alar_base"]),
    dict(final_quality_limitations=["low_detail", "low_detail"]),
    dict(final_visibility="partial"),
    dict(final_visibility="not_visible", final_visible_subregions=[], final_observation_scope=[],
        final_quality_limitations=["blur"]),
    dict(final_visibility="unable_to_assess", final_visible_subregions=[], final_observation_scope=[],
        final_quality_limitations=["missing_view"]),
    dict(final_visibility="unable_to_assess", final_observation_scope=[], final_quality_limitations=["blur"]),
])
def test_round2_p1_final_semantics_reject_inconsistent_fields(changes):
    with pytest.raises(ValidationError):
        api().GoldAdjudication.model_validate(adjudication(**changes))


@pytest.mark.parametrize("field", ["final_visible_subregions", "final_occlusion",
    "final_quality_limitations", "final_observation_scope"])
def test_round2_p1_disputed_cannot_claim_determined_empty_or_nonempty_sets(field):
    raw = disagreement(disputed=True)["adjudications"][0]
    raw[field] = []
    with pytest.raises(ValidationError):
        api().GoldAdjudication.model_validate(raw)


@pytest.mark.parametrize("field", ["final_visible_subregions", "final_occlusion",
    "final_quality_limitations", "final_observation_scope"])
def test_round2_p1_resolved_cannot_omit_final_decision_with_null(field):
    with pytest.raises(ValidationError):
        api().GoldAdjudication.model_validate(adjudication(**{field: None}))


@pytest.mark.parametrize("field", ["final_visible_subregions", "final_occlusion", "final_quality_limitations"])
def test_round2_p1_legacy_missing_final_fields_need_explicit_migration(field):
    raw = adjudication()
    del raw[field]
    with pytest.raises(ValidationError):
        api().GoldAdjudication.model_validate(raw)


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("visibility,limitations", [("partial", ["missing_view"]),
    ("not_visible", ["missing_view", "blur"]), ("unable_to_assess", ["blur", "exposure"])])
def test_round2_p1_legal_final_non_clear_results_keep_their_reasons(region, visibility, limitations):
    raw = bundle()
    visible = [SUBREGIONS[region][0]] if visibility == "partial" else []
    for opinion in raw["annotations"]:
        if opinion["region_code"] == region:
            opinion.update(visibility=visibility, visible_subregions=visible,
                observation_scope=visible, quality_limitations=limitations)
    final = next(row for row in raw["adjudications"] if row["region_code"] == region)
    final.update(final_visibility=visibility, final_visible_subregions=visible,
        final_observation_scope=visible, final_quality_limitations=limitations)
    parsed = api().validate_bundle(raw)
    result = next(row for row in parsed.adjudications if row.region_code == region)
    assert result.final_visibility == visibility
    assert result.final_quality_limitations == tuple(limitations)


def test_round2_p1_agreement_compares_sets_without_order_changes():
    raw = bundle()
    for opinion in raw["annotations"][:2]:
        opinion.update(occlusion=["alar_base", "nasolabial_junction"],
            quality_limitations=["low_detail", "exposure"])
    raw["adjudications"][0].update(final_visible_subregions=["nasolabial_junction", "alar_base"],
        final_occlusion=["nasolabial_junction", "alar_base"], final_quality_limitations=["exposure", "low_detail"])
    assert api().validate_bundle(raw).adjudications[0].resolution_method == "agreement"


def adjudication_revision_bundle():
    raw = disagreement()
    raw["adjudications"].append(raw["adjudications"][0] | dict(adjudication_id=uid(8801), revision=2,
        supersedes_adjudication_id=raw["adjudications"][0]["adjudication_id"], adjudicated_at=time_at(2.5),
        final_visibility="clear", final_visible_subregions=list(SUBREGIONS["B04"]),
        final_occlusion=[], final_quality_limitations=[]))
    return raw


def test_round2_p2_draft_correction_appends_history_and_exposes_one_latest_result():
    old = disagreement()
    new = adjudication_revision_bundle()
    before = deepcopy(new)
    parsed = api().validate_bundle(new, previous=old)
    assert len(parsed.adjudications) == 5
    assert len(parsed.latest_adjudications) == 4
    final = next(row for row in parsed.latest_adjudications if row.region_code == "B04")
    assert final.adjudication_id == uid(8801)
    assert final.revision == 2
    assert final.final_visibility == "clear"
    assert parsed.adjudications[0].final_visibility == "partial"
    assert parsed.annotations[1].visibility == "partial"
    assert new == before


def test_round2_p2_latest_uses_revision_chain_not_input_order():
    raw = adjudication_revision_bundle()
    raw["adjudications"].reverse()
    parsed = api().validate_bundle(raw)
    assert next(row for row in parsed.latest_adjudications if row.region_code == "B04").revision == 2
    assert api().AnnotationBundle.model_validate_json(encode(raw)) == parsed


def test_round2_p2_freeze_checks_latest_adjudication_with_latest_ab_not_superseded_one():
    old = bundle()
    raw = deepcopy(old)
    raw["annotations"].append(annotation(9001, revision=2, supersedes_annotation_id=uid(101),
        visibility="partial", visible_subregions=["alar_base"], quality_limitations=["missing_view"],
        submitted_at=time_at(3)))
    raw["adjudications"].append(raw["adjudications"][0] | dict(adjudication_id=uid(8801), revision=2,
        supersedes_adjudication_id=raw["adjudications"][0]["adjudication_id"], adjudicated_at=time_at(4),
        annotation_a_id=uid(9001), resolution_method="third_reviewer", adjudicator_id=uid(503),
        final_visibility="partial", final_visible_subregions=["alar_base"],
        final_quality_limitations=["missing_view"], reason_code="visibility_difference"))
    raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(5))
    parsed = api().validate_bundle(raw, previous=old)
    assert parsed.adjudications[0].annotation_a_id == uid(101)
    assert next(row for row in parsed.latest_adjudications if row.region_code == "B04").annotation_a_id == uid(9001)


def test_round2_p2_disputed_can_be_resolved_by_append_only_revision_before_freeze():
    old = disagreement(disputed=True)
    new = adjudication_revision_bundle()
    new["adjudications"][0] = deepcopy(old["adjudications"][0])
    new["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    parsed = api().validate_bundle(new, previous=old)
    assert parsed.adjudications[0].status == "disputed"
    assert next(row for row in parsed.latest_adjudications if row.region_code == "B04").status == "resolved"


@pytest.mark.parametrize("mutation", ["duplicate_revision", "skipped_revision", "missing_parent", "unknown_parent",
    "wrong_region", "wrong_gold", "backdated", "branch", "self_link", "missing_history"])
def test_round2_p2_adjudication_history_rejects_ambiguous_or_broken_chains(mutation):
    raw = adjudication_revision_bundle()
    new = raw["adjudications"][-1]
    if mutation == "duplicate_revision":
        raw["adjudications"].append(new | dict(adjudication_id=uid(8802)))
    elif mutation == "skipped_revision":
        new["revision"] = 3
    elif mutation == "missing_parent":
        new["supersedes_adjudication_id"] = None
    elif mutation == "unknown_parent":
        new["supersedes_adjudication_id"] = uid(9999)
    elif mutation == "wrong_region":
        raw["adjudications"][-1] = adjudication(8801, region="B07", revision=2,
            supersedes_adjudication_id=raw["adjudications"][0]["adjudication_id"], adjudicated_at=time_at(2.5))
    elif mutation == "wrong_gold":
        raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
        raw["gold_versions"].append(gold_version(2))
        new.update(gold_version=2, adjudicated_at=time_at(4))
    elif mutation == "backdated":
        new["adjudicated_at"] = time_at(1.5)
    elif mutation == "branch":
        raw["adjudications"].append(new | dict(adjudication_id=uid(8802), revision=3, adjudicated_at=time_at(2.75)))
    elif mutation == "self_link":
        new["supersedes_adjudication_id"] = new["adjudication_id"]
    else:
        raw["adjudications"].pop(0)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("value", [True, 0, "2", 2.0])
def test_round2_p2_revision_is_a_strict_positive_integer(value):
    with pytest.raises(ValidationError):
        api().GoldAdjudication.model_validate(adjudication(revision=value))


@pytest.mark.parametrize("field", ["revision", "supersedes_adjudication_id"])
def test_round2_p2_revision_metadata_is_required(field):
    raw = adjudication()
    del raw[field]
    with pytest.raises(ValidationError):
        api().GoldAdjudication.model_validate(raw)


def test_round2_p2_previous_frozen_gold_rejects_even_backdated_new_revision():
    old = disagreement()
    old["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    new = adjudication_revision_bundle()
    new["gold_versions"] = deepcopy(old["gold_versions"])
    api().validate_bundle(new)  # A single import cannot establish when history was actually appended.
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(new, previous=old)


def test_round2_p2_frozen_history_cannot_include_a_revision_after_freeze():
    raw = adjudication_revision_bundle()
    raw["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    raw["adjudications"][-1]["adjudicated_at"] = time_at(4)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


def test_round2_p2_previous_draft_still_rejects_overwrite_of_old_adjudication():
    old = disagreement()
    new = deepcopy(old)
    new["adjudications"][0]["adjudicated_at"] = time_at(2.25)
    api().validate_bundle(new)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(new, previous=old)


def test_round2_p2_frozen_revision_history_can_continue_only_in_new_gold_version():
    old = adjudication_revision_bundle()
    old["gold_versions"][0].update(status="frozen", frozen_at=time_at(3))
    old_parsed = api().validate_bundle(old)
    new = deepcopy(old)
    new["gold_versions"].append(gold_version(2, status="frozen", frozen_at=time_at(5)))
    for index, row in enumerate(old_parsed.latest_adjudications):
        new["adjudications"].append(row.model_dump() | dict(adjudication_id=uid(9900 + index), gold_version=2,
            revision=1, supersedes_adjudication_id=None, adjudicated_at=time_at(4)))
    parsed = api().validate_bundle(new, previous=old_parsed)
    assert len(parsed.latest_adjudications) == 8
    assert len(parsed.adjudications) == 9
    assert parsed.adjudications[:5] == old_parsed.adjudications


def test_round2_auth_synthetic_registration_can_omit_reference_without_inventing_one():
    raw = bundle()
    for row in raw["samples"]:
        del row["authorization_ref"]
    parsed = api().validate_bundle(raw)
    assert parsed.samples[0].authorization_ref is None
    assert parsed.samples[0].remote_transfer_permission == "not_allowed"


def test_round2_auth_real_registration_retains_only_anonymous_reference():
    raw = frozen_bundle()
    raw["samples"][0].update(data_kind="real_authorized", authorization_ref=uid(700))
    parsed = api().validate_bundle(raw)
    assert parsed.samples[0].authorization_ref == uid(700)
    assert parsed.samples[0].remote_transfer_permission == "not_allowed"
    assert api().AnnotationBundle.model_validate_json(encode(raw)) == parsed


@pytest.mark.parametrize("child_ref", [700, 701])
def test_round2_auth_derived_samples_may_explicitly_reuse_or_supply_separate_reference(child_ref):
    raw = frozen_bundle()
    other = bundle(photos=2)
    other["samples"][0].update(data_kind="real_authorized", authorization_ref=uid(700))
    other["samples"][1].update(source_relation="derived", parent_photo_id=uid(101), authorization_ref=uid(child_ref))
    other["gold_versions"] = raw["gold_versions"]
    parsed = api().validate_bundle(other)
    assert parsed.samples[1].data_kind == "synthetic"
    assert parsed.samples[1].authorization_ref == uid(child_ref)


def test_round2_auth_reference_is_immutable_against_trusted_previous():
    old = bundle()
    new = deepcopy(old)
    new["samples"][0]["authorization_ref"] = uid(700)
    api().validate_bundle(new)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(new, previous=old)


@pytest.mark.parametrize("permission", ["local_visual_review_allowed", "structured_label_storage_allowed",
    "remote_transfer_permission"])
def test_round2_auth_each_granted_real_permission_requires_reference(permission):
    raw = sample(data_kind="real_authorized", local_visual_review_allowed=False,
        structured_label_storage_allowed=False, remote_transfer_permission="not_allowed")
    raw[permission] = "allowed" if permission == "remote_transfer_permission" else True
    with pytest.raises(ValidationError):
        api().SampleRegistration.model_validate(raw)


@pytest.mark.parametrize("depth", [1, 2])
def test_round2_auth_real_derived_synthetic_requires_own_explicit_reference(depth):
    raw = bundle(photos=depth + 1)
    raw["samples"][0].update(data_kind="real_authorized", authorization_ref=uid(700))
    for index in range(1, depth + 1):
        raw["samples"][index].update(source_relation="derived", parent_photo_id=raw["samples"][index - 1]["photo_id"],
            authorization_ref=uid(700) if index < depth else None)
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


def test_round2_auth_real_registration_without_grants_can_remain_incomplete():
    raw = bundle()
    raw.update(annotations=[], adjudications=[], gold_versions=[])
    raw["samples"][0].update(data_kind="real_authorized", local_visual_review_allowed=False,
        structured_label_storage_allowed=False, remote_transfer_permission="unknown")
    assert api().validate_bundle(raw).samples[0].authorization_ref is None


@pytest.mark.parametrize("value", [True, "", "F" * 32, "person-name", "C:/photos/person.jpg",
    "SYNTHETIC_PRIVATE_MARKER"])
def test_round2_auth_reference_rejects_non_anonymous_shape_without_echo(value):
    with pytest.raises(ValidationError) as exc:
        api().SampleRegistration.model_validate(sample(authorization_ref=value))
    assert exc.value.errors()[0]["input"] is None
    assert "SYNTHETIC_PRIVATE_MARKER" not in str(exc.value)


@pytest.mark.parametrize("permission", ["local_visual_review_allowed", "structured_label_storage_allowed"])
def test_round2_auth_reference_does_not_grant_missing_local_permission(permission):
    raw = bundle()
    raw["samples"][0].update(data_kind="real_authorized", authorization_ref=uid(700))
    raw["samples"][0][permission] = False
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("field", ["authorization_material", "subject_name", "photo_path"])
def test_round2_auth_registration_rejects_private_material_fields(field):
    with pytest.raises(ValidationError):
        api().SampleRegistration.model_validate(sample(authorization_ref=uid(700), **{field: "SYNTHETIC_PRIVATE_MARKER"}))


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("entrypoint", ["photo", "gold", "bundle"])
def test_p201_clear_rejects_missing_view_at_each_boundary(region, entrypoint):
    mod = api()
    if entrypoint == "photo":
        raw = annotation(region=region, quality_limitations=["missing_view"])
        validate, error = mod.PhotoRegionAnnotation.model_validate, ValidationError
    elif entrypoint == "gold":
        raw = adjudication(region=region, final_quality_limitations=["missing_view"])
        validate, error = mod.GoldAdjudication.model_validate, ValidationError
    else:
        raw = bundle()
        for row in raw["annotations"]:
            if row["region_code"] == region:
                row["quality_limitations"] = ["missing_view"]
        for row in raw["adjudications"]:
            if row["region_code"] == region:
                row["final_quality_limitations"] = ["missing_view"]
        validate, error = mod.validate_bundle, mod.AnnotationContractError
    with pytest.raises(error):
        validate(raw)


def test_p201_clear_rejects_missing_view_even_with_another_quality_reason():
    raw = bundle()
    for row in raw["annotations"][:2]:
        row["quality_limitations"] = ["blur", "missing_view"]
    raw["adjudications"][0]["final_quality_limitations"] = ["blur", "missing_view"]
    with pytest.raises(api().AnnotationContractError):
        api().validate_bundle(raw)


@pytest.mark.parametrize("entrypoint", ["photo", "gold"])
@pytest.mark.parametrize("visibility,limitations,accepted", [
    ("clear", ["blur"], True), ("clear", ["low_detail"], True),
    ("partial", ["missing_view"], True), ("not_visible", ["missing_view"], True),
    ("unable_to_assess", ["missing_view"], False), ("unable_to_assess", ["missing_view", "blur"], True)])
def test_p201_keeps_other_visibility_and_quality_rules(entrypoint, visibility, limitations, accepted):
    visible = SUBREGIONS["B04"] if visibility == "clear" else ["alar_base"] if visibility == "partial" else []
    scope = ["alar_base"] if visible else []
    if entrypoint == "photo":
        raw = annotation(visibility=visibility, visible_subregions=visible,
            observation_scope=scope, quality_limitations=limitations)
        validate = api().PhotoRegionAnnotation.model_validate
    else:
        raw = adjudication(final_visibility=visibility, final_visible_subregions=visible,
            final_observation_scope=scope, final_quality_limitations=limitations)
        validate = api().GoldAdjudication.model_validate
    if accepted:
        assert validate(raw).model_dump()["visibility" if entrypoint == "photo" else "final_visibility"] == visibility
    else:
        with pytest.raises(ValidationError):
            validate(raw)
