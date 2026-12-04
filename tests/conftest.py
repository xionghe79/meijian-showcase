from copy import deepcopy

import pytest

from meijian_v2.vision_contract import BackendContext

REGIONS = ("B04", "B07", "B08", "C08")
PROVENANCE = dict(requested_model="synthetic-model", resolved_model_revision=None,
                  prompt_version="test.v1", preprocess_version="test.v1", validator_version="v1.0")


def empty_region(requested=False):
    return dict(assessment="unassessable" if requested else "not_requested",
                conclusion="undetermined" if requested else "not_requested",
                observation_ids=[], evidence_photo_ids=[],
                limitations=["missing_view"] if requested else [],
                retake_requirements=[dict(region_code="B08", subregion=None,
                    required_view="front", action_code="add_view")] if requested else [])


def observation(oid="O1", subregion="nasal_tip", appearance="rounded", photo_id="P1",
                side="midline", feature="contour", view="front"):
    return dict(observation_id=oid, region_code="B08", subregion=subregion,
                side=side, feature=feature, appearance=appearance, reference=None,
                evidence=[dict(photo_id=photo_id, view=view, subregion=subregion)],
                uncertainty_codes=["candidate_only"])


@pytest.fixture
def request_data():
    return dict(schema_version="meijian.vision.v1", requested_regions=["B08"],
                photos=[dict(photo_id="P1", declared_view="front", declared_mirror="not_mirrored")],
                declarations=dict(processing_consent=True, transfer_consent=True,
                    adult_confirmed=True, photo_source="self", same_person_same_session=True))


@pytest.fixture
def context(request_data):
    return BackendContext(request=request_data, photo_checks=[dict(photo_id="P1",
        technical_quality="accepted", quality_reasons=[], orientation_status="confirmed")],
        provenance=deepcopy(PROVENANCE), origin="synthetic_fixture", remote_api_called=False,
        provider_config_id="provider-v1", authorization=None)


@pytest.fixture
def draft():
    checks = {r: dict(visibility="none", visible_subregions=[], supported_features=[],
                     reason_codes=["missing_view"]) for r in REGIONS}
    checks["B08"] = dict(visibility="partial", visible_subregions=["nasal_tip", "nasal_ala"],
        supported_features=[dict(subregion=s, features=["contour", "transition", "asymmetry"])
                            for s in ["nasal_tip", "nasal_ala"]], reason_codes=["missing_view"])
    regions = {r: empty_region(r == "B08") for r in REGIONS}
    regions["B08"].update(assessment="partial", conclusion="candidate_observed",
                         observation_ids=["O1"], evidence_photo_ids=["P1"])
    return dict(photos=[dict(photo_id="P1", face_count=1, face_assessability="single_face",
        observed_view="front", region_checks=checks, reason_codes=[], retake_requirements=[])],
        regions=regions, observations=[observation()])


def add_observation(draft, obs):
    draft["observations"].append(obs)
    draft["regions"]["B08"]["observation_ids"].append(obs["observation_id"])
    draft["regions"]["B08"]["evidence_photo_ids"] = sorted({
        e["photo_id"] for item in draft["observations"] for e in item["evidence"]})


def add_profile(context, draft):
    context.request.photos.append(context.request.photos[0].model_copy(update={
        "photo_id": "P2", "declared_view": "left_profile"}))
    context.photo_checks.append(context.photo_checks[0].model_copy(update={"photo_id": "P2"}))
    p = deepcopy(draft["photos"][0])
    p.update(photo_id="P2", observed_view="left_profile")
    p["region_checks"]["B08"] = dict(visibility="partial", visible_subregions=["columella"],
        supported_features=[dict(subregion="columella", features=["contour", "transition"])],
        reason_codes=["missing_view"])
    draft["photos"].append(p)


def make_complete(context, draft):
    add_profile(context, draft)
    add_observation(draft, observation("O2", "columella", "flat", "P2", view="left_profile"))
    draft["regions"]["B08"].update(assessment="assessable", limitations=[], retake_requirements=[])
