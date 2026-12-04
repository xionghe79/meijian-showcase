"""Predefined synthetic exercise only; no files, models or real photographs."""

from copy import deepcopy
from datetime import datetime, timezone
import importlib

import pytest

from test_model_scoring_contract import score

REGIONS = ("B04", "B07", "B08", "C08")


def api():
    try:
        return importlib.import_module("meijian_v2.review_session")
    except ModuleNotFoundError:
        pytest.fail("J0 in-memory review session is not implemented")


def scores(**changes):
    # Session, not reviewer, owns the hidden-segment counter.
    return {region: {k: v for k, v in score(**changes).items()
        if k != "unscorable_segments"} for region in REGIONS}


def seal(session, a=None, b=None):
    session.switch_role("A")
    session.submit(scores() if a is None else a)
    session.switch_role("B")
    session.submit(scores() if b is None else b)
    session.switch_role("C")


def test_same_evidence_and_no_gold_or_peer_scores_in_public_view():
    session = api().ReviewSession("standard")
    a = session.view()
    assert a.mode == "human_exercise" and a.image_png.startswith(b"\x89PNG")
    assert tuple(r.region_code for r in a.regions) == REGIONS
    assert not any(word in repr(a) for word in ("gold", "reviewer_id", "facts", "comparison"))
    session.submit(scores())
    session.switch_role("B")
    b = session.view()
    assert a.image_png == b.image_png and a.regions == b.regions
    assert b.sealed is False
    with pytest.raises(api().ReviewSessionError):
        session.comparisons()


@pytest.mark.parametrize("sealed", [0, 1])
@pytest.mark.parametrize("method", ["comparisons", "scoring_snapshot", "result", "freeze", "revise"])
def test_cannot_observe_peer_or_compare_before_both_seal(sealed, method):
    session = api().ReviewSession("standard")
    if sealed:
        session.submit(scores())
    session.switch_role("C")
    with pytest.raises(api().ReviewSessionError):
        getattr(session, method)()


@pytest.mark.parametrize("role", ["A", "B"])
@pytest.mark.parametrize("method", ["comparisons", "scoring_snapshot", "result", "freeze", "revise"])
def test_ab_never_receive_gold_or_comparison_even_after_sealing(role, method):
    session = api().ReviewSession("standard")
    seal(session)
    session.switch_role(role)
    with pytest.raises(api().ReviewSessionError):
        getattr(session, method)()


def test_sealed_submission_cannot_be_overwritten():
    session = api().ReviewSession("standard")
    session.submit(scores())
    with pytest.raises(api().ReviewSessionError):
        session.submit(scores())
    assert session.view().sealed is True


@pytest.mark.parametrize("mutation", ["missing", "extra", "last_invalid", "time", "revision", "display", "segments", "redacted"])
def test_four_region_invalid_submission_is_atomic_and_redacted(mutation):
    session = api().ReviewSession("standard")
    rows = scores()
    if mutation == "missing":
        rows.pop("C08")
    elif mutation == "extra":
        rows["EXTRA"] = {}
    elif mutation == "last_invalid":
        rows["C08"]["facts"]["supported"] = "PRIVATE_INPUT"
    elif mutation == "redacted":
        rows["C08"]["error_tags"] = ["TEXT_REDACTED"]
    else:
        rows["C08"][{"time": "submitted_at", "revision": "revision", "display": "display_status",
            "segments": "unscorable_segments"}[mutation]] = "PRIVATE_INPUT"
    with pytest.raises(api().ReviewSessionError) as exc:
        session.submit(rows)
    assert str(exc.value) == "REVIEW_SESSION_INVALID"
    assert exc.value.__context__ is exc.value.__cause__ is None
    assert session.view().sealed is False
    seal(session)
    assert len(session.scoring_snapshot().reviews) == 8
    assert all(row.revision == 1 for row in session.scoring_snapshot().reviews)


def test_hidden_state_counts_and_redaction_are_owned_by_session():
    session = api().ReviewSession("hidden")
    rows = scores()
    hidden = session.view().regions[0]
    assert hidden.display_status == "hidden" and hidden.description is hidden.uncertainty is None
    with pytest.raises(api().ReviewSessionError):
        session.submit(rows)
    rows["B04"] = {}
    seal(session, rows, rows)
    session.view()
    session.adjudicate({})
    result = session.freeze()
    case = result.evaluation.region_cases[0]
    assert case.facts is case.safety_counts is None
    assert case.error_tags == ["TEXT_REDACTED"] and case.unscorable_segments == 2
    assert case.decision == "unscorable"


def test_agreement_ready_only_after_full_adjudication_and_freeze():
    session = api().ReviewSession("standard")
    seal(session)
    session.view()
    assert all(row.differences == () for row in session.comparisons())
    assert session.result().status == "blocked"
    with pytest.raises(api().ReviewSessionError):
        session.freeze()
    session.adjudicate({})
    assert session.result().status == "blocked"
    result = session.freeze()
    assert result.status == "ready" and len(result.evaluation.region_cases) == 4
    assert result.attempt_counts.success == 1


@pytest.mark.parametrize("disputed", [False, True])
def test_c_adjudication_and_disputed_blocked(disputed):
    session = api().ReviewSession("standard")
    b = scores(facts=dict(supported=1, contradicted=0, insufficient=1, unscorable=0),
        correct_observation=False, decision="needs_review")
    seal(session, b=b)
    session.view()
    with pytest.raises(api().ReviewSessionError):
        session.adjudicate({"B04": b["B04"]})
    assert session.scoring_snapshot().adjudications == ()
    session.adjudicate({r: None if disputed else b[r] for r in REGIONS})
    result = session.freeze()
    assert result.status == ("blocked" if disputed else "ready")
    assert result.blocked_counts.disputed_regions == (4 if disputed else 0)
    assert all(row.resolution_method == "third_reviewer" for row in session.scoring_snapshot().adjudications)


def test_invalid_last_adjudication_rolls_back_complete_snapshot():
    session = api().ReviewSession("standard")
    b = scores(correct_observation=False, decision="needs_review")
    seal(session, b=b)
    session.view()
    before = session.scoring_snapshot()
    choices = deepcopy(b)
    choices["C08"]["decision"] = "PRIVATE_INPUT"
    with pytest.raises(api().ReviewSessionError):
        session.adjudicate(choices)
    assert session.scoring_snapshot() == before


def test_revision_manages_history_timestamps_and_relocks_comparison(monkeypatch):
    mod = api()
    monkeypatch.setattr(mod, "_now", lambda: datetime(2026, 11, 11, tzinfo=timezone.utc))
    session = mod.ReviewSession("standard")
    seal(session)
    session.view()
    session.adjudicate({})
    session.freeze()
    old = session.scoring_snapshot()
    session.revise()
    with pytest.raises(mod.ReviewSessionError):
        session.result()
    seal(session)
    session.view()
    current = session.scoring_snapshot()
    assert current.reviews[:8] == old.reviews
    for row, prior in zip(current.reviews[8:], old.reviews):
        assert row.revision == 2 and row.supersedes_review_id == prior.review_id
        assert row.submitted_at.tzinfo is not None and row.submitted_at > old.scoring_versions[0].frozen_at
    session.adjudicate({})
    session.adjudicate({})
    assert [r.revision for r in session.scoring_snapshot().adjudications[-4:]] == [2]*4
    session.freeze()
    new = session.scoring_snapshot()
    assert new.scoring_versions[0] == old.scoring_versions[0]
    assert new.scoring_versions[1].supersedes_scoring_version == 1


@pytest.mark.parametrize("operation", ["submit", "adjudicate", "freeze", "revise"])
def test_validation_exception_rolls_back_state_and_sealing(monkeypatch, operation):
    mod = api()
    session = mod.ReviewSession("standard")
    if operation != "submit":
        seal(session)
        session.view()
    if operation in {"freeze", "revise"}:
        session.adjudicate({})
    if operation == "revise":
        session.freeze()
    before = deepcopy(session._state)
    def reject(*args, **kwargs):
        raise ValueError("PRIVATE_INPUT")
    with monkeypatch.context() as patch:
        patch.setattr(mod, "validate_scoring_bundle", reject)
        with pytest.raises(mod.ReviewSessionError) as exc:
            getattr(session, operation)(*([scores()] if operation == "submit" else [{}] if operation == "adjudicate" else []))
    assert session._state == before
    assert exc.value.__context__ is None and "PRIVATE_INPUT" not in str(exc.value)


def test_freeze_bridge_exception_also_rolls_back(monkeypatch):
    mod = api()
    session = mod.ReviewSession("standard")
    seal(session)
    session.view()
    session.adjudicate({})
    before = session.scoring_snapshot()
    def reject(*args, **kwargs):
        raise ValueError("PRIVATE_INPUT")
    monkeypatch.setattr(mod, "build_evaluation_bridge", reject)
    with pytest.raises(mod.ReviewSessionError):
        session.freeze()
    assert session.scoring_snapshot() == before


@pytest.mark.parametrize("scenario", ["failed", "cancelled"])
def test_no_draft_failure_paths_do_not_require_reviews(scenario):
    session = api().ReviewSession(scenario)
    assert session.view().image_png and session.view().outcome == scenario
    assert all(row.description is None and row.model_visibility is None for row in session.view().regions)
    with pytest.raises(api().ReviewSessionError):
        session.submit(scores())
    session.switch_role("C")
    result = session.freeze()
    assert result.status == "ready" and getattr(result.attempt_counts, scenario) == 1
    snapshot = session.scoring_snapshot()
    assert snapshot.reviews == snapshot.adjudications == ()
    assert all(row.facts is row.safety_counts is None for row in result.evaluation.region_cases)


def test_results_and_snapshots_do_not_alias_session_state():
    session = api().ReviewSession("standard")
    seal(session)
    session.view()
    session.adjudicate({})
    result = session.freeze()
    result.evaluation.attempts.clear()
    snapshot = session.scoring_snapshot()
    object.__setattr__(snapshot.reviews[0].scores.facts, "supported", 999)
    assert session.result().evaluation.attempts
    assert session.scoring_snapshot().reviews[0].scores.facts.supported == 2


def test_close_releases_session_resources_and_rejects_further_access():
    session = api().ReviewSession("standard")
    session.close()
    session.close()
    assert session._state is session._gold is session._image_png is None
    for method in (session.view, session.comparisons, session.result, session.scoring_snapshot, session.revise):
        with pytest.raises(api().ReviewSessionError):
            method()


@pytest.mark.parametrize("scenario", ["../photo.png", "", None, {}, "real"])
def test_only_predefined_scenarios_are_accepted(scenario):
    with pytest.raises(api().ReviewSessionError):
        api().ReviewSession(scenario)


@pytest.mark.parametrize("read", [None, "comparisons", "scoring_snapshot", "result"])
def test_p201_c_must_view_fixed_evidence_before_adjudicating(read):
    session = api().ReviewSession()
    session.view()  # A's viewing does not satisfy C's gate.
    seal(session)
    if read:
        getattr(session, read)()
    before = deepcopy(session._state)
    with pytest.raises(api().ReviewSessionError):
        session.adjudicate({})
    assert session._state == before
    session.view()
    session.adjudicate({})
    assert session.freeze().status == "ready"


def test_p201_revision_requires_c_to_view_again():
    session = api().ReviewSession()
    seal(session)
    session.view()
    session.adjudicate({})
    session.freeze()
    session.revise()
    session.view()  # C can view this round's fixed evidence before seals.
    seal(session)
    session.adjudicate({})
    session.freeze()
    session.revise()
    seal(session)
    with pytest.raises(api().ReviewSessionError):
        session.adjudicate({})
    session.view()
    session.adjudicate({})
    assert session.freeze().status == "ready"


@pytest.mark.parametrize("read", ["comparisons", "scoring_snapshot"])
def test_p202_opinions_exposed_survives_revisions_and_role_switches(read):
    session = api().ReviewSession()
    assert session.view().opinions_exposed is False
    seal(session)
    assert session.view().first_independent_scoring is True
    before = session._state
    getattr(session, read)()
    assert session._state != before
    assert session.view().opinions_exposed is True
    session.adjudicate({})
    session.freeze()
    session.revise()
    for role in ("A", "B", "C"):
        session.switch_role(role)
        view = session.view()
        assert view.scoring_version == 2 and view.opinions_exposed is True
        assert view.first_independent_scoring is False
        assert not any(word in repr(view) for word in ("reviewer_id", "facts", "scores_a", "scores_b"))
    seal(session)
    session.adjudicate({})
    session.freeze()
    session.revise()
    assert session.view().opinions_exposed is True
    assert session.view().first_independent_scoring is False


@pytest.mark.parametrize("sealed", [0, 1])
def test_p202_rejected_comparison_does_not_mark_exposure(sealed):
    session = api().ReviewSession()
    if sealed:
        session.submit(scores())
    session.switch_role("C")
    with pytest.raises(api().ReviewSessionError):
        session.comparisons()
    assert session.view().opinions_exposed is False


@pytest.mark.parametrize("scenario", ["failed", "cancelled"])
def test_p2_no_draft_paths_need_no_c_view_and_expose_no_opinions(scenario):
    session = api().ReviewSession(scenario)
    session.switch_role("C")
    assert session.comparisons() == ()
    assert session.freeze().status == "ready"
    session.revise()
    assert session.comparisons() == ()
    assert session.freeze().status == "ready"
    view = session.view()
    assert view.opinions_exposed is False and view.first_independent_scoring is False
