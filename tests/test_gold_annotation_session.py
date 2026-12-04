"""J1 uses generated images and anonymous, invented declarations only."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import os
import pickle
import sys

from PIL import Image
import pytest

from meijian_v2.annotation_contract import REGIONS, SUBREGIONS, validate_bundle


def api():
    try:
        return import_module("meijian_v2.gold_annotation_session")
    except ModuleNotFoundError:
        pytest.fail("J1 GoldAnnotationSession is not implemented")


def people():
    return {role: str(n) * 32 for role, n in zip("ABC", (1, 2, 3))}


def consent(**changes):
    return dict(adult_confirmed=True, single_subject_confirmed=True, original_photo_confirmed=True,
        photo_source="authorized_subject", local_visual_review_allowed=True,
        structured_label_processing_allowed=True, structured_label_storage_allowed=True,
        reviewers_and_purpose_confirmed=True, authorization_matches_photo=True,
        authorization_ref="4" * 32) | changes


def rows(visibility="clear"):
    return {r: dict(visibility=visibility, visible_subregions=sorted(SUBREGIONS[r]),
        occlusion=[], quality_limitations=[] if visibility == "clear" else ["low_detail"],
        observation_scope=sorted(SUBREGIONS[r])) for r in REGIONS}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("J1 must not read configuration or access network")
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.getaddrinfo", forbidden)
    monkeypatch.setattr("meijian_v2.vision_provider.load_local_config", forbidden)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "PRIVATE-SYNTHETIC.png"
    with Image.new("RGB", (420, 420), "orange") as image:
        image.save(path, format="PNG")
    return path


@pytest.fixture
def session():
    value = api().GoldAnnotationSession.synthetic()
    yield value
    value.close()


def seal(s, b=None):
    for role, values in (("A", rows()), ("B", rows() if b is None else b)):
        s.switch_role(role)
        s.view()
        s.submit(values)
    s.switch_role("C")


def freeze(s, choices=None):
    seal(s)
    s.view()
    s.adjudicate({} if choices is None else choices)
    return s.freeze()


@pytest.mark.parametrize("field", tuple(consent()))
def test_missing_admission_never_calls_reader(photo, monkeypatch, field):
    mod = api()
    calls = []
    monkeypatch.setattr(mod, "load_selected_photo", lambda *a: calls.append(1))
    values = consent()
    values.pop(field)
    with pytest.raises(mod.GoldSessionError):
        mod.GoldAnnotationSession(photo, consent=values, people=people())
    assert calls == []


@pytest.mark.parametrize("field,value", [("adult_confirmed", 1), ("photo_source", "unknown"),
    ("authorization_ref", "PRIVATE"), ("authorization_matches_photo", False),
    ("structured_label_processing_allowed", False), ("data_kind", "synthetic")])
def test_false_or_unrecognized_consent_is_rejected_before_read(photo, monkeypatch, field, value):
    mod = api()
    monkeypatch.setattr(mod, "load_selected_photo", lambda *a: pytest.fail("unauthorized read"))
    with pytest.raises(mod.GoldSessionError, match="^GOLD_SESSION_INVALID$"):
        mod.GoldAnnotationSession(photo, consent=consent(**{field: value}), people=people())


@pytest.mark.parametrize("role", "ABC")
def test_cannot_reuse_a_person_reference(photo, monkeypatch, role):
    mod = api()
    refs = people()
    refs[role] = refs["B" if role != "B" else "C"]
    monkeypatch.setattr(mod, "load_selected_photo", lambda *a: pytest.fail("invalid people read"))
    with pytest.raises(mod.GoldSessionError):
        mod.GoldAnnotationSession(photo, consent=consent(), people=refs)


def test_controlled_generated_file_load_is_real_route_and_does_not_write(photo, monkeypatch, caplog, capsys):
    mod = api()
    before = photo.read_bytes()
    original = Path.open
    opened = []
    def read_only(path, mode="r", *a, **kw):
        assert path == photo and mode == "rb"
        opened.append(mode)
        return original(path, mode, *a, **kw)
    monkeypatch.setattr(Path, "open", read_only)
    monkeypatch.setattr(Path, "iterdir", lambda *a: pytest.fail("no scanning"))
    with mod.GoldAnnotationSession(photo, consent=consent(), people=people()) as s:
        assert s.view().data_kind == "real_authorized"
        seal(s)
        sample = s.snapshot().samples[0]
        assert sample.split == "development" and sample.source_relation == "original"
        assert sample.remote_transfer_permission == "not_allowed"
        assert sample.photo_id not in str(photo) and len(sample.photo_id) == 32
        assert sample.authorization_ref == "4" * 32
        assert str(photo) not in repr(s) and "PRIVATE" not in repr(s.view())
    monkeypatch.setattr(Path, "open", original)
    assert photo.read_bytes() == before and opened == ["rb"]
    assert not caplog.text and not capsys.readouterr().out


@pytest.mark.parametrize("case", ["relative", "unc", "url", "mapped", "symlink", "reparse",
    "cloud", "directory", "oversize", "decode", "pixels", "changed"])
def test_source_rejection_generated_inputs_only(photo, monkeypatch, case):
    mod = api()
    selected = photo
    if case == "relative":
        selected = "PRIVATE.png"
    elif case == "unc":
        selected = r"\\PRIVATE\share\PRIVATE.png"
    elif case == "url":
        selected = "https://invalid/PRIVATE.png"
    elif case == "mapped":
        monkeypatch.setattr(mod, "_drive_type", lambda path: 4)
    elif case == "symlink":
        monkeypatch.setattr(Path, "is_symlink", lambda path: path == photo)
    elif case in {"reparse", "cloud"}:
        original = Path.stat
        def attributes(path, *a, **kw):
            info = original(path, *a, **kw)
            if path == photo:
                return SimpleNamespace(**{name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
                    | {"st_file_attributes": 0x400 if case == "reparse" else 0x400000})
            return info
        monkeypatch.setattr(Path, "stat", attributes)
    elif case == "directory":
        selected = photo.parent
    elif case == "oversize":
        with photo.open("wb") as out:
            out.truncate(8 * 1024 * 1024 + 1)
    elif case == "decode":
        photo.write_bytes(b"PRIVATE-invalid-image")
    elif case == "pixels":
        with Image.new("RGB", (4000, 3001)) as image:
            image.save(photo, format="PNG")
    elif case == "changed":
        loader = mod.load_selected_photo
        def changed(path):
            media = loader(path)
            photo.write_bytes(photo.read_bytes() + b"x")
            return media
        monkeypatch.setattr(mod, "load_selected_photo", changed)
    with pytest.raises(mod.GoldSessionError, match="^GOLD_SESSION_INVALID$") as caught:
        mod.GoldAnnotationSession(selected, consent=consent(), people=people())
    assert caught.value.__context__ is None
    assert "PRIVATE" not in repr(caught.value)


def test_all_roles_get_same_revocable_evidence_and_no_other_labels(session):
    views = []
    for role in "ABC":
        session.switch_role(role)
        v = session.view()
        views.append(v)
        assert not hasattr(v, "annotations") and not hasattr(v, "bundle")
    assert all(v.photo is views[0].photo for v in views)
    assert views[0].photo.read_bytes() == views[2].photo.read_bytes()
    session.revoke()
    with pytest.raises(ValueError):
        views[0].photo.read_bytes()


@pytest.mark.parametrize("operation", ["submit", "comparisons", "snapshot", "adjudicate", "freeze", "revise"])
def test_gates_before_view_or_seals(session, operation):
    with pytest.raises(api().GoldSessionError):
        getattr(session, operation)(rows() if operation == "submit" else {}) if operation in {"submit", "adjudicate"} else getattr(session, operation)()


def test_c_must_view_this_round_and_ab_cannot_read_peer(session):
    seal(session)
    with pytest.raises(api().GoldSessionError):
        session.adjudicate({})
    session.view()
    for role in "AB":
        session.switch_role(role)
        assert session.view().sealed
        for action in (session.comparisons, session.snapshot):
            with pytest.raises(api().GoldSessionError):
                action()
        with pytest.raises(api().GoldSessionError):
            session.submit(rows())
    session.switch_role("C")
    session.adjudicate({})


@pytest.mark.parametrize("invalid", ["missing_region", "extra_field", "bad_last_region", "empty", "model_score"])
def test_four_region_atomic_submit_rolls_back(session, invalid):
    value = rows()
    if invalid == "missing_region":
        value.pop("C08")
    elif invalid == "extra_field":
        value["C08"]["free_text"] = "PRIVATE"
    elif invalid == "bad_last_region":
        value["C08"]["visibility"] = "partial"
    elif invalid == "empty":
        value = {}
    else:
        value["B04"]["model_score"] = 0.9
    session.view()
    with pytest.raises(api().GoldSessionError):
        session.submit(value)
    assert not session.view().sealed
    session.submit(rows())
    session.switch_role("B")
    session.view()
    session.submit(rows())
    session.switch_role("C")
    assert len(session.snapshot().annotations) == 8


@pytest.mark.parametrize("resolution", ["agreement", "third_reviewer", "disputed"])
def test_legal_adjudication_and_memory_freeze(session, resolution):
    b = None if resolution == "agreement" else rows("partial")
    seal(session, b=b)
    session.view()
    choices = {} if b is None else {r: dict(final=None if resolution == "disputed" else rows()[r],
        reason_code="insufficient_evidence" if resolution == "disputed" else "visibility_difference") for r in REGIONS}
    session.adjudicate(choices)
    result = session.freeze()
    bundle = session.snapshot()
    assert bundle.gold_versions[-1].status == "frozen"
    assert result.unresolved_regions == (4 if resolution == "disputed" else 0)
    assert not result.real_independence_verified
    assert all(a.resolution_method == ("agreement" if b is None else "third_reviewer") for a in bundle.adjudications)
    assert validate_bundle(bundle) == bundle


def test_agreement_cannot_be_disputed_and_bad_reason_rolls_back(session):
    seal(session)
    session.view()
    with pytest.raises(api().GoldSessionError):
        session.adjudicate({r: dict(final=None, reason_code="insufficient_evidence") for r in REGIONS})
    assert session.snapshot().adjudications == ()


def test_revision_keeps_history_previous_times_and_exposure(session, monkeypatch):
    old_result = freeze(session)
    old = session.snapshot()
    assert session.view().opinions_exposed
    session.revise()
    session.switch_role("A")
    assert not session.view().first_independent_annotation
    assert session.view().opinions_exposed
    seal(session)
    with pytest.raises(api().GoldSessionError):
        session.adjudicate({})
    session.view()
    session.adjudicate({})
    session.freeze()
    new = session.snapshot()
    assert new.annotations[:8] == old.annotations and new.adjudications[:4] == old.adjudications
    assert new.gold_versions[0] == old.gold_versions[0]
    assert len(old.annotations) == 8 and len(new.annotations) == 16
    assert new.gold_versions[-1].supersedes_gold_version == 1
    assert all(a.submitted_at > old.gold_versions[0].frozen_at for a in new.annotations[8:])
    assert all(a.revision == 2 for a in new.annotations[8:])
    assert validate_bundle(new, previous=old) == new
    assert old_result.gold_version == 1


@pytest.mark.parametrize("action", ["submit", "adjudicate", "freeze", "revise"])
def test_validator_failure_has_trusted_previous_and_atomic_rollback(session, monkeypatch, action):
    mod = api()
    if action != "submit":
        seal(session)
        session.view()
    if action in {"freeze", "revise"}:
        session.adjudicate({})
    if action == "revise":
        session.freeze()
    session.view()
    state = session._state
    def reject(candidate, *, previous):
        assert previous is state.bundle
        raise ValueError("PRIVATE")
    monkeypatch.setattr(mod, "validate_bundle", reject)
    with pytest.raises(mod.GoldSessionError):
        getattr(session, action)(rows() if action == "submit" else {}) if action in {"submit", "adjudicate"} else getattr(session, action)()
    assert session._state is state


@pytest.mark.parametrize("role", "ABC")
def test_withdrawal_is_role_independent_idempotent_and_terminal(session, role):
    session.switch_role(role)
    prepared = session.view().photo
    media = session._photos
    session.revoke()
    session.revoke()
    session.close()
    assert not media.is_open and session._photos is session._state is None
    with pytest.raises(ValueError):
        prepared.read_bytes()
    for method in (session.view, session.snapshot, session.comparisons, session.freeze, session.revise):
        with pytest.raises(api().GoldSessionError):
            method()
    with pytest.raises(api().GoldSessionError):
        session.submit(rows())
    with pytest.raises(api().GoldSessionError):
        session.adjudicate({})


def test_context_exception_and_cancel_release_resources(session):
    prepared = session.view().photo
    with pytest.raises(RuntimeError):
        with session:
            raise RuntimeError("synthetic fault")
    with pytest.raises(ValueError):
        prepared.read_bytes()
    other = api().GoldAnnotationSession.synthetic()
    other.cancel()
    other.cancel()
    assert other._photos is None
    with pytest.raises(TypeError):
        pickle.dumps(other)


def test_read_success_followed_by_admission_failure_closes_media(photo, monkeypatch):
    mod = api()
    from meijian_v2.face_pilot import load_selected_photo
    media = load_selected_photo(photo)
    monkeypatch.setattr(mod, "load_selected_photo", lambda path: media)
    monkeypatch.setattr(mod, "validate_bundle", lambda *a, **kw: (_ for _ in ()).throw(ValueError("PRIVATE")))
    with pytest.raises(mod.GoldSessionError):
        mod.GoldAnnotationSession(photo, consent=consent(), people=people())
    assert not media.is_open


@pytest.mark.parametrize("flag", [0x1000, 0x40000, 0x400000, 0x400])
def test_cloud_or_reparse_ancestor_rejected_before_reader(photo, monkeypatch, flag):
    mod = api()
    original = Path.stat
    def changed(path, *a, **kw):
        info = original(path, *a, **kw)
        if path == photo.parent:
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=flag)
        return info
    monkeypatch.setattr(Path, "stat", changed)
    monkeypatch.setattr(mod, "load_selected_photo", lambda *a: pytest.fail("unsafe ancestor read"))
    with pytest.raises(mod.GoldSessionError):
        mod.GoldAnnotationSession(photo, consent=consent(), people=people())


def test_changed_source_after_read_closes_new_media(photo, monkeypatch):
    mod = api()
    loader = mod.load_selected_photo
    loaded = []
    def changed(path):
        media = loader(path)
        loaded.append(media)
        os.utime(photo, ns=(photo.stat().st_atime_ns, photo.stat().st_mtime_ns + 10000000))
        return media
    monkeypatch.setattr(mod, "load_selected_photo", changed)
    with pytest.raises(mod.GoldSessionError):
        mod.GoldAnnotationSession(photo, consent=consent(), people=people())
    assert len(loaded) == 1 and not loaded[0].is_open


def test_wrong_difference_reason_and_illegal_final_rollback(session):
    seal(session, b=rows("partial"))
    session.view()
    for final, reason in ((rows()["B04"], "occlusion_difference"), ({}, "visibility_difference"),
            (None, "visibility_difference"), (rows()["B04"], "insufficient_evidence")):
        choices = {r: dict(final=rows()[r], reason_code="visibility_difference") for r in REGIONS}
        choices["B04"] = dict(final=final, reason_code=reason)
        with pytest.raises(api().GoldSessionError):
            session.adjudicate(choices)
        assert session.snapshot().adjudications == ()


def test_freeze_requires_all_adjudications_and_never_unfreezes(session):
    seal(session)
    session.view()
    state = session._state
    with pytest.raises(api().GoldSessionError):
        session.freeze()
    assert session._state is state
    session.adjudicate({})
    session.freeze()
    frozen = session.snapshot()
    with pytest.raises(api().GoldSessionError):
        session.adjudicate({})
    with pytest.raises(api().GoldSessionError):
        session.freeze()
    assert session.snapshot() == frozen


def test_snapshot_is_detached_from_trusted_previous(session):
    freeze(session)
    snapshot = session.snapshot()
    object.__setattr__(snapshot.annotations[0], "visibility", "PRIVATE")
    assert session.snapshot().annotations[0].visibility == "clear"
    session.revise()
    seal(session)
    session.view()
    session.adjudicate({})
    session.freeze()
    assert len(session.snapshot().annotations) == 16


def test_new_round_requires_both_reviewers_to_view_again(session):
    freeze(session)
    session.revise()
    for role in "AB":
        session.switch_role(role)
        with pytest.raises(api().GoldSessionError):
            session.submit(rows())
        session.view()
        session.submit(rows())


def test_repeat_adjudication_appends_revision_and_preserves_old(session):
    seal(session, b=rows("partial"))
    session.view()
    choices = {r: dict(final=rows()[r], reason_code="visibility_difference") for r in REGIONS}
    session.adjudicate(choices)
    old = session.snapshot()
    session.adjudicate({r: dict(final=None, reason_code="insufficient_evidence") for r in REGIONS})
    new = session.snapshot()
    assert new.adjudications[:4] == old.adjudications
    assert all(r.revision == 2 and r.supersedes_adjudication_id == old.adjudications[i].adjudication_id
        for i, r in enumerate(new.adjudications[4:]))
    assert session.freeze().unresolved_regions == 4


def test_set_order_does_not_create_false_disagreement(session):
    b = rows()
    for value in b.values():
        value["visible_subregions"].reverse()
        value["observation_scope"].reverse()
    seal(session, b=b)
    session.view()
    assert all(not r.differences for r in session.comparisons())
    session.adjudicate({})
    assert session.freeze().unresolved_regions == 0


def test_operating_session_never_writes_files_or_logs_sensitive_data(photo, capsys, caplog):
    mod = api()
    active = [False]
    writes = []
    def audit(event, args):
        if not active[0] or event != "open":
            return
        mode, flags = args[1:3]
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            writes.append("write")
            raise RuntimeError("J1_FILE_WRITE_FORBIDDEN")
    sys.addaudithook(audit)
    active[0] = True
    try:
        with mod.GoldAnnotationSession(photo, consent=consent(), people=people()) as s:
            freeze(s)
            s.revise()
            s.revoke()
    finally:
        active[0] = False
    assert writes == []
    output = capsys.readouterr()
    assert not output.out and not output.err and not caplog.text
