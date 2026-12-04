"""J1 local, single-photo Gold workflow. No configuration, model or export IO.

Personnel and consent are declarations verified outside this process. Python
private attributes are not isolation from arbitrary code in the same process.
"""

from dataclasses import dataclass, field, replace
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import wraps
from io import BytesIO
import os
from pathlib import Path
import re
import stat
from threading import RLock
from uuid import uuid4

from PIL import Image, ImageDraw

from .annotation_contract import REGIONS, SEMANTIC_FIELDS, annotation_differences, validate_bundle
from .face_pilot import load_selected_photo
from .media import MAX_IMAGE_BYTES, load_photos

CONSENT_FLAGS = ("adult_confirmed", "single_subject_confirmed", "original_photo_confirmed",
    "local_visual_review_allowed", "structured_label_processing_allowed",
    "structured_label_storage_allowed", "reviewers_and_purpose_confirmed", "authorization_matches_photo")
# Reparse, offline, recall-on-open and recall-on-data-access. Conservative rejection.
_UNSAFE_ATTRIBUTES = 0x400 | 0x1000 | 0x40000 | 0x400000


class GoldSessionError(ValueError):
    def __init__(self):
        super().__init__("GOLD_SESSION_INVALID")


def _require(condition):
    if not condition:
        raise GoldSessionError()


def _id():
    return uuid4().hex


def _anonymous(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def _drive_type(path):
    import ctypes
    from ctypes import wintypes
    function = ctypes.WinDLL("kernel32", use_last_error=True).GetDriveTypeW
    function.argtypes = [wintypes.LPCWSTR]
    function.restype = wintypes.UINT
    return function(path.anchor)


def _source_state(path):
    _require(os.name == "nt" and path.is_absolute() and not str(path).startswith(("\\\\", "//")))
    _require(path.suffix.lower() in {".jpg", ".jpeg", ".png"} and not path.is_symlink())
    _require(_drive_type(path) == 3)  # DRIVE_FIXED; mapped/remote/unknown fail closed.
    for parent in path.parents:
        info = parent.stat(follow_symlinks=False)
        _require(stat.S_ISDIR(info.st_mode) and not getattr(info, "st_file_attributes", 0) & _UNSAFE_ATTRIBUTES)
    info = path.stat(follow_symlinks=False)
    attributes = getattr(info, "st_file_attributes", 0)
    _require(stat.S_ISREG(info.st_mode) and info.st_ino and not attributes & _UNSAFE_ATTRIBUTES)
    _require(0 < info.st_size <= MAX_IMAGE_BYTES)
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns, attributes)


def _guard(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            try:
                return method(self, *args, **kwargs)
            except (ValueError, TypeError, KeyError, RecursionError):
                pass
            except Exception:
                self.close()
            args = kwargs = None
            raise GoldSessionError()
    return call


@dataclass(frozen=True)
class GoldView:
    role: str
    sealed: bool
    data_kind: str
    photo_id: str
    photo: object = field(repr=False)
    gold_version: int
    status: str
    opinions_exposed: bool
    first_independent_annotation: bool
    single_person_simulation: bool
    real_independence_verified: bool = False


@dataclass(frozen=True)
class Comparison:
    region_code: str
    annotation_a: object
    annotation_b: object
    differences: tuple[str, ...]


@dataclass(frozen=True)
class FreezeResult:
    gold_version: int
    unresolved_regions: int
    memory_only: bool = True
    real_independence_verified: bool = False


@dataclass(frozen=True)
class _State:
    bundle: object
    sealed: frozenset[str]
    viewed: frozenset[str]
    at: datetime
    opinions_exposed: bool = False


class GoldAnnotationSession:
    """Fixed evidence/personnel; append-only, validated in-memory history.

    All methods run synchronously on the local UI thread under one lock. view()
    returns a revocable PreparedPhoto, not retained bytes. Exported copies cannot
    be revoked. No caller-supplied bundle/previous, model results or data_kind.
    """

    def __init__(self, selected_path, *, consent, people, single_person_simulation=False):
        self._lock = RLock()
        self._photos = self._state = self._cleanup = self._people = None
        ok = False
        try:
            _require(type(consent) is dict and set(consent) == set(CONSENT_FLAGS) | {"photo_source", "authorization_ref"})
            _require(all(consent[name] is True for name in CONSENT_FLAGS))
            _require(consent["photo_source"] in {"self", "authorized_subject"} and _anonymous(consent["authorization_ref"]))
            self._check_people(people)
            _require(type(single_person_simulation) is bool)
            path = Path(selected_path)
            before = _source_state(path)
            self._photos = load_selected_photo(path)
            _require(_source_state(path) == before)
            self._initialize(people, "real_authorized", consent["authorization_ref"], single_person_simulation)
            ok = True
        except Exception:
            pass
        finally:
            if not ok:
                self.close()
            selected_path = consent = people = path = before = None
        if not ok:
            raise GoldSessionError()

    @staticmethod
    def _check_people(people):
        _require(type(people) is dict and set(people) == {"A", "B", "C"})
        _require(all(_anonymous(value) for value in people.values()) and len(set(people.values())) == 3)

    @classmethod
    def synthetic(cls):
        """No file input: cannot mis-register a selected real photo as synthetic."""
        self = cls.__new__(cls)
        self._lock = RLock()
        self._photos = self._state = self._cleanup = self._people = None
        ok = False
        try:
            with Image.new("RGB", (420, 420), "#f6f7fa") as image, BytesIO() as output:
                draw = ImageDraw.Draw(image)
                draw.text((18, 16), "SYNTHETIC / NO REAL PHOTO", fill="#23324d")
                draw.ellipse((90, 60, 330, 380), fill="#f3d8bd", outline="#685b51", width=3)
                draw.line((210, 145, 195, 225, 225, 225), fill="#685b51", width=3)
                draw.arc((173, 270, 247, 300), 0, 180, fill="#685b51", width=3)
                image.save(output, format="PNG")
                self._photos = load_photos([output.getvalue()])
            self._initialize({role: _id() for role in "ABC"}, "synthetic", None, True)
            ok = True
        finally:
            if not ok:
                self.close()
        return self

    def _initialize(self, people, kind, authorization, simulation):
        self._check_people(people)
        _require(len(self._photos.photos) == 1)
        self._people = dict(people)
        self._simulation = simulation
        self._role = "A"
        self._persistence = None
        self._bound_stores = {}
        dataset = _id()
        version = "gold.j1.v1"
        bundle = validate_bundle(dict(schema_version="meijian.annotation.v1", dataset_id=dataset,
            dataset_version=version, rubric_version="v0.1", samples=[dict(dataset_id=dataset,
                dataset_version=version, photo_id=_id(), subject_group_id=_id(), data_kind=kind,
                split="development", source_relation="original", parent_photo_id=None,
                authorization_ref=authorization, local_visual_review_allowed=True,
                structured_label_storage_allowed=True, remote_transfer_permission="not_allowed")],
            annotations=[], adjudications=[], gold_versions=[dict(gold_version=1,
                supersedes_gold_version=None, status="draft", frozen_at=None)]))
        self._state = _State(bundle, frozenset(), frozenset(), datetime.now(timezone.utc))

    def _open(self):
        _require(self._state is not None and self._photos is not None and self._photos.is_open)

    def _c(self):
        self._open()
        _require(self._role == "C" and self._state.sealed == {"A", "B"})

    def _draft(self):
        _require(self._state.bundle.gold_versions[-1].status == "draft")

    def _stamp(self):
        return max(datetime.now(timezone.utc), self._state.at + timedelta(microseconds=1))

    def _candidate(self, raw):
        return validate_bundle(raw, previous=self._state.bundle)

    def _heads(self, region):
        return tuple(next(row for row in reversed(self._state.bundle.annotations)
            if row.region_code == region and row.reviewer_id == self._people[role]) for role in "AB")

    @staticmethod
    def _fields(value):
        _require(type(value) is dict and set(value) == set(SEMANTIC_FIELDS))
        return dict(value)

    @_guard
    def switch_role(self, role):
        self._open()
        _require(type(role) is str and role in {"A", "B", "C"})
        self._role = role
        self._persistence = None

    @_guard
    def view(self):
        self._open()
        state = self._state
        version = state.bundle.gold_versions[-1]
        sample = state.bundle.samples[0]
        view = GoldView(self._role, self._role in state.sealed, sample.data_kind, sample.photo_id,
            self._photos.photos[0], version.gold_version, version.status, state.opinions_exposed,
            version.gold_version == 1 and not state.opinions_exposed, self._simulation)
        self._state = replace(state, viewed=state.viewed | {self._role})
        return view

    @_guard
    def submit(self, rows):
        self._open()
        self._draft()
        _require(self._role in {"A", "B"} and self._role not in self._state.sealed and self._role in self._state.viewed)
        _require(type(rows) is dict and set(rows) == set(REGIONS))
        bundle = self._state.bundle
        raw, at = bundle.model_dump(mode="python"), self._stamp()
        sample = bundle.samples[0]
        reviewer = self._people[self._role]
        for region in REGIONS:
            history = [a for a in bundle.annotations if a.region_code == region and a.reviewer_id == reviewer]
            prior = history[-1] if history else None
            raw["annotations"] += (dict(annotation_id=_id(), dataset_id=bundle.dataset_id,
                dataset_version=bundle.dataset_version, photo_id=sample.photo_id, region_code=region,
                reviewer_id=reviewer, rubric_version=bundle.rubric_version, revision=len(history) + 1,
                supersedes_annotation_id=prior.annotation_id if prior else None, submission_status="submitted",
                submitted_at=at, **self._fields(rows[region])),)
        candidate = self._candidate(raw)
        self._state = replace(self._state, bundle=candidate, sealed=self._state.sealed | {self._role}, at=at)

    @_guard
    def comparisons(self):
        self._c()
        result = tuple(Comparison(region, *self._heads(region), annotation_differences(*self._heads(region))) for region in REGIONS)
        self._state = replace(self._state, opinions_exposed=True)
        return result

    @_guard
    def snapshot(self):
        self._c()
        # Revalidation produces a detached immutable graph, never expose trusted previous.
        result = validate_bundle(self._state.bundle.model_dump(mode="python"))
        self._state = replace(self._state, opinions_exposed=True)
        return result

    @_guard
    def adjudicate(self, choices):
        self._c()
        self._draft()
        _require("C" in self._state.viewed)
        changed = {region for region in REGIONS if annotation_differences(*self._heads(region))}
        _require(type(choices) is dict and set(choices) == changed)
        bundle = self._state.bundle
        version = bundle.gold_versions[-1].gold_version
        raw, at = bundle.model_dump(mode="python"), self._stamp()
        for region in REGIONS:
            a, b = self._heads(region)
            history = [r for r in bundle.adjudications if r.gold_version == version and r.region_code == region]
            _require(len(history) < 20)
            prior = history[-1] if history else None
            if region in changed:
                choice = choices[region]
                _require(type(choice) is dict and set(choice) == {"final", "reason_code"})
                final = None if choice["final"] is None else self._fields(choice["final"])
                reason = choice["reason_code"]
            else:
                final = {name: getattr(a, name) for name in SEMANTIC_FIELDS}
                reason = "agreement"
            values = {"final_" + name: final[name] if final is not None else ("disputed" if name == "visibility" else None)
                for name in SEMANTIC_FIELDS}
            raw["adjudications"] += (dict(adjudication_id=_id(), dataset_id=bundle.dataset_id,
                dataset_version=bundle.dataset_version, photo_id=a.photo_id, region_code=region,
                revision=len(history) + 1, supersedes_adjudication_id=prior.adjudication_id if prior else None,
                annotation_a_id=a.annotation_id, annotation_b_id=b.annotation_id,
                resolution_method="third_reviewer" if region in changed else "agreement",
                adjudicator_id=self._people["C"] if region in changed else None,
                reason_code=reason, gold_version=version, status="resolved" if final is not None else "disputed",
                adjudicated_at=at, **values),)
        candidate = self._candidate(raw)
        self._state = replace(self._state, bundle=candidate, at=at)

    @_guard
    def freeze(self):
        self._c()
        self._draft()
        _require("C" in self._state.viewed)
        raw, at = self._state.bundle.model_dump(mode="python"), self._stamp()
        raw["gold_versions"][-1].update(status="frozen", frozen_at=at)
        candidate = self._candidate(raw)
        version = candidate.gold_versions[-1].gold_version
        result = FreezeResult(version, sum(row.status == "disputed" for row in candidate.latest_adjudications if row.gold_version == version))
        self._state = replace(self._state, bundle=candidate, at=at)
        return result

    @_guard
    def revise(self):
        self._c()
        prior = self._state.bundle.gold_versions[-1]
        _require(prior.status == "frozen" and prior.gold_version < 20)
        raw, at = self._state.bundle.model_dump(mode="python"), self._stamp()
        raw["gold_versions"] += (dict(gold_version=prior.gold_version + 1,
            supersedes_gold_version=prior.gold_version, status="draft", frozen_at=None),)
        candidate = self._candidate(raw)
        self._state = replace(self._state, bundle=candidate, sealed=frozenset(), viewed=frozenset(), at=at)
        self._persistence = None

    @_guard
    def prepare_persistence(self):
        from .gold_record_store import PersistencePreview, _unresolved
        self._c()
        _require(self._state.bundle.gold_versions[-1].status == "frozen" and "C" in self._state.viewed)
        preview = PersistencePreview(_id(), self._state.bundle.gold_versions[-1].gold_version,
            _unresolved(self._state.bundle), self._simulation)
        self._persistence = (preview, self._state.bundle, None, False)
        return preview

    @_guard
    def authorize_persistence(self, preview, *, directory, approved, permission_ref, expires_at):
        from .gold_record_store import SaveGrant
        self._c()
        _require(self._persistence is not None and self._persistence[0] is preview and approved is True)
        _require(self._persistence[1] is self._state.bundle and _anonymous(permission_ref))
        at = datetime.now(timezone.utc)
        _require(isinstance(expires_at, datetime) and expires_at.tzinfo is not None
            and at < expires_at <= at + timedelta(days=30) and Path(directory).is_absolute())
        grant = SaveGrant(_id(), Path(directory), expires_at, permission_ref, at)
        self._persistence = (preview, self._state.bundle, grant, False)
        return grant

    @contextmanager
    def persistence_transaction(self, permission, *, consume=False):
        with self._lock:
            from .gold_record_store import now
            self._c()
            _require(self._persistence is not None)
            preview, bundle, grant, used = self._persistence
            _require(permission is grant and grant is not None and bundle is self._state.bundle
                and bundle.gold_versions[-1].status == "frozen" and now() < grant.expires_at)
            _require(used is (not consume))
            if consume:
                self._persistence = (preview, bundle, grant, True)
            checked = validate_bundle(bundle, previous=bundle)
            yield dict(bundle=checked.model_dump(mode="json"), workflow=dict(reviewers=dict(self._people),
                single_person_simulation=self._simulation, opinions_exposed=self._state.opinions_exposed,
                current_round=preview.gold_version, real_independence_verified=False))

    def bind_record_store(self, store, scope):
        # Called by the trusted store while persistence_transaction holds the lock.
        self._bound_stores[store.directory.path] = (store, scope)

    @_guard
    def attach_display_cleanup(self, cleanup):
        self._open()
        _require(self._cleanup is None and callable(cleanup))
        self._cleanup = cleanup

    def close(self):
        with self._lock:
            cleanup, self._cleanup = self._cleanup, None
            if self._photos is not None:
                self._photos.close()
            self._photos = self._state = self._people = None
            self._persistence = None
            self._role = None
            if cleanup is not None:
                cleanup()

    def revoke(self):
        """Any role can deliver the explicit withdrawal event; no external monitor."""
        with self._lock:
            bindings = tuple(getattr(self, "_bound_stores", {}).values())
            self.close()
        results, failed = [], False
        for store, scope in bindings:
            try:
                results.append(store.revoke_scope(scope))
            except ValueError:
                failed = True
        if failed:
            from .gold_record_store import GoldRecordError
            raise GoldRecordError("STATE_UNVERIFIED")
        self._bound_stores = {}
        if results:
            from .gold_record_store import CleanupResult
            return CleanupResult(sum(r.deleted for r in results), sum(r.failed for r in results))

    def cancel(self):
        self.close()

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return "GoldAnnotationSession(local_only=True)"

    def __reduce_ex__(self, protocol):
        raise TypeError("GOLD_SESSION_NOT_SERIALIZABLE")
