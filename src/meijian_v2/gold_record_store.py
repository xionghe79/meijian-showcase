"""Explicitly authorized, image-free Gold records and fail-closed revocations.

The separate DPAPI registry anchor detects directory/state backup rollback. It
cannot detect simultaneous rollback of all trusted OS state or a controlled user
account. No initial import is proof of people, photo identity or label accuracy.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import wraps
import hashlib
import hmac
import json
from pathlib import Path
import secrets
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .annotation_contract import AnonymousId, AnnotationBundle, validate_bundle
from . import gold_record_windows as win

MAX_BYTES = 4 * 1024 * 1024
PRODUCER = "meijian.gold_store.v1"


class GoldRecordError(ValueError):
    def __init__(self, reason="INVALID"):
        self.reason = reason if reason in {"INVALID", "CLEANUP_FAILED", "STATE_UNVERIFIED", "LIMIT"} else "INVALID"
        super().__init__("GOLD_RECORD_INVALID")


def _require(value):
    if not value:
        raise GoldRecordError()


def _safe(method):
    @wraps(method)
    def call(*args, **kwargs):
        reason = "INVALID"
        try:
            return method(*args, **kwargs)
        except GoldRecordError as error:
            reason = error.reason
        except win.WindowsRecordError as error:
            reason = error.reason
        except Exception:
            pass
        args = kwargs = None
        raise GoldRecordError(reason)
    return call


def now():
    return datetime.now(timezone.utc)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@_safe
def parse_json(data):
    _require(type(data) is bytes and 0 < len(data) <= MAX_BYTES)
    depth, quoted, escaped = 0, False, False
    for char in data.decode("utf-8"):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            _require(depth <= 32)
        elif char in "]}":
            depth -= 1
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            result[key] = value
        return result
    def invalid(value):
        raise GoldRecordError()
    result = json.loads(data, object_pairs_hook=pairs, parse_constant=invalid, parse_float=invalid)
    _require(type(result) is dict)
    return result


class _Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, hide_input_in_errors=True)


class Workflow(_Model):
    reviewers: dict[Literal["A", "B", "C"], AnonymousId]
    single_person_simulation: bool
    opinions_exposed: bool
    current_round: int = Field(ge=1, le=20)
    real_independence_verified: Literal[False]


class Envelope(_Model):
    schema_version: Literal["meijian.gold_record.v1"]
    producer: Literal["meijian.gold_store.v1"]
    code_reference: Literal["63524f7"]
    record_id: AnonymousId
    store_id: AnonymousId
    key_id: AnonymousId
    scope_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    algorithm: Literal["HMAC-SHA256"]
    saved_at: AwareDatetime
    expires_at: AwareDatetime
    permission_ref: AnonymousId
    confirmed_at: AwareDatetime
    purpose: Literal["local_gold_reference"]
    head_gold_version: int = Field(ge=1, le=20)
    workflow: Workflow
    bundle: dict
    mac: str = Field(pattern=r"^[0-9a-f]{64}$")


class Entry(_Model):
    scope_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["pending", "active", "deleted"]
    expires_at: AwareDatetime
    record_mac: str = Field(pattern=r"^[0-9a-f]{64}$")


class Ledger(_Model):
    schema_version: Literal["meijian.gold_state.v1"]
    store_id: AnonymousId
    sequence: int = Field(ge=1)
    records: dict[AnonymousId, Entry]
    revoked_scopes: list[str]
    mac: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class PersistencePreview:
    preview_id: str
    gold_version: int
    unresolved_regions: int
    single_person_simulation: bool


@dataclass(frozen=True)
class SaveGrant:
    grant_id: str
    directory: Path = field(repr=False)
    expires_at: datetime
    permission_ref: str = field(repr=False)
    confirmed_at: datetime


@dataclass(frozen=True)
class RecordView:
    bundle: AnnotationBundle = field(repr=False)
    gold_version: int
    unresolved_regions: int
    single_person_simulation: bool
    opinions_exposed: bool
    expires_at: datetime
    real_independence_verified: bool = False
    latest_verified: bool = False


@dataclass(frozen=True)
class CleanupResult:
    deleted: int
    failed: int


@dataclass(frozen=True)
class LoadedGoldRecord:
    record_id: str
    _store: object = field(repr=False)

    def read(self):
        return self._store._read_record(self.record_id)

    @property
    def valid(self):
        try:
            self.read()
            return True
        except GoldRecordError:
            return False


def _sign(value, key):
    body = {name: item for name, item in value.items() if name != "mac"}
    return hmac.new(key, canonical(body), "sha256").hexdigest()


def _verify(value, key):
    _require(type(value.get("mac")) is str and hmac.compare_digest(value["mac"], _sign(value, key)))


def _scope(bundle, key):
    sample = bundle.samples[0]
    return hmac.new(key, canonical(["scope.v1", sample.dataset_id, sample.subject_group_id,
        sample.photo_id, sample.authorization_ref]), "sha256").hexdigest()


def _bundle(raw):
    parsed = AnnotationBundle.model_validate_json(canonical(raw))
    result = validate_bundle(parsed)
    _require(len(result.samples) == 1 and 1 <= len(result.gold_versions) <= 20)
    _require(len(result.annotations) <= 160 and len(result.adjudications) <= 1600)
    sample = result.samples[0]
    _require(sample.split == "development" and sample.source_relation == "original"
        and sample.remote_transfer_permission == "not_allowed" and sample.local_visual_review_allowed
        and sample.structured_label_storage_allowed)
    _require(all(v.status == "frozen" for v in result.gold_versions))
    _require(all(a.submission_status == "submitted" for a in result.annotations))
    return result


def _unresolved(bundle):
    version = bundle.gold_versions[-1].gold_version
    return sum(row.status == "disputed" for row in bundle.latest_adjudications if row.gold_version == version)


class GoldRecordStore:
    """No IO on construction; initialization occurs only inside approved save.

    Every read rechecks the external anchor and ledger. The store never trusts
    a JSON-supplied previous or returns a live editable annotation session.
    """

    def __init__(self, directory):
        self.directory = win.SecureDirectory(directory)
        self.store_id = None
        self.state_name = None
        self._poisoned = False

    def __repr__(self):
        return "GoldRecordStore(local_only=True)"

    def _mutex(self):
        identity = self.directory.identity()
        return win.mutex(hashlib.sha256(identity.encode()).hexdigest()[:32])

    def _open(self):
        _require(not self._poisoned)
        self.store_id = self.directory.read(".gold-id", 32).decode("ascii")
        win._identifier(self.store_id)
        secret = win.unprotect(self.directory.read(".gold-key", 65536))
        _require(len(secret) == 48)
        key_id, key = secret[:16].hex(), secret[16:]
        anchor = parse_json(win.read_anchor(self.store_id))
        _require(set(anchor) == {"store_id", "directory_id", "sequence", "state_name", "digest"})
        _require(anchor["store_id"] == self.store_id and anchor["directory_id"] == self.directory.identity())
        _require(type(anchor["state_name"]) is str and anchor["state_name"].startswith(".state-")
            and len(anchor["state_name"]) == 39)
        data = self.directory.read(anchor["state_name"], MAX_BYTES)
        _require(hmac.compare_digest(hashlib.sha256(data).hexdigest(), anchor["digest"]))
        raw = parse_json(data)
        _verify(raw, key)
        ledger = Ledger.model_validate_json(canonical(raw))
        _require(ledger.store_id == self.store_id and ledger.sequence == anchor["sequence"])
        _require(len(ledger.records) <= 256 and len(ledger.revoked_scopes) <= 256
            and all(type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s) for s in ledger.revoked_scopes))
        self.state_name = anchor["state_name"]
        return ledger, key_id, key

    def _initialize(self):
        _require(not tuple(self.directory.path.iterdir()))
        self.store_id = uuid4().hex
        self.directory.write_new(".gold-id", self.store_id.encode("ascii"))
        secret = secrets.token_bytes(48)
        self.directory.write_new(".gold-key", win.protect(secret))
        win.write_anchor(self.store_id, canonical({"blocked": True}), create=True)
        self._commit(dict(schema_version="meijian.gold_state.v1", store_id=self.store_id,
            sequence=0, records={}, revoked_scopes=[]), secret[16:])

    def _commit(self, state, key):
        # Block first: any interruption after this point denies subsequent imports.
        try:
            win.write_anchor(self.store_id, canonical({"blocked": True}))
            value = deepcopy(state)
            value["sequence"] += 1
            value["mac"] = _sign(value, key)
            Ledger.model_validate_json(canonical(value))
            name = ".state-" + uuid4().hex
            data = canonical(value)
            self.directory.write_new(name, data)
            _require(self.directory.read(name, MAX_BYTES) == data)
            anchor = dict(store_id=self.store_id, directory_id=self.directory.identity(),
                sequence=value["sequence"], state_name=name, digest=hashlib.sha256(data).hexdigest())
            win.write_anchor(self.store_id, canonical(anchor))
            self.state_name = name
        except Exception:
            self._poisoned = True
            raise GoldRecordError("STATE_UNVERIFIED") from None

    @_safe
    def save(self, session, permission):
        name = None
        ownership = {}
        try:
            with session.persistence_transaction(permission, consume=True) as packet:
                _require(permission.directory == self.directory.path)
                if not self.directory.path.exists():
                    self.directory.create()
                with self._mutex():
                    if not (self.directory.path / ".gold-id").exists():
                        self._initialize()
                    ledger, key_id, key = self._open()
                    _require(len(ledger.records) < 256)
                    bundle = _bundle(packet["bundle"])
                    scope = _scope(bundle, key)
                    _require(scope not in ledger.revoked_scopes)
                    session.bind_record_store(self, scope)
                    identifier = uuid4().hex
                    _require(identifier not in ledger.records
                        and not (self.directory.path / (identifier + ".json")).exists()
                        and not (self.directory.path / (identifier + ".partial")).exists())
                    value = dict(schema_version="meijian.gold_record.v1", producer=PRODUCER,
                        code_reference="63524f7", record_id=identifier, store_id=self.store_id, key_id=key_id,
                        scope_id=scope, algorithm="HMAC-SHA256", saved_at=now().isoformat(),
                        expires_at=permission.expires_at.isoformat(), permission_ref=permission.permission_ref,
                        confirmed_at=permission.confirmed_at.isoformat(), purpose="local_gold_reference",
                        head_gold_version=bundle.gold_versions[-1].gold_version,
                        workflow=packet["workflow"], bundle=packet["bundle"])
                    value["mac"] = _sign(value, key)
                    self._validate_envelope(value, key_id, key)
                    data = canonical(value)
                    _require(len(data) <= MAX_BYTES)
                    state = ledger.model_dump(mode="json")
                    state["records"][identifier] = dict(scope_id=scope, status="pending",
                        expires_at=value["expires_at"], record_mac=value["mac"])
                    self._commit(state, key)
                    name = identifier
            # The session lock is released during staging, so withdrawal/revision
            # can invalidate this one-use grant before publication.
            self.directory.write_new(name + ".partial", data, ownership=ownership)
            _require(self.directory.read(name + ".partial", MAX_BYTES) == data)
            with session.persistence_transaction(permission):
                with self._mutex():
                    ledger, _, key = self._open()
                    entry = ledger.records[name]
                    _require(entry.status == "pending" and entry.scope_id not in ledger.revoked_scopes
                        and now() < permission.expires_at)
                    self.directory.publish(name + ".partial", name + ".json")
                    state = ledger.model_dump(mode="json")
                    state["records"][name]["status"] = "active"
                    self._commit(state, key)  # Save linearization point: durable active anchor.
                    return LoadedGoldRecord(name, self)
        except BaseException:
            failed = 0
            if name is not None and ownership:
                # Ownership is recorded at exclusive creation, not on return
                # from write/publish. A same-name replacement is never removed.
                for suffix in (".partial", ".json"):
                    try:
                        self.directory.remove(name + suffix, identity=ownership["identity"])
                    except Exception:
                        failed += 1
            if failed:
                raise GoldRecordError("CLEANUP_FAILED") from None
            raise

    def _validate_envelope(self, raw, key_id, key):
        _verify(raw, key)
        value = Envelope.model_validate_json(canonical(raw))
        _require(value.store_id == self.store_id and value.key_id == key_id)
        _require(value.confirmed_at <= value.saved_at < value.expires_at
            and value.expires_at <= value.confirmed_at + timedelta(days=30))
        bundle = _bundle(value.bundle)
        _require(value.scope_id == _scope(bundle, key) and value.head_gold_version == bundle.gold_versions[-1].gold_version)
        workflow = value.workflow
        _require(type(raw["workflow"]["real_independence_verified"]) is bool
            and value.saved_at >= bundle.gold_versions[-1].frozen_at)
        _require(set(workflow.reviewers) == {"A", "B", "C"} and len(set(workflow.reviewers.values())) == 3
            and workflow.current_round == value.head_gold_version)
        _require({r.reviewer_id for r in bundle.annotations} == {workflow.reviewers["A"], workflow.reviewers["B"]})
        _require(all(r.adjudicator_id in {None, workflow.reviewers["C"]} for r in bundle.adjudications))
        return value, bundle

    @_safe
    def _read_record(self, identifier):
        win._identifier(identifier)
        with self._mutex():
            ledger, key_id, key = self._open()
            entry = ledger.records[identifier]
            _require(entry.status == "active" and entry.scope_id not in ledger.revoked_scopes and now() < entry.expires_at)
            raw = parse_json(self.directory.read(identifier + ".json", MAX_BYTES))
            value, bundle = self._validate_envelope(raw, key_id, key)
            _require(value.record_id == identifier and value.scope_id == entry.scope_id
                and value.expires_at == entry.expires_at and hmac.compare_digest(value.mac, entry.record_mac))
            return RecordView(bundle, value.head_gold_version, _unresolved(bundle),
                value.workflow.single_person_simulation, value.workflow.opinions_exposed, value.expires_at)

    @_safe
    def load(self, selected_file, *, previous=None):
        path = Path(selected_file)
        _require(path.parent == self.directory.path and path.suffix == ".json")
        identifier = path.stem
        view = self._read_record(identifier)
        if previous is not None:
            _require(type(previous) is LoadedGoldRecord)
            validate_bundle(view.bundle, previous=previous.read().bundle)
        return LoadedGoldRecord(identifier, self)

    def _clean(self, identifiers):
        deleted = failed = 0
        for identifier in identifiers:
            for suffix in (".json", ".partial"):
                try:
                    exists = (self.directory.path / (identifier + suffix)).exists()
                    self.directory.remove(identifier + suffix)
                    deleted += int(exists)
                except Exception:
                    failed += 1
        return CleanupResult(deleted, failed)

    @_safe
    def revoke_scope(self, scope):
        with self._mutex():
            ledger, _, key = self._open()
            _require(len(scope) == 64)
            state = ledger.model_dump(mode="json")
            if scope not in state["revoked_scopes"]:
                state["revoked_scopes"].append(scope)
                self._commit(state, key)
            return self._clean([i for i, e in ledger.records.items() if e.scope_id == scope])

    @_safe
    def revoke(self, identifier, *, approved):
        _require(approved is True)
        win._identifier(identifier)
        with self._mutex():
            ledger, _, _ = self._open()
            return self.revoke_scope(ledger.records[identifier].scope_id)

    @_safe
    def delete(self, identifier, *, approved):
        _require(approved is True)
        win._identifier(identifier)
        with self._mutex():
            ledger, _, key = self._open()
            state = ledger.model_dump(mode="json")
            if state["records"][identifier]["status"] != "deleted":
                state["records"][identifier]["status"] = "deleted"
                self._commit(state, key)
            return self._clean([identifier])

    @_safe
    def cleanup_expired(self, *, approved):
        _require(approved is True)
        with self._mutex():
            ledger, _, key = self._open()
            identifiers = [i for i, e in ledger.records.items() if e.expires_at <= now()]
            state = ledger.model_dump(mode="json")
            for identifier in identifiers:
                state["records"][identifier]["status"] = "deleted"
            if any(ledger.records[i].status != "deleted" for i in identifiers):
                self._commit(state, key)
            return self._clean(identifiers)
