"""Synthetic-only records on real protected NTFS and current-user DPAPI."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import winreg

import pytest

from test_gold_annotation_session import freeze, seal, rows
from test_gold_record_windows import directory, native
from meijian_v2.gold_annotation_session import GoldAnnotationSession
from test_gold_annotation_ui import tk_runtime, admission


def api():
    try:
        return import_module("meijian_v2.gold_record_store")
    except ModuleNotFoundError:
        pytest.fail("J105 record store is not implemented")


@pytest.fixture
def store(directory, native):
    value = api().GoldRecordStore(directory.path)
    yield value
    if value.store_id is not None:
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, native.ANCHOR_ROOT + "\\" + value.store_id)
        except FileNotFoundError:
            pass


@pytest.fixture
def gold():
    s = GoldAnnotationSession.synthetic()
    freeze(s)
    yield s
    s.close()


def grant(s, store, **changes):
    preview = s.prepare_persistence()
    values = dict(directory=store.directory.path, approved=True, permission_ref="a" * 32,
        expires_at=datetime.now(timezone.utc) + timedelta(days=2)) | changes
    return s.authorize_persistence(preview, **values)


def saved(store, gold):
    return store.save(gold, grant(gold, store))


def test_save_roundtrip_white_list_no_media_and_readonly(store, gold, caplog, capsys):
    receipt = saved(store, gold)
    record = store.load(store.directory.path / (receipt.record_id + ".json"))
    view = record.read()
    assert record.valid and receipt.valid and not view.real_independence_verified
    assert view.unresolved_regions == 0 and view.bundle == gold.snapshot()
    assert not hasattr(record, "submit") and not hasattr(record, "revise") and not hasattr(record, "photo")
    data = store.directory.read(receipt.record_id + ".json", 4*1024*1024)
    for forbidden in (b"image_png", b"base64", b"photo_path", b"EXIF", b"PRIVATE", str(store.directory.path).encode()):
        assert forbidden not in data
    assert not caplog.text and not capsys.readouterr().out


@pytest.mark.parametrize("approved", [False, None, 1])
def test_no_approval_creates_no_key_or_records(store, gold, approved):
    before = set(store.directory.path.iterdir())
    with pytest.raises(ValueError):
        grant(gold, store, approved=approved)
    assert set(store.directory.path.iterdir()) == before and store.store_id is None


@pytest.mark.parametrize("role", ["A", "B"])
def test_save_only_c_frozen_and_new_permission(store, gold, role):
    gold.switch_role(role)
    with pytest.raises(ValueError):
        gold.prepare_persistence()
    assert not list(store.directory.path.iterdir())


def test_grant_one_use_and_bound_to_version_and_directory(store, gold):
    permission = grant(gold, store)
    receipt = store.save(gold, permission)
    with pytest.raises(api().GoldRecordError):
        store.save(gold, permission)
    assert receipt.valid
    permission = grant(gold, store)
    gold.revise()
    with pytest.raises(api().GoldRecordError):
        store.save(gold, permission)
    assert gold.view().gold_version == 2


@pytest.mark.parametrize("days", [-1, 0, 31])
def test_expiry_must_be_future_and_at_most_30_days(store, gold, days):
    with pytest.raises(ValueError):
        grant(gold, store, expires_at=datetime.now(timezone.utc) + timedelta(days=days))


def test_withdraw_restore_label_backup_still_refused(store, gold):
    receipt = saved(store, gold)
    name = receipt.record_id + ".json"
    backup = store.directory.read(name, 4*1024*1024)
    gold.revoke()
    assert not receipt.valid
    store.directory.write_new(name, backup)
    reopened = api().GoldRecordStore(store.directory.path)
    with pytest.raises(api().GoldRecordError):
        reopened.load(store.directory.path / name)


def test_restore_old_revocation_state_is_detected_by_external_anchor(store, gold):
    receipt = saved(store, gold)
    before = {p.name: store.directory.read(p.name, 4*1024*1024) for p in store.directory.path.iterdir()}
    gold.revoke()
    # Restore only managed test directory, never registry; old state remains MAC-valid.
    for p in list(store.directory.path.iterdir()):
        store.directory.remove(p.name)
    for name, data in before.items():
        store.directory.write_new(name, data)
    with pytest.raises(api().GoldRecordError):
        api().GoldRecordStore(store.directory.path).load(store.directory.path / (receipt.record_id + ".json"))


@pytest.mark.parametrize("missing", ["key", "identity", "state", "anchor"])
def test_missing_trust_state_never_reinitialized(store, gold, native, missing):
    receipt = saved(store, gold)
    if missing == "anchor":
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, native.ANCHOR_ROOT + "\\" + store.store_id)
    else:
        name = {"key": ".gold-key", "identity": ".gold-id", "state": store.state_name}[missing]
        store.directory.remove(name)
    before = set(p.name for p in store.directory.path.iterdir())
    with pytest.raises(api().GoldRecordError):
        api().GoldRecordStore(store.directory.path).load(store.directory.path / (receipt.record_id + ".json"))
    assert set(p.name for p in store.directory.path.iterdir()) == before


@pytest.mark.parametrize("field", ["expires_at", "schema_version", "workflow", "bundle", "mac", "key_id"])
def test_tampering_rejected_without_fallback(store, gold, field):
    receipt = saved(store, gold)
    name = receipt.record_id + ".json"
    data = json.loads(store.directory.read(name, 4*1024*1024))
    data[field] = "PRIVATE-corrupt"
    store.directory.remove(name)
    store.directory.write_new(name, json.dumps(data).encode())
    with pytest.raises(api().GoldRecordError, match="^GOLD_RECORD_INVALID$") as caught:
        store.load(store.directory.path / name)
    assert caught.value.__context__ is None


@pytest.mark.parametrize("data", [b'{"x":1,"x":2}', b"{", b'{"x":NaN}', b"["*33+b"0"+b"]"*33])
def test_strict_json_parser(data):
    with pytest.raises(api().GoldRecordError):
        api().parse_json(data)


def test_io_failure_preserves_memory_and_cleans_partial(store, gold, monkeypatch):
    original = gold.snapshot()
    def fail(*a):
        raise OSError("PRIVATE")
    monkeypatch.setattr(store.directory, "publish", fail)
    with pytest.raises(api().GoldRecordError):
        saved(store, gold)
    assert gold.snapshot() == original and gold.view().photo.read_bytes()
    assert not list(store.directory.path.glob("*.partial"))


@pytest.mark.parametrize("event", ["revoke", "revise", "close"])
def test_concurrent_change_during_stage_blocks_publication(store, gold, monkeypatch, event):
    entered, release = Event(), Event()
    write = store.directory.write_new
    def pause(name, data, **kwargs):
        write(name, data, **kwargs)
        if name.endswith(".partial"):
            entered.set()
            assert release.wait(10)
    monkeypatch.setattr(store.directory, "write_new", pause)
    permission = grant(gold, store)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(store.save, gold, permission)
        assert entered.wait(10)
        getattr(gold, event)()
        release.set()
        with pytest.raises(api().GoldRecordError):
            work.result(timeout=10)
    assert not list(store.directory.path.glob("*.json"))
    assert not list(store.directory.path.glob("*.partial"))


def test_publication_and_revoke_have_serial_order(store, gold, monkeypatch):
    entered, release = Event(), Event()
    publish = store.directory.publish
    def pause(*args):
        entered.set()
        assert release.wait(10)
        publish(*args)
    monkeypatch.setattr(store.directory, "publish", pause)
    permission = grant(gold, store)
    with ThreadPoolExecutor(max_workers=2) as pool:
        work = pool.submit(store.save, gold, permission)
        assert entered.wait(10)
        revocation = pool.submit(gold.revoke)
        release.set()
        receipt = work.result(timeout=10)
        revocation.result(timeout=10)
    assert not receipt.valid
    with pytest.raises(api().GoldRecordError):
        store.load(store.directory.path / (receipt.record_id + ".json"))


def test_delete_tombstone_rejects_restored_copy_and_is_idempotent(store, gold):
    receipt = saved(store, gold)
    name = receipt.record_id + ".json"
    backup = store.directory.read(name, 4*1024*1024)
    with pytest.raises(api().GoldRecordError):
        store.delete(receipt.record_id, approved=False)
    store.delete(receipt.record_id, approved=True)
    store.delete(receipt.record_id, approved=True)
    store.directory.write_new(name, backup)
    assert not receipt.valid


def test_disputed_and_history_preserved_without_claiming_quality(store):
    s = GoldAnnotationSession.synthetic()
    try:
        seal(s, b=rows("partial"))
        s.view()
        s.adjudicate({r: dict(final=None, reason_code="insufficient_evidence") for r in rows()})
        s.freeze()
        s.comparisons()
        receipt = saved(store, s)
        assert receipt.read().unresolved_regions == 4
        old = receipt.read().bundle
        s.revise()
        seal(s)
        s.view()
        s.adjudicate({})
        s.freeze()
        new = saved(store, s)
        assert new.read().bundle.annotations[:8] == old.annotations
        assert new.read().opinions_exposed and not new.read().real_independence_verified
    finally:
        s.close()


@pytest.mark.parametrize("decision", [False, None, True])
def test_tk_persistence_confirmation_and_cancel(tk_runtime, store, gold, monkeypatch, decision):
    from meijian_v2 import gold_annotation_ui as ui
    app = ui.GoldWindow(__import__("tkinter").Toplevel(tk_runtime), session=gold)
    try:
        monkeypatch.setattr(app, "_select_record_store", lambda: store)
        monkeypatch.setattr(ui.simpledialog, "askinteger", lambda *a, **kw: 2)
        monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda **kw: decision)
        app.save_record()
        assert app.session is gold and app.root.winfo_exists()
        if decision is True:
            assert app._saved_record.valid and len(list(store.directory.path.glob("*.json"))) == 1
        else:
            assert not list(store.directory.path.iterdir()) and store.store_id is None
    finally:
        app.close()


def test_tk_save_failure_keeps_gold(tk_runtime, gold, store, monkeypatch):
    import tkinter as tk
    from meijian_v2 import gold_annotation_ui as ui
    app = ui.GoldWindow(tk.Toplevel(tk_runtime), session=gold)
    try:
        monkeypatch.setattr(app, "_select_record_store", lambda: store)
        monkeypatch.setattr(ui.simpledialog, "askinteger", lambda *a, **kw: 2)
        monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda **kw: True)
        monkeypatch.setattr(store.directory, "publish", lambda *a: (_ for _ in ()).throw(OSError("PRIVATE")))
        app.save_record()
        assert app.session is gold and app.photo is not None
        assert app.feedback.get().startswith("GOLD_RECORD_INVALID") and "PRIVATE" not in app.feedback.get()
    finally:
        app.close()


def test_tk_readonly_import_delete_and_active_session_isolation(tk_runtime, gold, store, monkeypatch):
    import tkinter as tk
    from meijian_v2 import gold_annotation_ui as ui
    receipt = saved(store, gold)
    path = store.directory.path / (receipt.record_id + ".json")
    app = ui.GoldWindow(tk.Toplevel(tk_runtime))
    try:
        monkeypatch.setattr(ui.filedialog, "askopenfilename", lambda **kw: str(path))
        app.import_record()
        assert app.session is app.photo is None and app.forms == {}
        assert app._loaded_record.valid and "只读" in app.status.get()
        monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda **kw: True)
        app.delete_record()
        assert not receipt.valid and app.session is None
    finally:
        app.close()
    active = ui.GoldWindow(tk.Toplevel(tk_runtime), session=gold)
    try:
        active.import_record()
        assert active.session is gold and active._loaded_record is None
    finally:
        active.close()


def test_expiration_and_approved_cleanup_leave_unknown_files_alone(store, gold, monkeypatch):
    receipt = saved(store, gold)
    store.directory.write_new("unknown.json", b"synthetic-unknown")
    future = datetime.now(timezone.utc) + timedelta(days=3)
    monkeypatch.setattr(api(), "now", lambda: future)
    assert not receipt.valid
    with pytest.raises(api().GoldRecordError):
        store.cleanup_expired(approved=False)
    assert (store.directory.path / (receipt.record_id + ".json")).exists()
    result = store.cleanup_expired(approved=True)
    assert result.failed == 0 and result.deleted == 1
    assert store.directory.read("unknown.json", 64) == b"synthetic-unknown"
    state_name = store.state_name
    assert store.cleanup_expired(approved=True).deleted == 0
    assert store.state_name == state_name


def test_cleanup_failure_is_reported_but_restored_record_remains_invalid(store, gold, monkeypatch):
    receipt = saved(store, gold)
    remove = store.directory.remove
    def denied(name):
        if name.endswith(".json"):
            raise OSError("PRIVATE-denied")
        return remove(name)
    monkeypatch.setattr(store.directory, "remove", denied)
    result = store.delete(receipt.record_id, approved=True)
    assert result.failed == 1 and not receipt.valid
    assert (store.directory.path / (receipt.record_id + ".json")).exists()


def test_state_write_interruption_blocks_all_imports_and_preserves_memory(store, gold, monkeypatch):
    receipt = saved(store, gold)
    previous = gold.snapshot()
    write = store.directory.write_new
    def interrupted(name, data):
        if name.startswith(".state-"):
            raise OSError("PRIVATE-interrupted")
        return write(name, data)
    monkeypatch.setattr(store.directory, "write_new", interrupted)
    with pytest.raises(api().GoldRecordError):
        saved(store, gold)
    assert gold.snapshot() == previous
    with pytest.raises(api().GoldRecordError):
        api().GoldRecordStore(store.directory.path).load(store.directory.path / (receipt.record_id + ".json"))


def test_wrong_dpapi_protected_key_is_not_replaced(store, gold, native):
    receipt = saved(store, gold)
    store.directory.remove(".gold-key")
    wrong = native.protect(b"x" * 48)
    store.directory.write_new(".gold-key", wrong)
    assert not receipt.valid and store.directory.read(".gold-key", 65536) == wrong


def test_withdraw_during_open_file_write_fails_closed_then_cleans(store, gold, monkeypatch):
    entered, release = Event(), Event()
    fdopen = os.fdopen
    class PausingStream:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def __getattr__(self, name):
            return getattr(self.stream, name)
        def write(self, data):
            count = self.stream.write(data)
            if b'"meijian.gold_record.v1"' in data:
                entered.set()
                assert release.wait(10)
            return count
    monkeypatch.setattr(os, "fdopen", lambda *a, **kw: PausingStream(fdopen(*a, **kw)))
    permission = grant(gold, store)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(store.save, gold, permission)
        assert entered.wait(10)
        result = gold.revoke()
        assert result.failed >= 1  # Windows denies deletion while the staging writer owns the handle.
        release.set()
        with pytest.raises(api().GoldRecordError):
            work.result(timeout=10)
    assert not list(store.directory.path.glob("*.partial")) and not list(store.directory.path.glob("*.json"))


def test_revoke_attempts_every_known_store_even_when_first_fails(store, gold, native, monkeypatch):
    other_directory = native.SecureDirectory(store.directory.path.with_name(store.directory.path.name + "-other"))
    other_directory.create()
    other = api().GoldRecordStore(other_directory.path)
    try:
        saved(store, gold)
        second = saved(other, gold)
        monkeypatch.setattr(store, "revoke_scope", lambda *a: (_ for _ in ()).throw(api().GoldRecordError("STATE_UNVERIFIED")))
        with pytest.raises(api().GoldRecordError):
            gold.revoke()
        assert not second.valid and gold._state is None
    finally:
        if other.store_id:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, native.ANCHOR_ROOT + "\\" + other.store_id)
        for path in other_directory.path.iterdir():
            path.unlink()
        other_directory.path.rmdir()


@pytest.mark.parametrize("payload", [b" "*(4*1024*1024+1), b'{"v":1.5}'])
def test_resource_or_type_limit(payload):
    with pytest.raises(api().GoldRecordError):
        api().parse_json(payload)


@pytest.mark.parametrize("case", ["extra", "bundle_schema", "rubric", "reference", "workflow_person", "false_type", "saved_before_freeze"])
def test_authenticated_but_invalid_contract_is_rejected(store, gold, case):
    receipt = saved(store, gold)
    raw = json.loads(store.directory.read(receipt.record_id + ".json", 4*1024*1024))
    if case == "extra":
        raw["free_text"] = "PRIVATE"
    elif case == "bundle_schema":
        raw["bundle"]["schema_version"] = "meijian.annotation.v999"
    elif case == "rubric":
        raw["bundle"]["rubric_version"] = "v999"
    elif case == "reference":
        raw["bundle"]["adjudications"][0]["annotation_a_id"] = "0"*32
    elif case == "workflow_person":
        raw["workflow"]["reviewers"]["C"] = raw["workflow"]["reviewers"]["A"]
    elif case == "false_type":
        raw["workflow"]["real_independence_verified"] = 0
    else:
        raw["confirmed_at"] = "2000-01-01T00:00:00+00:00"
        raw["saved_at"] = "2000-01-01T00:00:01+00:00"
        raw["expires_at"] = "2000-01-02T00:00:00+00:00"
    _, key_id, key = store._open()
    raw["mac"] = api()._sign(raw, key)
    with pytest.raises(ValueError):
        store._validate_envelope(raw, key_id, key)


def test_trusted_previous_and_detached_read_copies(store, gold):
    old = saved(store, gold)
    copied = old.read().bundle
    object.__setattr__(copied.annotations[0], "visibility", "PRIVATE")
    assert old.read().bundle.annotations[0].visibility == "clear"
    gold.revise()
    seal(gold)
    gold.view()
    gold.adjudicate({})
    gold.freeze()
    new = saved(store, gold)
    assert store.load(store.directory.path / (new.record_id + ".json"), previous=old).valid
    with pytest.raises(api().GoldRecordError):
        store.load(store.directory.path / (old.record_id + ".json"), previous=new)


def test_tk_revoke_state_failure_removes_cached_readonly_labels(tk_runtime, store, gold, monkeypatch):
    import tkinter as tk
    from meijian_v2 import gold_annotation_ui as ui
    receipt = saved(store, gold)
    app = ui.GoldWindow(tk.Toplevel(tk_runtime))
    try:
        monkeypatch.setattr(ui.filedialog, "askopenfilename", lambda **kw: str(store.directory.path / (receipt.record_id + ".json")))
        app.import_record()
        monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda **kw: True)
        monkeypatch.setattr(app._record_store, "revoke", lambda *a, **kw: (_ for _ in ()).throw(api().GoldRecordError("STATE_UNVERIFIED")))
        app.revoke()
        assert app._loaded_record is None and not app.notebook.tabs()
        assert app.feedback.get().startswith("GOLD_RECORD_INVALID")
    finally:
        app.close()


def test_tk_expired_cleanup_does_not_require_import(tk_runtime, store, gold, monkeypatch):
    import tkinter as tk
    from meijian_v2 import gold_annotation_ui as ui
    receipt = saved(store, gold)
    monkeypatch.setattr(api(), "now", lambda: datetime.now(timezone.utc) + timedelta(days=3))
    app = ui.GoldWindow(tk.Toplevel(tk_runtime))
    try:
        monkeypatch.setattr(app, "_select_record_store", lambda: store)
        monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda **kw: True)
        app.cleanup_records()
        assert not (store.directory.path / (receipt.record_id + ".json")).exists()
        assert app.session is None and "清理失败 0" in app.feedback.get()
    finally:
        app.close()


@pytest.mark.parametrize("collision", ["registered", "unknown_json", "unknown_partial"])
def test_name_collision_never_overwrites_or_deletes_existing_data(store, gold, monkeypatch, collision):
    original = saved(store, gold)
    if collision == "registered":
        identifier = original.record_id
        name = identifier + ".json"
        before = store.directory.read(name, 4*1024*1024)
    else:
        identifier = "f"*32
        name = identifier + (".json" if collision == "unknown_json" else ".partial")
        before = b"unknown-synthetic-file"
        store.directory.write_new(name, before)
    monkeypatch.setattr(api(), "uuid4", lambda: SimpleNamespace(hex=identifier))
    with pytest.raises(api().GoldRecordError):
        saved(store, gold)
    assert store.directory.read(name, 4*1024*1024) == before
    assert original.valid


@pytest.mark.parametrize("phase", ["write_return", "verify", "publish_return", "active_state"])
def test_save_failure_cleans_owned_files_and_keeps_memory(store, gold, monkeypatch, phase):
    previous = gold.snapshot()
    write, read, publish, commit = store.directory.write_new, store.directory.read, store.directory.publish, store._commit
    def fail(): raise OSError("PRIVATE-injected")
    def interrupted_write(name, data, **kwargs):
        result = write(name, data, **kwargs)
        if phase == "write_return" and name.endswith(".partial"): fail()
        return result
    def interrupted_read(name, limit):
        if phase == "verify" and name.endswith(".partial"): fail()
        return read(name, limit)
    def interrupted_publish(*args):
        publish(*args)
        if phase == "publish_return": fail()
    def interrupted_commit(state, key):
        if phase == "active_state" and any(v["status"] == "active" for v in state["records"].values()): fail()
        return commit(state, key)
    monkeypatch.setattr(store.directory, "write_new", interrupted_write)
    monkeypatch.setattr(store.directory, "read", interrupted_read)
    monkeypatch.setattr(store.directory, "publish", interrupted_publish)
    monkeypatch.setattr(store, "_commit", interrupted_commit)
    with pytest.raises(api().GoldRecordError): saved(store, gold)
    assert not list(store.directory.path.glob("*.partial"))
    assert not list(store.directory.path.glob("*.json"))
    assert gold.snapshot() == previous and gold.view().photo.read_bytes()


def test_partial_race_collision_is_never_owned_or_deleted(store, gold, monkeypatch):
    receipt = saved(store, gold)
    write = store.directory.write_new
    collisions = []
    def collision(name, data, **kwargs):
        if name.endswith(".partial"):
            write(name, b"unknown-synthetic")
            collisions.append(name)
        return write(name, data, **kwargs)
    monkeypatch.setattr(store.directory, "write_new", collision)
    with pytest.raises(api().GoldRecordError): saved(store, gold)
    assert len(collisions) == 1
    assert store.directory.read(collisions[0], 64) == b"unknown-synthetic"
    assert receipt.valid


def test_partial_cleanup_failure_is_explicit_and_keeps_gold(store, gold, monkeypatch):
    previous = gold.snapshot()
    write, remove = store.directory.write_new, store.directory.remove
    def interrupted(name, data, **kwargs):
        write(name, data, **kwargs)
        if name.endswith(".partial"): raise OSError("PRIVATE-write")
    def blocked(name, **kwargs):
        if name.endswith(".partial"): raise OSError("PRIVATE-cleanup")
        return remove(name, **kwargs)
    monkeypatch.setattr(store.directory, "write_new", interrupted)
    monkeypatch.setattr(store.directory, "remove", blocked)
    with pytest.raises(api().GoldRecordError) as caught: saved(store, gold)
    assert caught.value.reason == "CLEANUP_FAILED"
    assert gold.snapshot() == previous and gold.view().photo.read_bytes()


@pytest.mark.parametrize("collision", ["partial_replacement", "final_collision"])
def test_exception_cleanup_never_deletes_same_name_unknown_file(store, gold, monkeypatch, collision):
    previous = gold.snapshot()
    write, publish = store.directory.write_new, store.directory.publish
    unknown = []
    def interrupted(name, data, **kwargs):
        write(name, data, **kwargs)
        if name.endswith(".partial") and collision == "partial_replacement":
            store.directory.remove(name)
            write(name, b"unknown-synthetic")
            unknown.append(name)
            raise OSError("PRIVATE-after-replacement")
    def conflicted(partial, final):
        write(final, b"unknown-synthetic")
        unknown.append(final)
        return publish(partial, final)
    monkeypatch.setattr(store.directory, "write_new", interrupted)
    if collision == "final_collision": monkeypatch.setattr(store.directory, "publish", conflicted)
    with pytest.raises(api().GoldRecordError) as caught: saved(store, gold)
    assert caught.value.reason == "CLEANUP_FAILED"
    assert len(unknown) == 1 and store.directory.read(unknown[0], 64) == b"unknown-synthetic"
    assert gold.snapshot() == previous and gold.view().photo.read_bytes()


def test_tk_photo_authorization_distinguishes_memory_and_disk(admission, monkeypatch):
    from meijian_v2 import gold_annotation_ui as ui
    texts = []
    def collect(widget):
        try: texts.append(str(widget.cget("text")))
        except __import__("tkinter").TclError: pass
        for child in widget.winfo_children(): collect(child)
    collect(admission.root)
    assert any("标签" in text and "内存" in text and "单独授权" in text for text in texts)
    assert "照片始终仅在内存" in admission.notice.get()
    monkeypatch.setattr(ui.filedialog, "askopenfilename", lambda **kw: "PRIVATE-not-read.png")
    def confirm(**kwargs):
        assert "照片始终仅在内存" in kwargs["message"]
        assert "标签默认仅内存" in kwargs["message"] and "单独授权" in kwargs["message"]
        assert "照片和标签仅在内存" not in kwargs["message"]
        return False
    monkeypatch.setattr(ui.messagebox, "askyesnocancel", confirm)
    admission.load_selected()
    assert admission.session is None and "未读取" in admission.feedback.get()


@pytest.mark.parametrize("outcome", ["saved", "directory_cancel", "days_cancel", "decline", "failure"])
@pytest.mark.parametrize("already_saved", [False, True])
def test_tk_storage_copy_matches_save_outcome(tk_runtime, store, gold, monkeypatch, outcome, already_saved):
    from meijian_v2 import gold_annotation_ui as ui
    app = ui.GoldWindow(__import__("tkinter").Toplevel(tk_runtime), session=gold)
    try:
        monkeypatch.setattr(app, "_select_record_store", lambda: store)
        monkeypatch.setattr(ui.simpledialog, "askinteger", lambda *a, **kw: 2)
        monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda **kw: True)
        # Freeze through the UI so its displayed result is exercised.
        gold.revise()
        seal(gold)
        gold.view()
        gold.adjudicate({})
        app.freeze()
        assert "未单独授权并保存成功" in app.output.get("1.0", "end")
        assert "照片始终仅在内存" in app.output.get("1.0", "end")
        if already_saved: app.save_record()
        before = set(store.directory.path.iterdir())
        receipt = app._saved_record
        if outcome == "directory_cancel": monkeypatch.setattr(app, "_select_record_store", lambda: None)
        elif outcome == "days_cancel": monkeypatch.setattr(ui.simpledialog, "askinteger", lambda *a, **kw: None)
        elif outcome == "decline": monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda **kw: False)
        elif outcome == "failure":
            monkeypatch.setattr(store.directory, "publish", lambda *a: (_ for _ in ()).throw(OSError("PRIVATE")))
        app.save_record()
        assert app.session is gold and app.root.winfo_exists()
        feedback = app.feedback.get()
        output = app.output.get("1.0", "end")
        if outcome == "saved":
            assert "已保存" in feedback and "照片始终仅在内存" in feedback
            assert "标签快照已单独授权保存" in output and "关闭后" in output
            assert app._saved_record.valid
        elif outcome == "failure":
            assert "本次保存未确认成功" in feedback and "内存 Gold 保留" in feedback
        else:
            assert "本次未写入" in feedback and "此前已保存的快照不变" in feedback
            assert set(store.directory.path.iterdir()) == before
        if receipt is not None: assert receipt.valid and "关闭即丢失。" not in output
        assert "PRIVATE" not in feedback
    finally: app.close()
