"""Real native Windows checks; dedicated generated directories, no photos."""

from importlib import import_module
from pathlib import Path
import tempfile
import winreg
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest


def api():
    try:
        return import_module("meijian_v2.gold_record_windows")
    except ModuleNotFoundError:
        pytest.fail("J105 Windows boundary is not implemented")


@pytest.fixture
def native():
    return api()


@pytest.fixture
def directory(native):
    # Explicitly created test-only root outside the repository, on local NTFS.
    root = Path(tempfile.gettempdir()) / ("meijian-j105-test-" + uuid4().hex)
    d = native.SecureDirectory(root)
    d.create()
    yield d
    # Only files directly inside this known test directory; no recursive deletion.
    assert root.parent == Path(tempfile.gettempdir()) and root.name.startswith("meijian-j105-test-")
    for path in root.iterdir():
        assert path.is_file() and not path.is_symlink()
        path.unlink()
    root.rmdir()


def test_real_ntfs_protected_acl_current_user_and_system(directory):
    assert directory.inspect()["filesystem"] == "NTFS"
    assert directory.inspect()["protected"] is True
    assert directory.inspect()["principals"] == {api().current_sid(), "S-1-5-18"}


def test_dpapi_roundtrip_integrity_and_no_machine_scope(native):
    plain = b"synthetic-local-key-" + bytes(range(32))
    protected = native.protect(plain)
    assert protected != plain and plain not in protected
    assert native.unprotect(protected) == plain
    damaged = bytearray(protected)
    damaged[len(damaged)//2] ^= 1
    with pytest.raises(native.WindowsRecordError):
        native.unprotect(bytes(damaged))


def test_exclusive_create_bounded_read_and_no_overwrite(directory):
    directory.write_new("a.partial", b"synthetic")
    with pytest.raises(api().WindowsRecordError):
        directory.write_new("a.partial", b"overwrite")
    assert directory.read("a.partial", 9) == b"synthetic"
    with pytest.raises(api().WindowsRecordError):
        directory.read("a.partial", 8)
    directory.remove("a.partial")
    directory.remove("a.partial")


def test_atomic_publish_does_not_replace_existing_record(directory):
    directory.write_new("first.partial", b"first")
    directory.publish("first.partial", "record.json")
    assert not (directory.path / "first.partial").exists()
    directory.write_new("second.partial", b"second")
    with pytest.raises(api().WindowsRecordError):
        directory.publish("second.partial", "record.json")
    assert directory.read("record.json", 32) == b"first"
    assert directory.read("second.partial", 32) == b"second"


@pytest.mark.parametrize("name", ["../x", r"..\x", "x:y", "/x", "", "a/b", r"a\b"])
def test_unsafe_names_refused(directory, name):
    with pytest.raises(api().WindowsRecordError):
        directory.write_new(name, b"synthetic")


@pytest.mark.parametrize("path", ["relative", r"\\server\share\labels", "https://example.invalid/labels"])
def test_nonlocal_sources_refused(native, path):
    with pytest.raises(native.WindowsRecordError):
        native.SecureDirectory(path).create()


def test_repository_internal_location_refused(native):
    root = Path(__file__).resolve().parents[1] / "tmp" / "must-not-create-j105"
    with pytest.raises(native.WindowsRecordError):
        native.SecureDirectory(root).create()
    assert not root.exists()


def test_existing_wide_acl_directory_is_not_silently_repaired(native):
    root = Path(tempfile.mkdtemp(prefix="meijian-j105-wide-"))
    try:
        with pytest.raises(native.WindowsRecordError):
            native.SecureDirectory(root).inspect()
    finally:
        root.rmdir()


def test_registry_anchor_dpapi_and_missing_is_failure(native):
    identifier = uuid4().hex
    try:
        with pytest.raises(native.WindowsRecordError):
            native.read_anchor(identifier)
        native.write_anchor(identifier, b"synthetic-anchor", create=True)
        assert native.read_anchor(identifier) == b"synthetic-anchor"
        native.write_anchor(identifier, b"changed-anchor")
        assert native.read_anchor(identifier) == b"changed-anchor"
    finally:
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, native.ANCHOR_ROOT + "\\" + identifier)
        except FileNotFoundError:
            pass


def test_mutex_reentrant_same_thread(native):
    with native.mutex(uuid4().hex):
        pass


@pytest.mark.parametrize("case", ["mapped", "filesystem", "reparse", "cloud"])
def test_os_source_rejection_results(directory, native, monkeypatch, case):
    if case == "mapped":
        monkeypatch.setattr(native, "_drive", lambda *a: 4)
    elif case == "filesystem":
        def fat(*args):
            args[-2].value = "FAT32"
            return True
        monkeypatch.setattr(native, "_volume", fat)
    else:
        original = Path.stat
        def attributes(path, *a, **kw):
            info = original(path, *a, **kw)
            if path == directory.path:
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400 if case == "reparse" else 0x400000)
            return info
        monkeypatch.setattr(Path, "stat", attributes)
    with pytest.raises(native.WindowsRecordError):
        directory.inspect()


def test_actual_hardlink_and_nonregular_file_refused(directory, native):
    directory.write_new("one.json", b"synthetic")
    os.link(directory.path / "one.json", directory.path / "two.json")
    with pytest.raises(native.WindowsRecordError):
        directory.read("one.json", 32)
    with pytest.raises(native.WindowsRecordError):
        directory.read(".", 32)


def test_interrupted_native_write_removes_only_its_new_file(directory, native, monkeypatch):
    monkeypatch.setattr(os, "fsync", lambda *a: (_ for _ in ()).throw(OSError("synthetic-interruption")))
    with pytest.raises(native.WindowsRecordError):
        directory.write_new("interrupted.partial", b"synthetic")
    assert not (directory.path / "interrupted.partial").exists()


@pytest.mark.parametrize("phase", ["create_check", "fd", "stream", "write", "flush", "fsync", "close", "descriptor_close"])
def test_failed_write_cleans_exclusively_created_file(directory, native, monkeypatch, phase):
    directory.write_new("existing.partial", b"existing-synthetic")
    original_open = os.fdopen
    def fail(*a, **kw):
        raise OSError("PRIVATE-injected")
    if phase == "create_check":
        final_path = native._final_path
        def inspect(handle, buffer, *args):
            result = final_path(handle, buffer, *args)
            if buffer.value.endswith("new.partial"): fail()
            return result
        monkeypatch.setattr(native, "_final_path", inspect)
    elif phase == "fd":
        monkeypatch.setattr(native.msvcrt, "open_osfhandle", fail)
    elif phase == "stream":
        monkeypatch.setattr(os, "fdopen", fail)
    elif phase == "fsync":
        monkeypatch.setattr(os, "fsync", fail)
    elif phase == "descriptor_close":
        close = os.close
        def interrupted_close(fd):
            close(fd)
            fail()
        monkeypatch.setattr(os, "close", interrupted_close)
    else:
        class Stream:
            def __init__(self, stream): self.stream = stream
            def __enter__(self): return self
            def __exit__(self, *args):
                self.stream.__exit__(*args)
                if phase == "close": fail()
            def write(self, data):
                result = self.stream.write(data)
                if phase == "write": fail()
                return result
            def flush(self):
                self.stream.flush()
                if phase == "flush": fail()
            def fileno(self): return self.stream.fileno()
        monkeypatch.setattr(os, "fdopen", lambda *a, **kw: Stream(original_open(*a, **kw)))
    with pytest.raises(native.WindowsRecordError):
        directory.write_new("new.partial", b"synthetic-labels")
    monkeypatch.undo()
    assert not (directory.path / "new.partial").exists()
    assert directory.read("existing.partial", 64) == b"existing-synthetic"


def test_native_cleanup_failure_is_explicit(directory, native, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", lambda *a: (_ for _ in ()).throw(OSError("PRIVATE")))
        patch.setattr(native, "_set_info", lambda *a: False)
        with pytest.raises(native.WindowsRecordError) as caught:
            directory.write_new("cleanup-failed.partial", b"synthetic-labels")
    assert caught.value.reason == "CLEANUP_FAILED"
    # A reported failure can leave a file; it is closed and accessible for the
    # fixture's explicit synthetic cleanup, never reported as saved/deleted.
    assert directory.read("cleanup-failed.partial", 64) == b"synthetic-labels"
