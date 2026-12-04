"""Narrow native Windows boundary for explicitly approved local label storage.

No initialization on import. No secrets/configuration/photo access. Directory
leases prevent rename of selected ancestors; every file uses its actual handle.
"""

from contextlib import contextmanager
import ctypes as C
from ctypes import wintypes as W
from functools import wraps
import msvcrt
import os
from pathlib import Path
import re
import stat
import winreg

ANCHOR_ROOT = r"Software\MeijianV2\GoldRecords"
_K = C.WinDLL("kernel32", use_last_error=True)
_A = C.WinDLL("advapi32", use_last_error=True)
_D = C.WinDLL("crypt32", use_last_error=True)
P = C.c_void_p
_INVALID = P(-1).value
_UNSAFE = 0x400 | 0x1000 | 0x40000 | 0x400000
_REPO = Path(__file__).resolve().parents[2]


def _function(dll, name, args, result=W.BOOL):
    f = getattr(dll, name)
    f.argtypes, f.restype = args, result
    return f


_close = _function(_K, "CloseHandle", [W.HANDLE])
_local_free = _function(_K, "LocalFree", [P], P)
_create_file = _function(_K, "CreateFileW", [W.LPCWSTR, W.DWORD, W.DWORD, P, W.DWORD, W.DWORD, W.HANDLE], W.HANDLE)
_mkdir = _function(_K, "CreateDirectoryW", [W.LPCWSTR, P])
_final_path = _function(_K, "GetFinalPathNameByHandleW", [W.HANDLE, W.LPWSTR, W.DWORD, W.DWORD], W.DWORD)
_drive = _function(_K, "GetDriveTypeW", [W.LPCWSTR], W.UINT)
_volume = _function(_K, "GetVolumeInformationW", [W.LPCWSTR, W.LPWSTR, W.DWORD, P, P, P, W.LPWSTR, W.DWORD])
_set_info = _function(_K, "SetFileInformationByHandle", [W.HANDLE, C.c_int, P, W.DWORD])
_open_token = _function(_A, "OpenProcessToken", [W.HANDLE, W.DWORD, C.POINTER(W.HANDLE)])
_get_token = _function(_A, "GetTokenInformation", [W.HANDLE, C.c_int, P, W.DWORD, C.POINTER(W.DWORD)])
_sid_text = _function(_A, "ConvertSidToStringSidW", [P, C.POINTER(P)])
_sddl = _function(_A, "ConvertStringSecurityDescriptorToSecurityDescriptorW", [W.LPCWSTR, W.DWORD, C.POINTER(P), P])
_security = _function(_A, "GetSecurityInfo", [W.HANDLE, C.c_int, W.DWORD, C.POINTER(P), P, C.POINTER(P), P, C.POINTER(P)], W.DWORD)
_control = _function(_A, "GetSecurityDescriptorControl", [P, C.POINTER(W.WORD), C.POINTER(W.DWORD)])
_get_ace = _function(_A, "GetAce", [P, W.DWORD, C.POINTER(P)])
_create_mutex = _function(_K, "CreateMutexW", [P, W.BOOL, W.LPCWSTR], W.HANDLE)
_wait = _function(_K, "WaitForSingleObject", [W.HANDLE, W.DWORD], W.DWORD)
_release_mutex = _function(_K, "ReleaseMutex", [W.HANDLE])


class WindowsRecordError(ValueError):
    def __init__(self, reason="INVALID"):
        self.reason = "CLEANUP_FAILED" if reason == "CLEANUP_FAILED" else "INVALID"
        super().__init__("GOLD_STORAGE_WINDOWS_INVALID")


def _check(value):
    if not value:
        raise WindowsRecordError()


def _safe(method):
    @wraps(method)
    def call(*args, **kwargs):
        reason = "INVALID"
        try:
            return method(*args, **kwargs)
        except WindowsRecordError as error:
            reason = error.reason
        except Exception:
            pass
        args = kwargs = None
        raise WindowsRecordError(reason)
    return call


def _sid(value):
    out = P()
    _check(_sid_text(value, C.byref(out)))
    try:
        return C.wstring_at(out)
    finally:
        _local_free(out)


@_safe
def current_sid():
    token, needed = W.HANDLE(), W.DWORD()
    _check(_open_token(W.HANDLE(-1), 8, C.byref(token)))
    try:
        _get_token(token, 1, None, 0, C.byref(needed))
        data = C.create_string_buffer(needed.value)
        _check(_get_token(token, 1, data, len(data), C.byref(needed)))
        return _sid(P.from_buffer(data).value)
    finally:
        _close(token)


class _Attributes(C.Structure):
    _fields_ = [("length", W.DWORD), ("descriptor", P), ("inherit", W.BOOL)]


@contextmanager
def _attributes(registry=False):
    descriptor = P()
    rights = "KA" if registry else "FA"
    sid = current_sid()
    _check(_sddl(f"O:{sid}D:P(A;;{rights};;;{sid})(A;;{rights};;;SY)", 1, C.byref(descriptor), None))
    try:
        yield _Attributes(C.sizeof(_Attributes), descriptor, False)
    finally:
        _local_free(descriptor)


def _inspect_acl(handle, registry=False):
    owner, acl, descriptor = P(), P(), P()
    _check(_security(handle, 4 if registry else 1, 5, C.byref(owner), None, C.byref(acl), None, C.byref(descriptor)) == 0)
    try:
        flags, revision = W.WORD(), W.DWORD()
        _check(_control(descriptor, C.byref(flags), C.byref(revision)))
        _check(flags.value & 0x1000 and acl.value and _sid(owner) == current_sid())
        count = C.c_ushort.from_address(acl.value + 4).value
        _check(count == 2)
        principals = set()
        for index in range(count):
            ace = P()
            _check(_get_ace(acl, index, C.byref(ace)))
            _check(C.c_ubyte.from_address(ace.value).value == 0)
            _check(C.c_ubyte.from_address(ace.value + 1).value == 0)
            mask = W.DWORD.from_address(ace.value + 4).value
            _check(mask == (0xf003f if registry else 0x1f01ff))
            principals.add(_sid(ace.value + 8))
        _check(principals == {current_sid(), "S-1-5-18"})
        return {"protected": True, "principals": principals}
    finally:
        _local_free(descriptor)


class _Blob(C.Structure):
    _fields_ = [("length", W.DWORD), ("data", P)]


_protect = _function(_D, "CryptProtectData", [P, W.LPCWSTR, P, P, P, W.DWORD, P])
_unprotect = _function(_D, "CryptUnprotectData", [P, P, P, P, P, W.DWORD, P])


def _dpapi(data, decrypt):
    _check(type(data) is bytes and 0 < len(data) <= 65536)
    buffer = C.create_string_buffer(data)
    source, target = _Blob(len(data), C.cast(buffer, P)), _Blob()
    function = _unprotect if decrypt else _protect
    _check(function(C.byref(source), None, None, None, None, 1, C.byref(target)))  # UI_FORBIDDEN; never LOCAL_MACHINE.
    try:
        return C.string_at(target.data, target.length)
    finally:
        C.memset(target.data, 0, target.length)
        _local_free(target.data)


@_safe
def protect(data):
    return _dpapi(data, False)


@_safe
def unprotect(data):
    return _dpapi(data, True)


def _identifier(value):
    _check(type(value) is str and re.fullmatch(r"[0-9a-f]{32}", value))
    return value


@_safe
def write_anchor(identifier, data, *, create=False):
    name = ANCHOR_ROOT + "\\" + _identifier(identifier)
    if create:
        # Parent is only an application namespace; the actual per-store key has
        # its own protected DACL from creation, before any anchor is written.
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, ANCHOR_ROOT):
            pass
        with _attributes(registry=True) as attributes:
            result, disposition = W.HANDLE(), W.DWORD()
            f = _function(_A, "RegCreateKeyExW", [W.HANDLE, W.LPCWSTR, W.DWORD, W.LPWSTR, W.DWORD, W.DWORD, P, P, P], W.LONG)
            _check(f(W.HANDLE(0x80000001), name, 0, None, 0, winreg.KEY_ALL_ACCESS,
                C.byref(attributes), C.byref(result), C.byref(disposition)) == 0)
            winreg.CloseKey(int(result.value))
            _check(disposition.value == 1)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, name, 0, winreg.KEY_ALL_ACCESS) as key:
        _inspect_acl(W.HANDLE(int(key)), registry=True)
        winreg.SetValueEx(key, "anchor", 0, winreg.REG_BINARY, protect(data))
        winreg.FlushKey(key)


@_safe
def read_anchor(identifier):
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, ANCHOR_ROOT + "\\" + _identifier(identifier), 0, winreg.KEY_READ) as key:
        _inspect_acl(W.HANDLE(int(key)), registry=True)
        data, kind = winreg.QueryValueEx(key, "anchor")
        _check(kind == winreg.REG_BINARY)
        return unprotect(data)


@contextmanager
def mutex(identifier):
    handle = _create_mutex(None, False, "Local\\MeijianGold_" + _identifier(identifier))
    _check(handle)
    owned = False
    try:
        result = _wait(handle, 5000)
        owned = result in {0, 0x80}
        _check(result == 0)  # Abandoned transactions require review, not silent recovery.
        yield
    finally:
        if owned:
            _release_mutex(handle)
        _close(handle)


class SecureDirectory:
    """Only this explicitly selected dedicated directory; no photo selection IO."""

    def __init__(self, path):
        self.path = Path(path)

    def __repr__(self):
        return "SecureDirectory(local_ntfs=True)"

    def _location(self):
        path = self.path
        _check(path.is_absolute() and not str(path).startswith(("\\\\", "//")))
        _check(not path.is_relative_to(_REPO) and not path.is_relative_to(_REPO.parent / "个人美丽助理Agent"))
        _check(_drive(path.anchor) == 3)
        filesystem = C.create_unicode_buffer(32)
        _check(_volume(path.anchor, None, 0, None, None, None, filesystem, len(filesystem)))
        _check(filesystem.value == "NTFS")
        for parent in (path, *path.parents):
            _check(not (parent / ".git").exists())
            if parent.exists():
                info = parent.stat(follow_symlinks=False)
                _check(stat.S_ISDIR(info.st_mode) and not parent.is_symlink()
                    and not getattr(info, "st_file_attributes", 0) & _UNSAFE)
        return filesystem.value

    def _handle(self, path, access, *, create=False, directory=False):
        with _attributes() as attributes:
            handle = _create_file(str(path), access, 3 if directory else 1,
                C.byref(attributes) if create else None, 1 if create else 3,
                0x00200000 | (0x02000000 if directory else 0x80), None)
        _check(handle not in {None, _INVALID})
        try:
            buffer = C.create_unicode_buffer(32768)
            length = _final_path(handle, buffer, len(buffer), 0)
            _check(0 < length < len(buffer))
            final = buffer.value.removeprefix("\\\\?\\")
            _check(os.path.normcase(os.path.normpath(final)) == os.path.normcase(os.path.normpath(str(path))))
            if not directory:
                info = path.stat(follow_symlinks=False)
                _check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and not getattr(info, "st_file_attributes", 0) & _UNSAFE)
                _inspect_acl(handle)
            return handle
        except BaseException:
            try:
                if create:
                    delete = W.BOOL(True)
                    if not _set_info(handle, 4, C.byref(delete), C.sizeof(delete)):
                        raise WindowsRecordError("CLEANUP_FAILED") from None
            finally:
                _close(handle)
            raise

    @contextmanager
    def lease(self):
        handles = []
        try:
            self._location()
            for parent in reversed((self.path, *self.path.parents)):
                handles.append(self._handle(parent, 0x20000, directory=True))
            _inspect_acl(handles[-1])
            yield
        finally:
            for handle in reversed(handles):
                _close(handle)

    @staticmethod
    def _name(name):
        _check(type(name) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", name) and name not in {".", ".."})
        return name

    @_safe
    def create(self):
        self._location()
        _check(not self.path.exists())
        with _attributes() as attributes:
            _check(_mkdir(str(self.path), C.byref(attributes)))
        self.inspect()

    @_safe
    def inspect(self):
        with self.lease():
            handle = self._handle(self.path, 0x20000, directory=True)
            try:
                return dict(filesystem="NTFS", **_inspect_acl(handle))
            finally:
                _close(handle)

    @_safe
    def identity(self):
        with self.lease():
            info = self.path.stat(follow_symlinks=False)
            return f"{info.st_dev:x}:{info.st_ino:x}"

    @_safe
    def write_new(self, name, data, *, ownership=None):
        _check(type(data) is bytes and 0 < len(data) <= 4 * 1024 * 1024)
        created = {}
        try:
            with self.lease():
                path = self.path / self._name(name)
                handle = self._handle(path, 0xC0010000, create=True)
                fd = None
                try:
                    # CREATE_NEW succeeded; this handle denies replacement while
                    # recording the NTFS identity, before writing sensitive bytes.
                    info = path.stat(follow_symlinks=False)
                    created["identity"] = (info.st_dev, info.st_ino)
                    if ownership is not None:
                        ownership.update(created)
                    fd = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
                    # Retain the descriptor through stream close, including a
                    # failing flush/close; the finally block owns its one close.
                    with os.fdopen(fd, "wb", closefd=False) as stream:
                        _check(stream.write(data) == len(data))
                        stream.flush()
                        os.fsync(stream.fileno())
                except BaseException:
                    delete = W.BOOL(True)
                    if not _set_info(handle, 4, C.byref(delete), C.sizeof(delete)):
                        raise WindowsRecordError("CLEANUP_FAILED") from None
                    raise
                finally:
                    if fd is None:
                        _check(_close(handle))
                    else:
                        os.close(fd)
        except BaseException:
            if created:
                try:
                    self.remove(name, identity=created["identity"])
                except Exception:
                    raise WindowsRecordError("CLEANUP_FAILED") from None
            raise

    @_safe
    def read(self, name, limit):
        _check(type(limit) is int and 0 < limit <= 4 * 1024 * 1024)
        with self.lease():
            handle = self._handle(self.path / self._name(name), 0x80020000)
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                _check(0 < before.st_size <= limit)
                result = stream.read(limit + 1)
                after = os.fstat(stream.fileno())
                _check((before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                    == (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns))
                _check(len(result) == before.st_size)
                return result

    @_safe
    def publish(self, partial, final):
        with self.lease():
            handle = self._handle(self.path / self._name(partial), 0x80030000)
            try:
                target = str(self.path / self._name(final))
                class Rename(C.Structure):
                    _fields_ = [("flags", W.DWORD), ("root", W.HANDLE), ("length", W.DWORD), ("name", W.WCHAR * (len(target) + 1))]
                info = Rename(0, None, len(target.encode("utf-16-le")), target)
                _check(_set_info(handle, 3, C.byref(info), C.sizeof(info)))
            finally:
                _close(handle)

    @_safe
    def remove(self, name, *, identity=None):
        with self.lease():
            path = self.path / self._name(name)
            if not path.exists():
                return
            handle = self._handle(path, 0x30000)
            try:
                if identity is not None:
                    info = path.stat(follow_symlinks=False)
                    _check((info.st_dev, info.st_ino) == identity)
                delete = W.BOOL(True)
                _check(_set_info(handle, 4, C.byref(delete), C.sizeof(delete)))
            finally:
                _close(handle)
