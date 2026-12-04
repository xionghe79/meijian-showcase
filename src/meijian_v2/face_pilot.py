"""Single-photo face pilot preparation, restricted to offline Mock transport."""

from contextlib import ExitStack
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import stat
from threading import RLock
from time import monotonic

from .candidate_diagnostics import CandidateDiagnostic
from .media import MAX_IMAGE_BYTES, MediaError, load_photos
from .strict_report import DISCLAIMER, REGIONS as REPORT_REGIONS, format_photos, format_response
from .vision_contract import AnalysisRequest, LocalPhotoCheck, Provenance, VisionResponse
from .vision_provider import (
    AUTHORIZATION_TTL_SECONDS, ERROR_CODES, OfflineVisionAdapter, _require,
)
from .vision_validation import check, parse, validate_response

REGIONS = {"B04": "鼻基底", "B07": "鼻梁", "B08": "鼻头鼻翼", "C08": "下巴"}


class PilotError(ValueError):
    def __init__(self, code):
        super().__init__(code if code in {"PHOTO_READ_FAILED", "MEDIA_PREPROCESS_FAILED"}
                         else "PHOTO_READ_FAILED")


def _file_state(info):
    if (not stat.S_ISREG(info.st_mode) or not info.st_ino
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not 0 < info.st_size <= MAX_IMAGE_BYTES):
        raise PilotError("PHOTO_READ_FAILED")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _selected_file_info(path):
    # No directory traversal/enumeration: inspect only the selected path's ancestors.
    for parent in path.parents:
        info = parent.stat(follow_symlinks=False)
        if (not stat.S_ISDIR(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise PilotError("PHOTO_READ_FAILED")
    return path.stat(follow_symlinks=False)


def _check_final_target(source, path):
    """Windows only: resolve the actual handle, without reopening the input path."""
    import ctypes
    from ctypes import wintypes
    import msvcrt

    get_path = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
    get_path.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    get_path.restype = wintypes.DWORD
    buffer = ctypes.create_unicode_buffer(32768)
    length = get_path(msvcrt.get_osfhandle(source.fileno()), buffer, len(buffer), 0)
    if not 0 < length < len(buffer):
        raise PilotError("PHOTO_READ_FAILED")
    final_path = buffer.value.removeprefix("\\\\?\\")
    if os.path.normcase(os.path.normpath(final_path)) != os.path.normcase(os.path.normpath(path)):
        raise PilotError("PHOTO_READ_FAILED")


def _read_selected_photo(selected_path):
    """Shared handle checks; only the sanitized public wrappers call this."""
    path = Path(selected_path)
    if (not path.is_absolute() or str(path).startswith(("\\\\", "//"))
            or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            or path.is_symlink()):
        raise PilotError("PHOTO_READ_FAILED")
    checked = _selected_file_info(path)
    _file_state(checked)
    with path.open("rb") as source:
        opened = os.fstat(source.fileno())
        if _file_state(opened) != _file_state(checked):
            raise PilotError("PHOTO_READ_FAILED")
        _check_final_target(source, path)
        raw = source.read(MAX_IMAGE_BYTES + 1)
        after = os.fstat(source.fileno())
        if (_file_state(after) != _file_state(opened)
                or after.st_ctime_ns != opened.st_ctime_ns
                or len(raw) != opened.st_size):
            raise PilotError("PHOTO_READ_FAILED")
        _check_final_target(source, path)
        after = _selected_file_info(path)
        # Windows stat/fstat ctime semantics differ; compare each to its own source.
        if (_file_state(after) != _file_state(checked)
                or after.st_ctime_ns != checked.st_ctime_ns):
            raise PilotError("PHOTO_READ_FAILED")
    return raw, (opened.st_dev, opened.st_ino)


def _load_selected_photos(selected_paths, config, count):
    result, code = None, "PHOTO_READ_FAILED"
    images, identities = [], set()
    selected_path = raw = identity = None
    try:
        if type(selected_paths) not in {list, tuple} or len(selected_paths) != count:
            raise PilotError(code)
        selected_paths = tuple(selected_paths)
        for selected_path in selected_paths:
            raw, identity = _read_selected_photo(selected_path)
            if identity in identities:
                raise PilotError(code)
            identities.add(identity)
            images.append(raw)
        result = load_photos(images, config)
    except MediaError:
        code = "MEDIA_PREPROCESS_FAILED"
    except Exception:
        pass
    finally:
        selected_paths = selected_path = config = raw = identity = None
        images.clear()
        identities.clear()
    if result is None:
        raise PilotError(code)
    return result


def load_selected_photo(selected_path, config=None):
    """Read exactly one selected file; paths and original errors never escape."""
    try:
        return _load_selected_photos((selected_path,), config, 1)
    finally:
        selected_path = config = None


def load_selected_photos(selected_paths, config=None):
    """Read exactly two selected files as one atomic ordered memory set."""
    try:
        return _load_selected_photos(selected_paths, config, 2)
    finally:
        selected_paths = config = None


@dataclass(frozen=True, slots=True)
class PilotReport:
    declared_view: str
    observed_view: str | None
    status: str
    error_code: str | None
    config_version: str
    regions: dict = field(repr=False)
    provenance: Provenance = field(repr=False)
    photos: tuple[dict, ...] = field(repr=False)
    photo_id: str = "P01"
    data_kind: str = "offline_mock"
    remote_api_called: bool = False
    failure_phase: str | None = None
    contract_diagnostic: CandidateDiagnostic | None = None
    _request: AnalysisRequest | None = field(default=None, repr=False)
    _response: VisionResponse | None = field(default=None, repr=False)
    request_id: str | None = None
    http_status: int | None = None


def _report(result, context):
    from .vision_contract import VISION_CONTRACTS

    contract = VISION_CONTRACTS[context.request.schema_version]
    response = result.response
    if response is not None:
        check(type(response) is contract.response and result.error_code is None)
        response = validate_response(response, context.request)
        check(response.request_id == context.request_id and response.provenance == context.provenance)
    else:
        check(result.error_code in ERROR_CODES)
    # Whitelist the validated PhotoCheck structure, keyed by ID rather than position.
    checks = {p.photo_id: p.model_dump(include={"photo_id", "technical_quality", "quality_reasons",
        "face_count", "face_assessability", "declared_view", "declared_mirror", "orientation_status",
        "observed_view", "region_checks", "reason_codes", "retake_requirements"})
        for p in response.photos} if response else {}
    local = {p.photo_id: p for p in context.photo_checks}
    photos = tuple(checks[p.photo_id] if response else dict(
        **local[p.photo_id].model_dump(exclude={"photo_id"}), **p.model_dump(), face_count=None,
        face_assessability="unknown", observed_view="unknown", region_checks={},
        reason_codes=[], retake_requirements=[]) for p in context.request.photos)
    regions = {}
    for code in contract.subregions:
        if response is None:
            requested = code in context.request.requested_regions
            regions[code] = dict(assessment="not_evaluated" if requested else "not_requested",
                conclusion="undetermined" if requested else "not_requested",
                observations=[], evidence_photo_ids=[], limitations=["execution_failed"] if requested else [],
                retake_requirements=[])
        else:
            region = response.regions[code]
            regions[code] = region.model_dump(exclude={"observation_ids"})
            regions[code]["observations"] = [obs.model_dump(exclude={"observation_id"})
                for obs in response.observations if obs.region_code == code]
    return PilotReport(photo_id=photos[0]["photo_id"], declared_view=photos[0]["declared_view"],
        observed_view=photos[0]["observed_view"] if response else None,
        status=response.status if response else "failed",
        error_code=response.error.code if response and response.error else result.error_code,
        config_version=context.provider_config_id,
        regions=regions, provenance=context.provenance.model_copy(), photos=photos,
        failure_phase=getattr(result, "failure_phase", None),
        http_status=getattr(result, "http_status", None),
        contract_diagnostic=getattr(result, "contract_diagnostic", None),
        _request=parse(type(context.request), context.request), _response=response, request_id=context.request_id)


class FacePilotSession:
    """Trusted backend API: explicit file selection and approval, Mock only.

    Declarations must be collected by the caller before loading. authorize() is a
    trusted backend confirmation of this Mock request, never a remote capability.
    No configuration or image is read on import; no caller-controlled send mode.
    """

    def __init__(self, selected_path, *, config, transport, declarations,
                 declared_view="unknown", declared_mirror="unknown",
                 preprocess_config=None, clock=monotonic):
        self._lock = RLock()
        self._execution = None
        self._used = False
        self._closed = False
        self._photos = None
        try:
            with ExitStack() as stack:
                # The exact public adapter rejects real transports before file IO.
                self._adapter = OfflineVisionAdapter(config, transport=transport, clock=clock)
                request = parse(AnalysisRequest, dict(schema_version="meijian.vision.v1",
                    requested_regions=list(REGIONS), photos=[dict(photo_id="P01",
                        declared_view=declared_view, declared_mirror=declared_mirror)],
                    declarations=declarations))
                d = request.declarations
                _require(d.processing_consent and d.transfer_consent and d.adult_confirmed
                         and d.same_person_same_session and d.photo_source in {"self", "authorized_subject"},
                         "REMOTE_NOT_AUTHORIZED")
                self._photos = stack.enter_context(load_selected_photo(selected_path, preprocess_config))
                self._context = self._adapter.create_context(self._photos, request)
                self._confirmation = replace(self._adapter.confirmation(self._photos, self._context),
                    purpose="face_pilot_mock_only")
                # Construction succeeded; close()/execute() now own the photo lifetime.
                stack.pop_all()
        finally:
            selected_path = config = transport = declarations = preprocess_config = None

    @property
    def confirmation(self):
        """Bound photo set/count, service, model, protocol, purpose and fee boundary."""
        return self._confirmation

    def authorize(self, *, processing_approved, transfer_approved,
                  ttl_seconds=AUTHORIZATION_TTL_SECONDS):
        with self._lock:
            _require(self._execution is None, "AUTHORIZATION_ALREADY_ISSUED")
            _require(not self._closed, "EXECUTION_CANCELLED")
            _require(self._adapter.config.version == self._confirmation.config_version, "CONFIG_CHANGED")
            self._execution = self._adapter.authorize(self._photos, self._context,
                processing_approved=processing_approved, transfer_approved=transfer_approved,
                ttl_seconds=ttl_seconds)

    def execute(self):
        with self._lock:
            _require(not self._used, "EXECUTION_USED")
            _require(self._execution is not None, "REMOTE_NOT_AUTHORIZED")
            self._used = True
        try:
            return _report(self._adapter.execute(self._execution), self._context)
        finally:
            self.close()

    def cancel(self):
        with self._lock:
            if self._execution is not None:
                self._execution.cancel()
            self.close()

    def revoke(self):
        with self._lock:
            if self._execution is not None:
                self._execution.revoke()
            else:
                self.close()

    def close(self):
        with self._lock:
            if self._execution is not None:
                self._execution.cancel()
            self._closed = True
            if self._photos is not None:
                self._photos.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __repr__(self):
        return "FacePilotSession(mock_only=True)"

    def __reduce_ex__(self, protocol):
        raise TypeError("FACE_PILOT_NOT_SERIALIZABLE")


def format_summary(report):
    """Revalidate strict results before deterministic Chinese CLI display."""
    check(type(report) is PilotReport and type(report._request) is AnalysisRequest)
    request = parse(AnalysisRequest, report._request)
    if report._response is not None:
        check(type(report._response) is VisionResponse)
        check(report._response.request_id == report.request_id
              and report._response.provenance == report.provenance
              and report._response.status == report.status
              and report.error_code == (report._response.error.code if report._response.error else None))
        body = format_response(report._response, request)
    else:
        check(report.status == "failed" and report.error_code in ERROR_CODES)
        # Only local checks and request declarations exist after an execution failure.
        check(len(report.photos) == len(request.photos))
        photos = []
        for photo, metadata in zip(report.photos, request.photos):
            local = parse(LocalPhotoCheck, {key: photo[key] for key in
                ("photo_id", "technical_quality", "quality_reasons", "orientation_status")})
            check(local.photo_id == metadata.photo_id)
            photos.append(dict(**local.model_dump(exclude={"photo_id"}), **metadata.model_dump(),
                face_count=None, face_assessability="unknown", observed_view="unknown", region_checks={},
                reason_codes=[], retake_requirements=[]))
        body = "\n".join(["状态：执行失败，未生成分析结果", DISCLAIMER,
            *format_photos(photos),
            *(f"{code} {name}：" + ("执行失败，未生成分析结果。" if code in request.requested_regions
              else "未请求。") for code, name in REPORT_REGIONS.items()),
            "请先处理错误，重新执行须另行确认；不自动重试。",
            f"请求编号：{report.request_id}；契约版本：{request.schema_version}",
            "实际模型版本：" + (report.provenance.resolved_model_revision or "未知")])
    remote = report.data_kind == "remote_face_pilot"
    return "\n".join([
        ("美见面部先导：单次真实实验；结果未经独立真人准确性评测；不保存评测记录"
         if remote else "美见面部先导：仅Mock；实际真人效果未验证；不保存评测记录"),
        body,
        f"稳定错误码：{report.error_code or 'none'}",
        *([f"安全诊断阶段：{report.failure_phase}（仅代表失败所在的校验环节，不含原始响应）"]
          if remote and report.failure_phase else []),
        *([f"候选契约诊断：{report.contract_diagnostic.category}；位置："
           f"{report.contract_diagnostic.location or 'unknown'}（仅首个失败的白名单类别，不含候选值）"]
          if remote and report.contract_diagnostic else []),
        "配置版本：" + report.config_version + "；版本：" + report.provenance.model_dump_json(),
        (f"本次真实调用：{int(report.remote_api_called)}；最多1次；自动重试0；第三方留存政策未核实"
         if remote else "本次真实调用：0；Mock最多1次；自动重试0；真实外传及记录保存需另行明确确认"),
    ])
