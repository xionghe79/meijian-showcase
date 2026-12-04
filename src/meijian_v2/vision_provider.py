"""V2-01C: bounded vision execution; the public adapter remains fake HTTP only.

No import/startup configuration reads, retries or payload logging.
All arguments are trusted backend inputs; this module exposes no analysis route.
"""

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import ssl
from threading import RLock, BoundedSemaphore
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
import weakref

import httpx
from pydantic import SecretStr

from .candidate_diagnostics import CandidateDiagnostic, collect_candidate_diagnostic
from .media import MemoryPhotoSet
from .vision_contract import AuthorizationBinding, CandidateData, Provenance, VisionResponse
from .probe_geometry import GeometryAssessment
from .vision_validation import checked_context, validate_authorization, validate_candidate

if TYPE_CHECKING:
    from .face_observation_pilot import ObservationDraft

LOCAL_ENV = Path(__file__).resolve().parents[2] / ".env"
PROMPT_VERSION = "meijian.vision.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.v1.1"
MAX_REQUEST_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 512 * 1024
MAX_INPUT_PNG_BYTES = 10 * 1024 * 1024
MAX_INPUT_PIXELS = 12_000_000
MAX_INPUT_PHOTOS = 3
MAX_OUTPUT_TOKENS = 8192
AUTHORIZATION_TTL_SECONDS = 120
MAX_AUTHORIZATION_TTL_SECONDS = 300
# ponytail: process-local cap; a future multiprocess service needs a different owner.
_CALL_CAPACITY = BoundedSemaphore(1)
_WIRE_LOG_LOCK = RLock()
_WIRE_LOG_ACTIVE = ContextVar("meijian_wire_log_active", default=False)
ERROR_CODES = frozenset({
    "MODEL_NOT_CONFIGURED", "MODEL_CONFIG_INVALID", "PROVIDER_PROTOCOL_UNSUPPORTED",
    "OFFLINE_TRANSPORT_REQUIRED", "REMOTE_NOT_AUTHORIZED", "PHOTO_SET_INVALID",
    "CONFIG_CHANGED", "EXECUTION_CANCELLED", "AUTHORIZATION_REVOKED", "AUTHORIZATION_EXPIRED",
    "EXECUTION_USED", "EXECUTION_BUSY", "MODEL_INPUT_LIMIT", "REQUEST_TOO_LARGE",
    "RESPONSE_TOO_LARGE", "MODEL_OUTPUT_INVALID", "RESPONSE_TRUNCATED", "PROVIDER_ERROR",
    "PROVIDER_TIMEOUT",
    "AUTHORIZATION_ALREADY_ISSUED",
})


class ProviderError(ValueError):
    """Only stable backend codes; never wrap vendor errors or payloads."""

    def __init__(self, code, *, failure_phase=None, http_status=None):
        super().__init__(code if type(code) is str and code in ERROR_CODES else "PROVIDER_ERROR")
        allowed_phases = {
            "PROVIDER_ERROR": ("http_status", "http_content_encoding"),
            "PROVIDER_TIMEOUT": ("timeout_headers_deadline", "timeout_body_deadline", "timeout_json_deadline"),
        }
        self.failure_phase = (failure_phase if type(failure_phase) is str
                              and failure_phase in allowed_phases.get(str(self), ()) else None)
        self.http_status = http_status if self.failure_phase is not None and type(http_status) is int and (
            self.failure_phase == "http_status" and 100 <= http_status <= 599 and http_status != 200
            or self.failure_phase == "http_content_encoding" and http_status == 200) else None


def _require(condition, code):
    if not condition:
        raise ProviderError(code)


@contextmanager
def _isolated_wire_logs():
    """Sanitize this synchronous wire's standard logs before factories/handlers.

    Other threads/modules retain their logging. Runtime replacement of logging
    machinery or out-of-band tracing is not supported by this in-process guard.
    """
    with _WIRE_LOG_LOCK:
        previous = logging.getLogRecordFactory()
        def factory(name, level, pathname, lineno, msg, args, exc_info,
                    func=None, sinfo=None, **kwargs):
            if _WIRE_LOG_ACTIVE.get() and name.split(".", 1)[0] in {"httpx", "httpcore"}:
                msg, args, exc_info, sinfo = "PROVIDER_WIRE_EVENT", (), None, None
            return previous(name, level, pathname, lineno, msg, args, exc_info,
                            func, sinfo, **kwargs)
        token = _WIRE_LOG_ACTIVE.set(True)
        logging.setLogRecordFactory(factory)
        try:
            yield
        finally:
            _WIRE_LOG_ACTIVE.reset(token)
            # Do not overwrite another owner's deliberate logging reconfiguration.
            if logging.getLogRecordFactory() is factory:
                logging.setLogRecordFactory(previous)


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    endpoint: str
    api_key: SecretStr = field(repr=False)
    model_id: str = ""
    protocol: str = "chat_completions"
    timeout_seconds: int = 30
    protocol_version: str = "chat.v1"

    def __post_init__(self):
        code = None
        try:
            key = self.api_key.get_secret_value() if isinstance(self.api_key, SecretStr) else self.api_key
            if not key or not self.endpoint or self.model_id == "":
                code = "MODEL_NOT_CONFIGURED"
            else:
                _require(type(key) is str and key.isascii() and all(32 < ord(c) < 127 for c in key),
                         "MODEL_CONFIG_INVALID")
                _require(type(self.endpoint) is str and self.endpoint.isascii()
                         and not any(c.isspace() or ord(c) < 32 for c in self.endpoint)
                         and "\\" not in self.endpoint, "MODEL_CONFIG_INVALID")
                url = urlsplit(self.endpoint)
                _require(url.scheme == "https" and bool(url.hostname) and url.username is None
                         and url.password is None and not url.query and not url.fragment
                         and "?" not in self.endpoint and "#" not in self.endpoint
                         and (url.port is None or 1 <= url.port <= 65535), "MODEL_CONFIG_INVALID")
                _require(self.protocol == "chat_completions", "PROVIDER_PROTOCOL_UNSUPPORTED")
                for identifier in (self.model_id, self.protocol_version):
                    _require(type(identifier) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", identifier),
                             "MODEL_CONFIG_INVALID")
                _require(type(self.timeout_seconds) is int and 1 <= self.timeout_seconds <= 60,
                         "MODEL_CONFIG_INVALID")
                object.__setattr__(self, "api_key", SecretStr(key))
        except ProviderError as error:
            code = str(error)
        except Exception:
            code = "MODEL_CONFIG_INVALID"
        finally:
            key = None
        if code:
            # Only a fixed message, raised after leaving the parse exception handler.
            self = None
            raise ProviderError(code)

    @property
    def version(self):
        # Includes credential rotation and all wire/policy choices; never exposes the key.
        digest = hashlib.sha256(_json([self.endpoint, self.model_id, self.protocol,
            self.protocol_version, self.timeout_seconds, self.api_key.get_secret_value(),
            PROMPT_VERSION, VALIDATOR_VERSION, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES,
            MAX_INPUT_PNG_BYTES, MAX_INPUT_PIXELS, MAX_INPUT_PHOTOS, MAX_OUTPUT_TOKENS])).hexdigest()
        return "cfg." + digest[:60]


def load_local_config():
    """Explicitly read ONLY this project's .env; never merge os.environ or search parents.

    Simple KEY=value, optional matching outer quotes; no shell expansion, interpolation
    or execution. No caller-supplied filename. Unknown settings grant no capability.
    """
    result, code = None, "MODEL_NOT_CONFIGURED"
    text = values = value = None
    try:
        _require(not LOCAL_ENV.is_symlink() and LOCAL_ENV.resolve() == LOCAL_ENV.absolute(),
                 "MODEL_CONFIG_INVALID")
        _require(LOCAL_ENV.stat().st_size <= 16 * 1024, "MODEL_CONFIG_INVALID")
        text = LOCAL_ENV.read_text(encoding="utf-8-sig")
        values = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, value = line.partition("=")
            name, value = name.strip(), value.strip()
            _require(separator and re.fullmatch(r"[A-Z][A-Z0-9_]*", name)
                     and name not in values, "MODEL_CONFIG_INVALID")
            if value[:1] in {"'", '"'}:
                _require(len(value) >= 2 and value[-1] == value[0], "MODEL_CONFIG_INVALID")
                value = value[1:-1]
            values[name] = value
        result = ProviderConfig(endpoint=values.get("MEIJIAN_MODEL_ENDPOINT", ""),
            api_key=values.get("MEIJIAN_MODEL_API_KEY", ""),
            model_id=values.get("MEIJIAN_MODEL_ID", ""),
            protocol=values.get("MEIJIAN_MODEL_PROTOCOL", ""),
            timeout_seconds=int(values.get("MEIJIAN_MODEL_TIMEOUT_SECONDS", "30")))
    except FileNotFoundError:
        pass
    except ProviderError as error:
        code = str(error)
    except Exception:
        code = "MODEL_CONFIG_INVALID"
    finally:
        text = values = value = line = None
    if result is None:
        raise ProviderError(code)
    return result


@dataclass(frozen=True, slots=True)
class Confirmation:
    endpoint: str
    model_id: str
    protocol: str
    config_version: str
    photo_set_id: str
    photo_count: int
    purpose: str = "local_visual_experiment"
    transfer_content: str = "normalized PNG images and bounded visual instructions"
    fee_notice: str = "offline mock only; real service/photographs/cost need new explicit approval"


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    response: "VisionResponse | GeometryAssessment | ObservationDraft | None" = field(default=None, repr=False)
    error_code: str | None = None
    config_version: str | None = None
    remote_api_called: bool = False
    provenance: Provenance | None = field(default=None, repr=False)
    failure_phase: str | None = None  # A fixed internal phase only; never supplier text.
    contract_diagnostic: CandidateDiagnostic | None = None
    http_status: int | None = None


class _ApprovalEvent:
    """One backend confirmation event, distinct from its single execution permit.

    Pending at context creation; recording the binding is permanent. Access and
    issuance serialize on the bound MemoryPhotoSet lock, including across adapters.
    """

    def __init__(self, context):
        self.context_ref = weakref.ref(context)
        self.binding = None

    def __reduce_ex__(self, protocol):
        raise TypeError("APPROVAL_NOT_SERIALIZABLE")


class AuthorizedExecution:
    """Backend-owned capability. Never accept a serialized binding as this object."""

    def __init__(self, *, owner, photos, source, context, confirmation, digest, deadline):
        self._owner = owner
        self._photos = weakref.ref(photos)
        self._source = source
        self._source_snapshot = source.model_dump(mode="python")
        self._context = context
        self._confirmation = confirmation
        self._digest = digest
        self._deadline = deadline
        self._send_deadline = None
        self._state = "ready"
        self._cancelled = False
        self._revoked = False
        self._remote_api_called = False
        self._lock = RLock()

    @property
    def confirmation(self):
        return self._confirmation

    def cancel(self):
        with self._lock:
            self._cancelled = True

    def revoke(self):
        with self._lock:
            self._revoked = True

    def __repr__(self):
        return "AuthorizedExecution(<opaque>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("EXECUTION_NOT_SERIALIZABLE")


def _photo_digest(photos):
    _require(type(photos) is MemoryPhotoSet and photos.is_open, "PHOTO_SET_INVALID")
    digest = hashlib.sha256(_json(photos.safe_metadata()))
    for photo in photos.photos:
        # Fixed-length per-image hashes also bind boundaries between image buffers.
        digest.update(hashlib.sha256(photos._buffers[photo._index]).digest())
    return digest.digest()


def _strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "MODEL_OUTPUT_INVALID")
            result[key] = value
        return result
    def constant(value):
        raise ProviderError("MODEL_OUTPUT_INVALID")
    parsed, valid = None, False
    try:
        parsed = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
        valid = True
    except Exception:
        pass
    finally:
        raw = None
    _require(valid, "MODEL_OUTPUT_INVALID")
    return parsed


class _VisionAdapter:
    """Shared backend execution policy; concrete adapters own their wire policy."""

    _remote = False
    _diagnose_provider_failure = False

    def __init__(self, config, *, transport=None, clock=monotonic):
        _require(type(config) is ProviderConfig, "MODEL_NOT_CONFIGURED")
        self.config = config
        self._transport = transport
        self._clock = clock
        self._identity = object()
        self._capacity = _CALL_CAPACITY

    def __repr__(self):
        return "OfflineVisionAdapter(offline_only=True)"

    def _provenance(self, photos):
        return Provenance(requested_model=self.config.model_id, resolved_model_revision=None,
            prompt_version=PROMPT_VERSION, preprocess_version=photos.preprocess_version,
            validator_version=VALIDATOR_VERSION)

    def create_context(self, photos, request):
        context = photos.create_context(request=request, provenance=self._provenance(photos),
                                        provider_config_id=self.config.version)
        context._approval_event = _ApprovalEvent(context)
        return context

    def _check_binding(self, photos, context):
        _require(type(photos) is MemoryPhotoSet and photos.is_open, "PHOTO_SET_INVALID")
        _require(context._media_set_ref is not None and context._media_set_ref() is photos
                 and photos.matches_context(context), "PHOTO_SET_INVALID")
        _require(context.provider_config_id == self.config.version
                 and context.provenance == self._provenance(photos)
                 and context.origin == "model_candidate" and not context.remote_api_called,
                 "REMOTE_NOT_AUTHORIZED")

    def confirmation(self, photos, context):
        self._check_binding(photos, context)
        return Confirmation(self.config.endpoint, self.config.model_id, self.config.protocol,
                            self.config.version, photos.photo_set_id, len(photos.photos))

    def authorize(self, photos, context, *, processing_approved, transfer_approved,
                  ttl_seconds=AUTHORIZATION_TTL_SECONDS):
        """Confirm once and issue once for this exact backend-created context.

        Repeated flags/IDs do not prove a new confirmation. Another analysis needs
        create_context() and a new explicit trusted-backend approval, after any outcome.
        """
        result, code = None, "REMOTE_NOT_AUTHORIZED"
        try:
            _require(processing_approved is True and transfer_approved is True, code)
            _require(type(ttl_seconds) in {int, float} and math.isfinite(ttl_seconds)
                     and 0 < ttl_seconds <= MAX_AUTHORIZATION_TTL_SECONDS, code)
            _require(type(photos) is MemoryPhotoSet, "PHOTO_SET_INVALID")
            with photos._lock:
                self._check_binding(photos, context)
                event = context._approval_event
                _require(type(event) is _ApprovalEvent and event.context_ref() is context,
                         "REMOTE_NOT_AUTHORIZED")
                _require(event.binding is None, "AUTHORIZATION_ALREADY_ISSUED")
                approved = checked_context(context)
                approved.authorization = AuthorizationBinding(request_id=context.request_id,
                    purpose="local_visual_experiment", confirmed_at=datetime.now(timezone.utc),
                    photo_set_id=photos.photo_set_id, provider_config_id=self.config.version,
                    processing_approved=True, transfer_approved=True)
                validate_authorization(approved, remote=True)
                result = AuthorizedExecution(owner=self._identity, photos=photos, source=context,
                    context=approved, confirmation=self.confirmation(photos, context),
                    digest=_photo_digest(photos), deadline=self._clock() + ttl_seconds)
                event.binding = approved.authorization
        except ProviderError as error:
            code = str(error)
        except Exception:
            pass
        finally:
            photos = context = approved = event = None
        if result is None:
            raise ProviderError(code)
        return result

    def _lifecycle_error(self, execution):
        # Called under execution._lock for admission, publication and failure.
        if execution._revoked:
            return "AUTHORIZATION_REVOKED"
        if execution._cancelled:
            return "EXECUTION_CANCELLED"
        now = self._clock()
        if execution._send_deadline is not None and now >= execution._send_deadline:
            return "PROVIDER_TIMEOUT"
        if now >= execution._deadline:
            return "AUTHORIZATION_EXPIRED"
        return None

    def _check_execution(self, execution, photos):
        code = self._lifecycle_error(execution)
        _require(code is None, code)
        _require(self.config.version == execution.confirmation.config_version, "CONFIG_CHANGED")
        _require(_photo_digest(photos) == execution._digest, "PHOTO_SET_INVALID")
        self._check_binding(photos, execution._source)
        _require(execution._source.model_dump(mode="python") == execution._source_snapshot,
                 "REMOTE_NOT_AUTHORIZED")
        _require(execution._source.request_id == execution._context.request_id
                 and execution._source.photo_set_id == execution._context.photo_set_id,
                 "REMOTE_NOT_AUTHORIZED")
        validate_authorization(execution._context, remote=True)

    def _instructions(self, context):
        system = ("Return ONLY a JSON CandidateData object matching this schema. Visible candidates only; "
            "never infer causes, diagnoses, treatment, dosage, coordinates, authorization, provenance, "
            "versions or final status. Use only supplied photo IDs and supported visible regions. "
            "If evidence is missing, use unassessable/undetermined and retake requirements. "
            "Do not guess side or orientation. Schema: " + _json(CandidateData.model_json_schema()).decode())
        text = _json(context.request.model_dump(mode="json")).decode()
        return system, text

    def _check_candidate_contract(self, data):
        # Includes the canonical candidate's internal cross-field invariants.
        # The ordinary adapter retains its existing validation behavior.
        return None

    def _prepare_candidate(self, data, context):
        return data

    def _validate_output(self, data, context):
        return validate_candidate(data, context)

    def _output_token_limit(self):
        return MAX_OUTPUT_TOKENS

    def _request_body(self, photos, context):
        _require(1 <= len(photos.photos) <= MAX_INPUT_PHOTOS, "MODEL_INPUT_LIMIT")
        sizes = []
        for photo in photos.photos:
            width, height = photo.metadata.output_size
            size = len(photos._buffers[photo._index])
            _require(width * height <= MAX_INPUT_PIXELS and size <= MAX_INPUT_PNG_BYTES,
                     "MODEL_INPUT_LIMIT")
            sizes.append(size)
        system, text = self._instructions(context)
        content = [{"type": "text", "text": text}]
        for _ in sizes:
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}})
        body = dict(model=self.config.model_id, messages=[{"role": "system", "content": system},
            {"role": "user", "content": content}], stream=False, temperature=0,
            max_tokens=self._output_token_limit(), response_format={"type": "json_object"})
        # Exact wire estimate before Base64 allocation; Base64 needs no JSON escaping.
        predicted = len(_json(body)) + sum(4 * ((n + 2) // 3) for n in sizes)
        _require(predicted <= MAX_REQUEST_BYTES, "REQUEST_TOO_LARGE")
        for item, photo in zip(content[1:], photos.photos):
            item["image_url"]["url"] += base64.b64encode(photos._buffers[photo._index]).decode("ascii")
        encoded = _json(body)
        _require(len(encoded) <= MAX_REQUEST_BYTES, "REQUEST_TOO_LARGE")
        return encoded

    def _new_transport(self, tls):
        return self._transport

    def _send(self, body, config, execution, photos):
        tls = ssl.create_default_context()
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        wire = self._new_transport(tls)
        started = None
        def check_deadline(phase):
            if self._clock() - started >= config.timeout_seconds:
                raise ProviderError("PROVIDER_TIMEOUT", failure_phase=phase)

        def admit_and_send(request):
            nonlocal started
            with execution._lock, photos._lock:
                self._check_execution(execution, photos)
                execution._state = "in_flight"
                started = self._clock()
                execution._send_deadline = started + config.timeout_seconds
                execution._remote_api_called = self._remote
                execution._context.remote_api_called = self._remote
            return wire.handle_request(request)
        class AdmissionTransport(httpx.BaseTransport):
            def handle_request(self, request):
                return admit_and_send(request)

            def close(self):
                wire.close()
        with httpx.Client(transport=AdmissionTransport(), verify=tls, trust_env=False,
                          follow_redirects=False, timeout=config.timeout_seconds,
                          limits=httpx.Limits(max_connections=1, max_keepalive_connections=0)) as client:
            request = client.build_request("POST", config.endpoint, content=body,
                headers={"Authorization": "Bearer " + config.api_key.get_secret_value(),
                         "Content-Type": "application/json", "Accept-Encoding": "identity"})
            response = client.send(request, stream=True)
            try:
                check_deadline("timeout_headers_deadline")
                if response.status_code != 200:
                    raise ProviderError("PROVIDER_ERROR", failure_phase="http_status", http_status=response.status_code)
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ProviderError("PROVIDER_ERROR", failure_phase="http_content_encoding", http_status=200)
                length = response.headers.get("content-length")
                if length is not None:
                    _require(length.isdigit() and int(length) <= MAX_RESPONSE_BYTES, "RESPONSE_TOO_LARGE")
                raw = bytearray()
                chunks = [response.content] if response.is_stream_consumed else response.iter_raw()
                for chunk in chunks:
                    check_deadline("timeout_body_deadline")
                    _require(len(raw) + len(chunk) <= MAX_RESPONSE_BYTES, "RESPONSE_TOO_LARGE")
                    raw.extend(chunk)
                check_deadline("timeout_body_deadline")
                try:
                    return _strict_json(raw)
                finally:
                    check_deadline("timeout_json_deadline")
            finally:
                response.close()

    def execute(self, execution):
        """Consume once, admit at most one send, discard any late invalid response.

        Admission under execution+photo locks is the send's linearization point.
        Cancellation before admission gives zero calls; after admission cannot unsend.
        No retry is possible for this capability, including on local preflight failure.
        """
        if type(execution) is not AuthorizedExecution or execution._owner is not self._identity:
            return ExecutionResult(error_code="REMOTE_NOT_AUTHORIZED")
        with execution._lock:
            if execution._state != "ready":
                return ExecutionResult(error_code="EXECUTION_USED", config_version=execution.confirmation.config_version,
                                       remote_api_called=execution._remote_api_called,
                                       provenance=execution._context.provenance.model_copy())
            execution._state = "building"
        response, code, body, acquired = None, None, None, False
        failure_phase = "preflight"
        provider_phase = http_status = None
        timeout_phase = None
        diagnostic = None
        try:
            acquired = self._capacity.acquire(blocking=False)
            _require(acquired, "EXECUTION_BUSY")
            photos = execution._photos()
            _require(photos is not None, "PHOTO_SET_INVALID")
            with execution._lock, photos._lock:
                self._check_execution(execution, photos)
            # Building is cancellable; recheck immediately before the single admission.
            with photos._lock:
                body = self._request_body(photos, execution._context)
            with execution._lock, photos._lock:
                self._check_execution(execution, photos)
                config = self.config
            failure_phase = "http_response_json"
            with _isolated_wire_logs():
                envelope = self._send(body, config, execution, photos)
            failure_phase = "api_envelope"
            _require(type(envelope) is dict and type(envelope.get("choices")) is list
                     and len(envelope["choices"]) == 1, "MODEL_OUTPUT_INVALID")
            choice = envelope["choices"][0]
            _require(type(choice) is dict, "MODEL_OUTPUT_INVALID")
            failure_phase = "finish_reason"
            if choice.get("finish_reason") == "length":
                raise ProviderError("RESPONSE_TRUNCATED")
            _require(choice.get("finish_reason") == "stop", "MODEL_OUTPUT_INVALID")
            failure_phase = "assistant_message"
            message = choice.get("message")
            _require(type(message) is dict and message.get("role") == "assistant"
                     and type(message.get("content")) is str and not message.get("tool_calls")
                     and not message.get("refusal"), "MODEL_OUTPUT_INVALID")
            failure_phase = "assistant_content_json"
            candidate = _strict_json(message["content"])
            failure_phase = "candidate_contract"
            request = execution._context.request
            with collect_candidate_diagnostic(photo_ids=tuple(p.photo_id for p in request.photos),
                    schema_version=request.schema_version) as diagnostic:
                candidate = self._prepare_candidate(candidate, execution._context)
                self._check_candidate_contract(candidate)
                with execution._lock, photos._lock:
                    self._check_execution(execution, photos)
                    failure_phase = "candidate_graph"
                    response = self._validate_output(candidate, execution._context)
                    self._check_execution(execution, photos)
                    # Publication and cancellation/revocation serialize on the same lock.
                    execution._state = "finished"
                    return ExecutionResult(response=response, config_version=execution.confirmation.config_version,
                                           remote_api_called=execution._remote_api_called,
                                           provenance=execution._context.provenance.model_copy())
        except httpx.TimeoutException as error:
            code = "PROVIDER_TIMEOUT"
            for kind, phase in ((httpx.ConnectTimeout, "timeout_connect"), (httpx.WriteTimeout, "timeout_write"),
                                (httpx.ReadTimeout, "timeout_read"), (httpx.PoolTimeout, "timeout_pool")):
                if isinstance(error, kind):
                    timeout_phase = phase
                    break
            if timeout_phase is None:
                timeout_phase = "timeout_transport"
        except ProviderError as error:
            code = str(error)
            if code == "PROVIDER_TIMEOUT":
                timeout_phase = error.failure_phase
            else:
                provider_phase, http_status = error.failure_phase, error.http_status
        except httpx.RequestError as error:
            code = "MODEL_OUTPUT_INVALID" if "envelope" in locals() else "PROVIDER_ERROR"
            if failure_phase == "http_response_json":
                if isinstance(error, httpx.ConnectError):
                    provider_phase = "http_connect"
                elif isinstance(error, httpx.ReadError):
                    provider_phase = "http_read"
                else:
                    provider_phase = "http_transport"
        except Exception:
            code = "MODEL_OUTPUT_INVALID" if "envelope" in locals() else "PROVIDER_ERROR"
        finally:
            with execution._lock:
                if code is not None:
                    code = self._lifecycle_error(execution) or code
                execution._state = "finished"
            if acquired:
                self._capacity.release()
            # No payloads/response/exception are retained in the result or execution.
            body = response = envelope = candidate = message = choice = photos = None
        show_provider_detail = code == "PROVIDER_ERROR" and self._diagnose_provider_failure
        if show_provider_detail and provider_phase is None:
            provider_phase = {"http_response_json": "http_exchange", "preflight": "local_prepare"}.get(
                failure_phase, failure_phase)
        if self._diagnose_provider_failure and code == "PROVIDER_TIMEOUT":
            failure_phase = timeout_phase or {
                "http_response_json": "timeout_exchange_deadline",
                "candidate_graph": "timeout_validation_deadline",
            }.get(failure_phase, "timeout_candidate_deadline")
        elif show_provider_detail:
            failure_phase = provider_phase
        elif code not in {"MODEL_OUTPUT_INVALID", "RESPONSE_TRUNCATED"}:
            failure_phase = None
        return ExecutionResult(error_code=code, config_version=execution.confirmation.config_version,
                               remote_api_called=execution._remote_api_called,
                               provenance=execution._context.provenance.model_copy(),
                               failure_phase=failure_phase,
                               contract_diagnostic=diagnostic.detail if diagnostic is not None
                               and code == "MODEL_OUTPUT_INVALID"
                               and failure_phase in {"candidate_contract", "candidate_graph"} else None,
                               http_status=http_status if show_provider_detail else None)


class OfflineVisionAdapter(_VisionAdapter):
    """General analysis still has no real transport or allow_remote switch."""

    def __init__(self, config, *, transport=None, clock=monotonic):
        _require(type(config) is ProviderConfig, "MODEL_NOT_CONFIGURED")
        _require(type(transport) is httpx.MockTransport, "OFFLINE_TRANSPORT_REQUIRED")
        super().__init__(config, transport=transport, clock=clock)
