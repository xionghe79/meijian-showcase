"""Narrow, single-use remote session. Its only image input is the local generator."""

from dataclasses import replace
import secrets
from threading import RLock
from time import monotonic
import weakref

import httpx

from .media import load_photos
from .probe import _GeometryProbeAdapter, _make_report, _probe_request, synthetic_image
from .vision_provider import (
    AUTHORIZATION_TTL_SECONDS, ProviderError, _photo_digest, _require,
)


class _SyntheticProbeAdapter(_GeometryProbeAdapter):
    _remote = True

    def __init__(self, config, photos, *, clock):
        super().__init__(config, clock=clock)
        self._photos_ref = weakref.ref(photos)
        self._synthetic_digest = _photo_digest(photos)

    def _check_binding(self, photos, context):
        _require(photos is self._photos_ref() and photos.is_open and len(photos.photos) == 1
                 and _photo_digest(photos) == self._synthetic_digest, "PHOTO_SET_INVALID")
        super()._check_binding(photos, context)

    def confirmation(self, photos, context):
        return replace(super().confirmation(photos, context),
            fee_notice="one synthetic PNG / at most one request; unknown cost, failures may be billed")

    def _new_transport(self, tls):
        return httpx.HTTPTransport(verify=tls, trust_env=False, retries=0,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=0))

    def __repr__(self):
        return "SyntheticProbeAdapter(<restricted>)"


class RemoteProbeSession:
    """One generated image + one fresh confirmation + at most one execution.

    Does not accept a photograph, photo set, payload, endpoint override or a
    transport. The CLI alone collects the explicit confirmation in a visible TTY.
    """

    def __init__(self, config, *, clock=monotonic):
        self._lock = RLock()
        self._clock = clock
        self._confirmed = False
        self._used = False
        self._closed = False
        self._execution = None
        self._photos = load_photos([synthetic_image()])
        try:
            self._adapter = _SyntheticProbeAdapter(config, self._photos, clock=clock)
            self._context = self._adapter.create_context(self._photos, _probe_request())
            self._preview = _make_report(self._adapter, self._photos, self._context,
                mode="remote_pending", config_source="explicit_backend_config")
            self._phrase = "CONFIRM " + secrets.token_hex(8)
            self._deadline = clock() + AUTHORIZATION_TTL_SECONDS
        except Exception:
            self._photos.close()
            raise

    @property
    def preview(self):
        return self._preview

    @property
    def confirmation_phrase(self):
        return self._phrase

    def confirm(self, reply):
        with self._lock:
            _require(not self._confirmed, "AUTHORIZATION_ALREADY_ISSUED")
            _require(not self._closed, "EXECUTION_CANCELLED")
            _require(self._clock() < self._deadline, "AUTHORIZATION_EXPIRED")
            _require(type(reply) is str and reply == self._phrase, "REMOTE_NOT_AUTHORIZED")
            _require(self._adapter.config.version == self._preview.config_version, "CONFIG_CHANGED")
            self._execution = self._adapter.authorize(self._photos, self._context,
                processing_approved=True, transfer_approved=True)
            self._confirmed = True

    def execute(self):
        with self._lock:
            _require(not self._used, "EXECUTION_USED")
            _require(self._confirmed, "REMOTE_NOT_AUTHORIZED")
            self._used = True
        try:
            result = self._adapter.execute(self._execution)
            return replace(self._preview, mode="remote",
                remote_api_calls=int(result.remote_api_called), error_code=result.error_code,
                probe_status=result.response.status if result.response else "request_failed")
        finally:
            self.close()

    def cancel(self):
        with self._lock:
            if self._execution is not None:
                self._execution.cancel()
            self.close()

    def close(self):
        with self._lock:
            if self._execution is not None and not self._used:
                self._execution.cancel()
            self._closed = True
            self._photos.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __repr__(self):
        return "RemoteProbeSession(<opaque>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("REMOTE_PROBE_NOT_SERIALIZABLE")
