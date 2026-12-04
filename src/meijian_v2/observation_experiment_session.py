"""Private local-GUI session. Never deserialize this boundary from external data.

The trusted window owns user-event handling; an exact random phrase binds one
attempt. This does not authenticate a human against arbitrary local Python code.
"""

from io import BytesIO
from pathlib import Path
import secrets
from threading import RLock
from time import monotonic

import httpx
from PIL import Image

from .face_observation_remote import (
    PILOT_REGIONS, RemoteObservationResult, _ObservationRemoteAdapter,
    _ObservationRemoteSession,
)
from .face_pilot import load_selected_photo
from .observation_preview import project_observation_preview
from .vision_contract import AnalysisRequest, Declarations
from .vision_provider import AUTHORIZATION_TTL_SECONDS, ProviderConfig, ProviderError, _VisionAdapter, _require


class _GuiObservationSession:
    """One explicitly chosen file, one disclosure, one non-reusable execution."""

    def __init__(self, selected_path, *, declarations, view, mirror, config, clock=monotonic):
        self._lock, self._clock = RLock(), clock
        self._closed = self._used = False
        self._session = self._thumbnail = None
        self._hidden_text = ()
        _require(type(declarations) is Declarations, "REMOTE_NOT_AUTHORIZED")
        checked = Declarations.model_validate(declarations)
        _require(checked.processing_consent and checked.transfer_consent and checked.adult_confirmed
                 and checked.same_person_same_session and checked.photo_source in {"self", "authorized_subject"},
                 "REMOTE_NOT_AUTHORIZED")
        _require(type(config) is ProviderConfig and config.model_id == "DeepSeek-V4.1-Flash", "MODEL_CONFIG_INVALID")
        request = AnalysisRequest(schema_version="meijian.vision.v1", requested_regions=list(PILOT_REGIONS),
            photos=[dict(photo_id="P01", declared_view=view, declared_mirror=mirror)], declarations=checked)
        photos = load_selected_photo(selected_path)
        try:
            self._session = _ObservationRemoteSession(photos, config=config, request=request, clock=clock)
            self._confirmation = self._session._preview
            self.metadata = photos.photos[0].metadata
            # Same normalized pixels as the outgoing PNG, smaller display only.
            with BytesIO(photos.photos[0].read_bytes()) as data, Image.open(data) as image:
                image.thumbnail((900, 900))
                self._thumbnail = image.copy()
            self._hidden_text = (config.api_key.get_secret_value(), str(selected_path), Path(selected_path).name)
            self._challenge = "OBSERVATION CONFIRM " + secrets.token_hex(16)
            self._deadline = clock() + AUTHORIZATION_TTL_SECONDS
        except BaseException:
            self.close()
            photos.close()
            raise

    @property
    def confirmation(self):
        return self._confirmation

    @property
    def challenge(self):
        return self._challenge

    def preview_image(self):
        with self._lock:
            _require(not self._closed and self._thumbnail is not None, "EXECUTION_CANCELLED")
            return self._thumbnail.copy()

    def project(self, result, *, include_model_text=False):
        with self._lock:
            _require(not self._closed, "EXECUTION_CANCELLED")
            return project_observation_preview(result, include_model_text=include_model_text,
                                               hidden_text=self._hidden_text)

    def execute_once(self, typed_challenge):
        sender, claimed = self._session, False
        try:
            with self._lock:
                _require(not self._used, "EXECUTION_USED")
                _require(not self._closed, "EXECUTION_CANCELLED")
                # Consume even a rejected attempt; a new confirmation needs new preparation.
                self._used = True
                claimed = True
                _require(type(typed_challenge) is str and typed_challenge == self._challenge,
                         "REMOTE_NOT_AUTHORIZED")
                _require(self._clock() < self._deadline, "AUTHORIZATION_EXPIRED")
                sender = self._session
                with sender._lock, sender._photos._lock:
                    sender._check_preview()

                    class GuiObservationAdapter(_ObservationRemoteAdapter):
                        _remote = True

                        def _new_transport(self, tls):
                            return httpx.HTTPTransport(verify=tls, trust_env=False, retries=0,
                                limits=httpx.Limits(max_connections=1, max_keepalive_connections=0))

                    adapter = GuiObservationAdapter(sender._adapter.config, sender._photos, clock=self._clock)
                    adapter._bound_instructions = sender._instructions_snapshot
                    _require(adapter.confirmation(sender._photos, sender._context) == self._confirmation,
                             "REMOTE_NOT_AUTHORIZED")
                    sender._execution = _VisionAdapter.authorize(adapter, sender._photos, sender._context,
                        processing_approved=True, transfer_approved=True)
                    sender._adapter, sender._confirmed = adapter, True
            # Never hold the GUI-session lock across a network operation.
            return sender.execute()
        except ProviderError as error:
            code = str(error)
        except Exception:
            code = "PROVIDER_ERROR"
        if claimed and sender is not None:
            sender.close()
        execution = sender._execution if sender is not None else None
        return RemoteObservationResult(error_code=code,
            remote_api_called=execution._remote_api_called if execution is not None else False,
            provenance=sender._context.provenance.model_copy(deep=True) if sender is not None else None)

    def cancel(self):
        self.close()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._session is not None:
                self._session.close()
            if self._thumbnail is not None:
                self._thumbnail.close()
                self._thumbnail = None
            self._hidden_text = ()

    def __repr__(self):
        return "_GuiObservationSession(<restricted>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("OBSERVATION_SESSION_NOT_SERIALIZABLE")
