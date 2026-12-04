"""Core-01A: pure, unreviewed preview of existing backend observation results.

No authorization, execution, IO or strict evidence validation. Exact Python types
are an API boundary, not authentication of call history or protection from local
Python mutation. Never deserialize client data into these backend result types.
"""

from dataclasses import dataclass, field
import re

from .face_observation_pilot import (
    ObservationDraft, ObservationResult, PILOT_REGIONS, RegionObservation, _parse_draft,
)
from .face_observation_remote import RemoteObservationResult, _screen_text
from .vision_contract import Provenance
from .vision_provider import ERROR_CODES, _require

FAILURE_PHASES = frozenset({"preflight", "http_response_json", "api_envelope", "finish_reason",
    "assistant_message", "assistant_content_json", "candidate_contract", "candidate_graph"})
NOTICE = ("未审阅模型草稿；未通过严格照片证据校验，不是可信报告或医学结论。"
    "文字默认隐藏；主动查看时仅作屏幕净化，不证明语义安全或观察真实，须人工对照照片核对。"
    "无结果、不可见、无法评估或失败均不代表正常；additional_view 仅为模型意见，"
    "not_needed 不构成无需补拍的结论。")


class ObservationPreviewError(ValueError):
    def __init__(self):
        super().__init__("OBSERVATION_PREVIEW_INVALID")


@dataclass(frozen=True, slots=True)
class PreviewProvenance:
    requested_model: str | None = None
    resolved_model_revision: str | None = None
    prompt_version: str | None = None
    preprocess_version: str | None = None
    validator_version: str | None = None


@dataclass(frozen=True, slots=True)
class PreviewRegion:
    region_code: str
    status: str
    visibility: str | None = None
    additional_view: str | None = None
    text_status: str = "not_available"
    description: str | None = field(default=None, repr=False)
    uncertainty: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class ObservationPreview:
    status: str
    photo_id: str | None
    regions: tuple[PreviewRegion, ...]
    error_code: str | None
    failure_phase: str | None
    remote_api_called: bool
    provenance: PreviewProvenance
    trust: str = field(default="unreviewed_model_draft", init=False)
    evidence_status: str = field(default="not_strictly_validated", init=False)
    notice: str = field(default=NOTICE, init=False)


def _identifier(value):
    _require(type(value) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", value), "MODEL_OUTPUT_INVALID")


def _project(result, include_model_text, hidden_text):
    _require(type(result) in {ObservationResult, RemoteObservationResult}, "MODEL_OUTPUT_INVALID")
    _require(type(include_model_text) is bool and type(hidden_text) is tuple
             and all(type(s) is str for s in hidden_text), "MODEL_OUTPUT_INVALID")
    _require(type(result.remote_api_called) is bool, "MODEL_OUTPUT_INVALID")
    error = result.error_code
    _require(error is None or type(error) is str and error in ERROR_CODES, "MODEL_OUTPUT_INVALID")
    phase = result.failure_phase if type(result) is RemoteObservationResult else None
    _require(phase is None or type(phase) is str and phase in FAILURE_PHASES and error is not None,
             "MODEL_OUTPUT_INVALID")
    draft = result.draft
    _require(draft is None or error is None and type(draft) is ObservationDraft, "MODEL_OUTPUT_INVALID")
    source = result.provenance
    if source is not None:
        _require(type(source) is Provenance, "MODEL_OUTPUT_INVALID")
        source = Provenance.model_validate(source)
    provenance = PreviewProvenance(**source.model_dump()) if source is not None else PreviewProvenance()
    photo_id = None
    if draft is None:
        status = "failed" if error else "no_result"
        regions = tuple(PreviewRegion(code, "failed" if error else "not_returned") for code in PILOT_REGIONS)
    else:
        _identifier(draft.photo_id)
        _identifier(draft.prompt_version)
        _require(draft.trust == "unreviewed_model_draft" and type(draft.regions) is tuple
                 and len(draft.regions) == len(PILOT_REGIONS)
                 and all(type(r) is RegionObservation for r in draft.regions), "MODEL_OUTPUT_INVALID")
        # Reuse the bounded draft parser; duplicate/missing regions cannot be silently repaired.
        data = {r.region_code: dict(visibility=r.visibility, description=r.description,
            uncertainty=r.uncertainty, additional_view=r.additional_view) for r in draft.regions}
        checked = _parse_draft(data, draft.photo_id)
        _require(all(not r.description.strip() for r in checked.regions
                     if r.visibility in {"not_visible", "unable_to_assess"}), "MODEL_OUTPUT_INVALID")
        _require(source is None or source.prompt_version == draft.prompt_version, "MODEL_OUTPUT_INVALID")
        if source is None:
            provenance = PreviewProvenance(prompt_version=draft.prompt_version)
        photo_id, status = draft.photo_id, "draft_available"
        regions = tuple(PreviewRegion(r.region_code, "returned", r.visibility, r.additional_view,
            "screened_unreviewed" if include_model_text else "hidden",
            _screen_text(r.description, hidden_text) if include_model_text else None,
            _screen_text(r.uncertainty, hidden_text) if include_model_text else None) for r in checked.regions)
    return ObservationPreview(status, photo_id, regions, error, phase, result.remote_api_called, provenance)


def project_observation_preview(
    result: ObservationResult | RemoteObservationResult, *,
    include_model_text: bool = False, hidden_text: tuple[str, ...] = (),
) -> ObservationPreview:
    """Project an existing backend result without acquiring images, keys or approval.

    Text is withheld by default. Explicit display uses the existing conservative
    screen policy; callers may supply already-known sensitive strings for hiding,
    never read secrets for this projection. Screening is not semantic review.
    Missing historical provenance stays unknown; no current version is inferred.
    """
    try:
        return _project(result, include_model_text, hidden_text)
    except Exception:
        pass
    # Fixed error outside the handler: no vendor text or implicit exception chain.
    raise ObservationPreviewError()
