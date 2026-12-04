"""Loopback Web transport over the existing single-use v28 session."""

from dataclasses import asdict
from io import BytesIO
from threading import BoundedSemaphore, Thread
from secrets import token_urlsafe

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict

from . import local_mock_api as memory
from .paired_report_session import _GuiPairedReportSession
from .vision_contract import Declarations, View, Mirror
from .vision_provider import load_local_config, ProviderError
from .structured_report import StructuredReportError
from .advice_context import ContextInput
from . import advice_report as advice
from .advice_report import ReportInput, build_report, fingerprint

router = APIRouter(prefix='/api/v1/live')
_send_slot = BoundedSemaphore(1)


class Preparation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    declarations: Declarations
    views: tuple[View, View]
    mirrors: tuple[Mirror, Mirror]


@router.post('/sessions')
def create(request: Request):
    result = memory.create(request)
    with memory._lock:
        memory._sessions[result['id']]['mode'] = 'live'
    return dict(result, mode='live')


@router.put('/sessions/{session_id}/photos/{slot}')
async def upload(session_id: str, slot: int, request: Request):
    with memory._lock:
        value = memory.session(request, session_id)
        if value.get('demo'):
            memory.fail(403, 'DEMO_READ_ONLY')
        if value.get('state') in {'running', 'uploading'}:
            memory.fail(409, 'EXECUTION_RUNNING')
        from .report_qa import release
        release(value)
        value.pop('advice_context', None)
        value.pop('advice_source', None)
        value.pop('advice_report_binding', None)
        core = value.pop('core', None)
        if core:
            core.close()
        value['state'] = 'uploading'
    try:
        return await memory.upload(session_id, slot, request)
    finally:
        with memory._lock:
            if memory._sessions.get(session_id) is value:
                value['state'] = 'draft'
                value.update(challenge=None, report=None)


@router.post('/sessions/{session_id}/prepare')
def prepare(session_id: str, body: Preparation, request: Request):
    with memory._lock:
        value = memory.session(request, session_id)
        if value.get('demo'):
            memory.fail(403, 'DEMO_READ_ONLY')
        if value.get('state') in {'running', 'uploading'}:
            memory.fail(409, 'EXECUTION_RUNNING')
        if len(value['photos']) != 2:
            memory.fail(409, 'TWO_PHOTOS_REQUIRED')
        if any(v is not value and v.get('core') for v in memory._sessions.values()):
            memory.fail(429, 'LIVE_SESSION_BUSY')
        from .report_qa import release
        release(value)
        value.pop('advice_context', None)
        value.pop('advice_source', None)
        value.pop('advice_report_binding', None)
        previous = value.pop('core', None)
        if previous:
            previous.close()
        value.update(report=None, state='draft', challenge=None)
        try:
            config = load_local_config()
            core = _GuiPairedReportSession(None, raw_images=[value['photos'][i] for i in (0, 1)],
                declarations=body.declarations, views=body.views, mirrors=body.mirrors,
                config=config, inner_c=True)
        except ProviderError as error:
            code = 'MODEL_NOT_CONFIGURED' if str(error) == 'MODEL_NOT_CONFIGURED' else 'LIVE_PREPARATION_FAILED'
            memory.fail(422, code)
        except Exception:
            memory.fail(422, 'LIVE_PREPARATION_FAILED')
        value.update(core=core, state='ready', challenge=core.challenge)
        # Only the public disclosure fields leave the process; no config object or key.
        confirmation = core.confirmation
        return dict(revision=value['revision'], challenge=core.challenge, model=confirmation.model_id,
            endpoint=confirmation.endpoint, protocol=confirmation.protocol, photo_count=2,
            purpose=confirmation.purpose, max_output_tokens=core.max_output_tokens,
            timeout_seconds=core.timeout_seconds, request_bytes=core.request_bytes,
            fee_notice='一次真实发送，失败也可能收费；第三方可能留存、训练或转交照片。')


def _run(session_id, value, core, challenge):
    try:
        result = core.execute_once(challenge)
        projected = asdict(core.project(result))
        guidance = asdict(core.project_guidance(result))
        output = dict(report=projected, guidance=guidance, provenance=result.provenance.model_dump(mode='json'),
                      source='live', failure_phase=result.failure_phase,
                      http_status=result.http_status,
                      diagnostic=asdict(result.contract_diagnostic) if result.contract_diagnostic else None)
        with memory._lock:
            if memory._sessions.get(session_id) is value:
                value.update(report=output, actual_result=result,
                             state='failed' if result.error_code else 'succeeded')
    except Exception:
        with memory._lock:
            if memory._sessions.get(session_id) is value:
                value.update(state='failed', error='LIVE_RESULT_UNAVAILABLE')
    finally:
        _send_slot.release()


@router.post('/sessions/{session_id}/execute')
def execute(session_id: str, body: memory.Confirmation, request: Request):
    with memory._lock:
        value = memory.session(request, session_id)
        if value.get('demo'):
            memory.fail(403, 'DEMO_READ_ONLY')
        if not body.confirmed:
            memory.fail(403, 'REMOTE_NOT_AUTHORIZED')
        if body.revision != value['revision'] or body.challenge != value['challenge']:
            memory.fail(409, 'STALE_CONFIRMATION')
        if value.get('state') not in {'ready', 'running', 'succeeded', 'failed'}:
            memory.fail(409, 'EXECUTION_NOT_READY')
        if value.get('state') == 'ready':
            if not _send_slot.acquire(blocking=False):
                memory.fail(429, 'LIVE_EXECUTION_BUSY')
            from .report_qa import release
            release(value)
            value.pop('advice_context', None)
            value.pop('advice_source', None)
            value.pop('advice_report_binding', None)
            value['state'] = 'running'
            Thread(target=_run, args=(session_id, value, value['core'], body.challenge), daemon=True).start()
        return dict(status=value.get('state', 'draft'))


@router.get('/sessions/{session_id}/status')
def status(session_id: str, request: Request):
    with memory._lock:
        value = memory.session(request, session_id)
        return dict(status=value.get('state', 'draft'), error=value.get('error'))


@router.get('/sessions/{session_id}/report')
def report(session_id: str, request: Request):
    return memory.report(session_id, request)


@router.get('/sessions/{session_id}/evidence')
def evidence(session_id: str, region_code: str, observation_id: str, photo_id: str, request: Request):
    with memory._lock:
        value = memory.session(request, session_id)
        if value.get('state') != 'succeeded':
            memory.fail(409, 'REPORT_NOT_READY')
        try:
            with value['core'].evidence_image(value['actual_result'], region_code=region_code,
                     observation_id=observation_id, photo_id=photo_id) as image:
                output = BytesIO()
                image.save(output, format='PNG')
                return Response(output.getvalue(), media_type='image/png')
        except Exception:
            memory.fail(403, 'EVIDENCE_FORBIDDEN')


@router.get('/sessions/{session_id}/explanations')
def explanations(session_id: str, request: Request,
                 observation_id: str = Query(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.:-]+$'),
                 release_version: str | None = Query(default=None, max_length=64)):
    with memory._lock:
        value = memory.session(request, session_id)
        if value.get('state') != 'succeeded':
            memory.fail(409, 'REPORT_NOT_READY')
        try:
            return value['core'].project_explanation(value['actual_result'],
                observation_id=observation_id, release_version=release_version)
        except StructuredReportError:
            memory.fail(403, 'EXPLANATION_FORBIDDEN')


@router.delete('/sessions/{session_id}')
def close(session_id: str, request: Request):
    return memory.close(session_id, request)


def _advice_current(value):
    from .advice_context import TARGET, bound_context
    if value.get('state') != 'succeeded':
        memory.fail(409, 'REPORT_NOT_READY')
    try:
        projected = value['core'].project(value['actual_result'])
    except Exception:
        value.pop('advice_context', None)
        value.pop('advice_source', None)
        memory.fail(403, 'ADVICE_SOURCE_FORBIDDEN')
    if projected.error_code or projected.status not in {'completed', 'partial'} or not any(
        (o.region_code, o.subregion, o.feature, o.appearance) == TARGET
        for region in projected.regions for o in region.observations):
        memory.fail(409, 'ADVICE_OBSERVATION_UNAVAILABLE')
    return bound_context(value, projected)


@router.get('/sessions/{session_id}/advice/questions')
def advice_questions(session_id: str, request: Request):
    from .advice_context import questions
    with memory._lock:
        return dict(questions(_advice_current(memory.session(request, session_id))),
                    knowledge_release=advice.ACTIVE_RELEASE)


@router.put('/sessions/{session_id}/advice/context')
def advice_context(session_id: str, body: 'ContextInput', request: Request):
    from .advice_context import replace_context
    with memory._lock:
        value = memory.session(request, session_id)
        current = _advice_current(value)
        if (body.source_request_id != current['source_request_id'] or
            body.source_report_token != current['source_report_token'] or
            body.question_version != current['question_version'] or
            body.consent_version != current['consent_version'] or
            body.expected_context_revision != current['context_revision']):
            memory.fail(409, 'STALE_ADVICE_CONTEXT')
        value['advice_context'] = replace_context(current, body)
        value.pop('advice_report_binding', None)
        return value['advice_context']


def _advice_report(value, body=None):
    current = _advice_current(value)
    previous = value.get('advice_report_binding')
    if body is None:
        if previous is None:
            memory.fail(409, 'ADVICE_REPORT_NOT_READY')
        if previous['active_release'] != advice.ACTIVE_RELEASE:
            value.pop('advice_report_binding', None)
            memory.fail(409, 'ADVICE_REPORT_STALE')
        supplied = previous['request']
    else:
        supplied = body.model_dump()
    if any(supplied[k] != current[k] for k in (
        'source_request_id', 'source_report_token', 'question_version', 'consent_version',
        'context_id', 'context_revision')):
        value.pop('advice_report_binding', None)
        memory.fail(409, 'STALE_ADVICE_CONTEXT')
    output = build_report(value['core'].project(value['actual_result']), current, supplied['knowledge_release'],
                          allow_demo=value.get('demo') is True)
    digest = fingerprint(output)
    unchanged = (previous and previous['request'] == supplied and previous['digest'] == digest
                 and previous['active_release'] == advice.ACTIVE_RELEASE)
    if body is None and not unchanged:
        value.pop('advice_report_binding', None)
        memory.fail(409, 'ADVICE_REPORT_STALE')
    report_id = previous['id'] if unchanged else token_urlsafe(24)
    value['advice_report_binding'] = dict(request=supplied, digest=digest, id=report_id,
                                        active_release=advice.ACTIVE_RELEASE)
    return dict(output, advice_report_id=report_id)


@router.post('/sessions/{session_id}/advice/report')
def create_advice_report(session_id: str, body: ReportInput, request: Request):
    with memory._lock:
        return _advice_report(memory.session(request, session_id), body)


@router.get('/sessions/{session_id}/advice/report')
def read_advice_report(session_id: str, request: Request):
    with memory._lock:
        return _advice_report(memory.session(request, session_id))

@router.get('/sessions/{session_id}/qa/context')
def qa_context(session_id: str, request: Request):
    from . import report_qa
    with memory._lock:
        return report_qa.context(memory.session(request,session_id),_advice_report)


@router.delete('/sessions/{session_id}/qa/context')
def qa_clear(session_id: str, request: Request):
    from . import report_qa
    with memory._lock:
        return report_qa.context(memory.session(request,session_id),_advice_report,clear=True)


@router.post('/sessions/{session_id}/qa/turns')
async def qa_turn(session_id: str, request: Request):
    import json
    from pydantic import ValidationError
    from . import report_qa
    with memory._lock:
        memory.session(request,session_id)
    raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>8192:
            memory.fail(413,'QA_REQUEST_TOO_LARGE')
        raw.extend(chunk)
    try:
        body=report_qa.TurnInput.model_validate(json.loads(raw))
    except (ValueError,TypeError,ValidationError,UnicodeError):
        memory.fail(422,'QA_REQUEST_INVALID')
    finally:
        raw.clear()
    with memory._lock:
        return report_qa.turn(memory.session(request,session_id),body,_advice_report)
