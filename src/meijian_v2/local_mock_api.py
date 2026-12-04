"""Bounded local-only transport experiment. Never imports a provider or config."""

from io import BytesIO
from secrets import compare_digest, token_urlsafe
from threading import BoundedSemaphore, RLock
from time import monotonic

from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, constr

from .strict_report import INNER_C_REGION_LABELS

router = APIRouter(prefix='/api/v1/mock')
_sessions = {}
_lock = RLock()
_upload_slot = BoundedSemaphore(1)
_origins = {'http://127.0.0.1:5173', 'http://127.0.0.1:8770',
            'http://127.0.0.1:5273', 'http://127.0.0.1:8870'}
MAX_BYTES = 8 * 1024 * 1024


def fail(status, code):
    raise HTTPException(status, code)


def guard(request):
    if request.headers.get('host') not in {'127.0.0.1:8770', '127.0.0.1:5173',
                                         '127.0.0.1:8870', '127.0.0.1:5273'}:
        fail(403, 'LOCAL_HOST_REQUIRED')
    if request.headers.get('origin') and request.headers['origin'] not in _origins:
        fail(403, 'LOCAL_ORIGIN_REQUIRED')
    if request.headers.get('sec-fetch-site') == 'cross-site':
        fail(403, 'LOCAL_ORIGIN_REQUIRED')


def session(request, session_id):
    guard(request)
    now = monotonic()
    for key, value in list(_sessions.items()):
        if now - value['touched'] > 900:
            if value.get('core'):
                value['core'].close()
            del _sessions[key]
    value = _sessions.get(session_id)
    if value is None:
        fail(404, 'SESSION_NOT_FOUND')
    expected_mode = 'live' if request.url.path.startswith('/api/v1/live/') else 'mock'
    if value.get('mode', 'mock') != expected_mode:
        fail(403, 'SESSION_MODE_MISMATCH')
    if not compare_digest(request.headers.get('authorization', ''), 'Bearer ' + value['token']):
        fail(403, 'SESSION_FORBIDDEN')
    value['touched'] = now
    return value


@router.post('/sessions')
def create(request: Request):
    guard(request)
    with _lock:
        now = monotonic()
        for key, value in list(_sessions.items()):
            if now - value['touched'] > 900:
                if value.get('core'):
                    value['core'].close()
                del _sessions[key]
        if len(_sessions) >= 4:
            fail(429, 'LOCAL_SESSION_LIMIT')
        session_id, token = token_urlsafe(24), token_urlsafe(32)
        _sessions[session_id] = dict(token=token, touched=now, photos={}, revision=0,
                                     challenge=None, report=None, execution_count=0)
    return dict(id=session_id, token=token, mode='mock', remote_api_called=False)


@router.put('/sessions/{session_id}/photos/{slot}')
async def upload(session_id: str, slot: int, request: Request):
    guard(request)
    if not _upload_slot.acquire(blocking=False):
        fail(429, 'UPLOAD_BUSY')
    try:
        return await _upload(session_id, slot, request)
    finally:
        _upload_slot.release()


async def _upload(session_id, slot, request):
    with _lock:
        value = session(request, session_id)
        revision = value['revision']
    if slot not in (0, 1):
        fail(422, 'INVALID_PHOTO_SLOT')
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_BYTES:
            fail(413, 'PHOTO_TOO_LARGE')
        raw.extend(chunk)
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format not in ('JPEG', 'PNG') or image.width * image.height > 12_000_000:
                fail(422, 'PHOTO_FORMAT_OR_PIXEL_LIMIT')
            image.verify()
    except HTTPException:
        raise
    except Exception:
        fail(422, 'PHOTO_INVALID')
    with _lock:
        value = session(request, session_id)
        if value['revision'] != revision:
            fail(409, 'STALE_REVISION')
        value['photos'][slot] = bytes(raw)
        value['revision'] += 1
        value['challenge'] = None
        value['report'] = None
        return dict(photo_id=f'P0{slot + 1}', revision=value['revision'])


@router.post('/sessions/{session_id}/prepare')
def prepare(session_id: str, request: Request):
    with _lock:
        value = session(request, session_id)
        if len(value['photos']) != 2:
            fail(409, 'TWO_PHOTOS_REQUIRED')
        value['challenge'] = token_urlsafe(24)
        value['report'] = None
        return dict(revision=value['revision'], challenge=value['challenge'],
                    purpose='本机内存 Mock 流程验证', service='本机 Mock', photo_count=2,
                    fee='0', remote_api_called=False)


class Confirmation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: StrictInt
    challenge: constr(strict=True, min_length=1, max_length=100)
    confirmed: StrictBool


@router.post('/sessions/{session_id}/execute')
def execute(session_id: str, body: Confirmation, request: Request):
    with _lock:
        value = session(request, session_id)
        if not body.confirmed:
            fail(403, 'MOCK_CONSENT_REQUIRED')
        if body.revision != value['revision'] or body.challenge != value['challenge']:
            fail(409, 'STALE_CONFIRMATION')
        if value['report'] is None:
            value['execution_count'] += 1
            statuses = ('observed', 'observed', 'partial', 'empty', 'observed', 'unknown')
            value['report'] = dict(source='mock', remote_api_called=False,
                execution_count=value['execution_count'], regions=[dict(code=code, title=title,
                status=statuses[index % 6], photo=index % 2) for index, (code, title)
                in enumerate(INNER_C_REGION_LABELS.items())])
        return dict(status='succeeded', revision=value['revision'], execution_count=value['execution_count'])


@router.get('/sessions/{session_id}/report')
def report(session_id: str, request: Request):
    with _lock:
        value = session(request, session_id)
        if value['report'] is None:
            fail(409, 'REPORT_NOT_READY')
        return value['report']


@router.delete('/sessions/{session_id}')
def close(session_id: str, request: Request):
    with _lock:
        value = session(request, session_id)
        if value.get('core'):
            value['core'].close()
        del _sessions[session_id]
    return dict(status='closed')
