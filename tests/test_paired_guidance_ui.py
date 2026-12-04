"""Real Tk guidance navigation with synthetic photos and a fake provider."""

import pytest

from meijian_v2.structured_report import StructuredReportError
from test_evidence_viewer import tk_runtime
from test_paired_report_ui import window, offline, prepare, send, finish, api as ui_api
from test_paired_report_session import paired_candidate, paired_wire_candidate
from test_paired_evidence_ui import select
from test_vision_provider import envelope


def ready(window, monkeypatch, tmp_path, data=None):
    _, calls, _ = prepare(window, monkeypatch, tmp_path,
        handler=None if data is None else lambda req: envelope(paired_wire_candidate(data)))
    send(window)
    finish(window)
    return calls


def test_all_goals_and_alternative_angles_are_visible_without_model_jargon(window, monkeypatch, tmp_path):
    calls = ready(window, monkeypatch, tmp_path)
    text = window.outputs['B04'].get('1.0', 'end-1c')
    assert '双侧比较' in text and '斜侧面' in text and '近90°侧面' in text
    assert text.count('目标能力：') == 6
    assert '未定位单张' in text and '模型能力记录' in text
    assert '不能保证' in text and '本次未提供具体视角' not in text
    assert '恰好两张' in window.summary.get('1.0', 'end-1c')
    assert '重新准备' in window.summary.get('1.0', 'end-1c')
    assert 'meijian.paired.guidance.v1' in window.details.get('1.0', 'end-1c')
    assert len(calls) == 1


def test_quality_guidance_is_scoped_to_photo_and_not_claimed_as_local_detection(window, monkeypatch, tmp_path):
    data = paired_candidate()
    data['photos'][1]['region_checks']['B04']['reason_codes'] = ['quality_limited']
    calls = ready(window, monkeypatch, tmp_path, data)
    text = window.outputs['B04'].get('1.0', 'end-1c')
    assert '拟改善对象 P02' in text and '具体原因未确认' in text
    assert '模型候选记录' in text and '这些是检查建议' in text
    assert '已检测到模糊' not in text and len(calls) == 1


def test_direction_check_is_not_presented_as_an_executable_capture_fix(window, monkeypatch, tmp_path):
    data = paired_candidate()
    for capability in data['photos'][0]['region_checks']['B04']['supported_features']:
        capability['features'].append('asymmetry')
    calls = ready(window, monkeypatch, tmp_path, data)
    text = window.outputs['B04'].get('1.0', 'end-1c')
    assert '方向核对' in text and '方向仍为 unknown' in text
    assert '不能建立方向认证' in text and len(calls) == 1


def test_incomplete_candidate_does_not_get_capture_instructions(window, monkeypatch, tmp_path):
    data = paired_candidate()
    data['regions']['B07']['assessment'] = 'partial'
    calls = ready(window, monkeypatch, tmp_path, data)
    text = window.outputs['B07'].get('1.0', 'end-1c')
    assert '候选评估未完成' in text and '未据此要求补拍' in text
    assert '拍摄指导' not in text and '怎么做：' not in text and len(calls) == 1


def test_selecting_observations_and_returning_keeps_all_region_guidance(window, monkeypatch, tmp_path):
    calls = ready(window, monkeypatch, tmp_path)
    before = window.outputs['B04'].get('1.0', 'end-1c')
    select(window, 'B04', 'O_B04')
    assert window.outputs['B04'].get('1.0', 'end-1c').count('目标能力：') == 6
    window.reveal()
    assert window.outputs['B04'].get('1.0', 'end-1c') == before
    assert len(calls) == 1


@pytest.mark.parametrize('action', ['render', 'select', 'reveal'])
def test_guidance_projection_failure_hides_previous_report_without_retry(window, monkeypatch, tmp_path, action):
    calls = ready(window, monkeypatch, tmp_path)
    if action == 'select':
        tree = window.observation_lists['B04']
        window._notebook.select(tree.master)
        window.root.update()
    def fail(*args):
        raise StructuredReportError()
    monkeypatch.setattr(window._session, 'project_guidance', fail, raising=False)
    if action == 'render':
        window._render(True)
    elif action == 'select':
        tree.selection_set('O_B04')
        tree.event_generate('<<TreeviewSelect>>')
        window.root.update()
    else:
        window.reveal()
    assert window._report_view is None
    assert all(out.get('1.0', 'end-1c') == '' for out in window.outputs.values())
    assert window.summary.get('1.0', 'end-1c') == '' and len(calls) == 1
    assert 'STRUCTURED_REPORT_DISPLAY_FAILED' in window.status.cget('text')


@pytest.mark.parametrize('action', ['declaration', 'change_photo', 'clear', 'close'])
def test_invalidation_clears_guidance_and_old_session_cannot_restore_it(window, monkeypatch, tmp_path, action):
    calls = ready(window, monkeypatch, tmp_path)
    session, result = window._session, window._result
    assert '目标能力：' in window.outputs['B04'].get('1.0', 'end-1c')
    if action == 'declaration':
        window.mirrors[0].set('not_mirrored')
    elif action == 'change_photo':
        monkeypatch.setattr(ui_api().filedialog, 'askopenfilename', lambda **kw: str(tmp_path / 'PRIVATE-PROFILE.png'))
        window.select_photo(1)
    else:
        getattr(window, action)()
    assert window._session is None and window._report_view is None
    if action != 'close':
        assert all(out.get('1.0', 'end-1c') == '' for out in window.outputs.values())
    with pytest.raises(StructuredReportError):
        session.project_guidance(result)
    assert len(calls) == 1
