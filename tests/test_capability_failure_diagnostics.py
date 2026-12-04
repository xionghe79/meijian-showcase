from copy import deepcopy
from dataclasses import asdict

import pytest

from meijian_v2.candidate_diagnostics import capture_paired_photo_failure, collect_candidate_diagnostic
from test_inner_c_paired_report import inner_c_candidate
from test_paired_report_session import pictures, prepare
from test_vision_provider import envelope


@pytest.mark.parametrize('view,features', [('left_profile', ['transition']), ('left_oblique', ['contour']),
                                        ('right_oblique', ['transition', 'contour'])])
def test_v28_capability_failure_shows_actual_fields(pictures, monkeypatch, view, features):
    # Exercise the diagnostic gate directly; normal v28 preparation can withdraw
    # these unreferenced claims before the gate is reached.
    from meijian_v2.paired_report_session import _PairedStructuredAdapter
    monkeypatch.setattr(_PairedStructuredAdapter, '_prepare_candidate', lambda self, data, context: data)
    data = inner_c_candidate()
    photo = data['photos'][1]
    photo['observed_view'] = view
    photo['region_checks']['INNER_C'] = deepcopy(data['photos'][0]['region_checks']['INNER_C'])
    photo['region_checks']['INNER_C']['supported_features'][0]['features'] = features
    session, calls, _ = prepare(pictures, monkeypatch, inner_c=True, handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        context = result.contract_diagnostic.region_check_context
        assert context.rule == 'photo_capability_view_or_feature'
        assert context.observed_view == view
        assert context.supported_features == tuple(features)
        text = session.project(result).full_text
        assert '候选观察视角：' + view in text
        assert '候选支持属性：' + ', '.join(features) in text
        assert asdict(context)['observed_view'] == view
        assert len(calls) == 1
    finally:
        session.close()


def test_capability_fields_are_bounded_whitelisted_and_first_failure_only():
    with collect_candidate_diagnostic(photo_ids=('P01', 'P02'), schema_version='meijian.vision.v28') as state:
        capture_paired_photo_failure('photo_capability_view_or_feature', photo_id='P02', region_code='INNER_C',
                                    observed_view='PRIVATE_VIEW', supported_features=['transition', 'PRIVATE_FEATURE'])
        capture_paired_photo_failure('photo_capability_view_or_feature', photo_id='P01', region_code='INNER_C',
                                    observed_view='front', supported_features=['contour'])
    context = state.detail.region_check_context
    assert context.photo_id == 'P02'
    assert context.observed_view is None and context.supported_features is None
    assert 'PRIVATE' not in repr(state)
