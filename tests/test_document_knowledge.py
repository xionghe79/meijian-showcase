from dataclasses import replace
import pytest
import hashlib
import json
from types import SimpleNamespace
from meijian_v2 import document_knowledge as dk
from meijian_v2.structured_report import ReportEvidence, ReportObservation


@pytest.fixture(autouse=True)
def synthetic_package(tmp_path, monkeypatch):
    source = b'synthetic source - no private document'
    (tmp_path / 'source.docx').write_bytes(source)
    entry = dict(id='SYNTHETIC', match=dict(region_code='FOREHEAD', subregion='forehead_transverse_skin_line',
        feature='crease', appearance='visible', reference=None), views=['front'], topic='合成条目',
        meaning='合成解释', factors='合成一般因素', improvement='合成咨询方向', locators=['合成表第2行'])
    package = dict(version='synthetic-v1', schema='meijian.vision.v28', scope='local_general_education',
        permission='user_authorized_local_only', review='ai_editorial_checked', source_title='synthetic',
        source_sha256=hashlib.sha256(source).hexdigest(), entries=[entry])
    raw = json.dumps(package).encode()
    (tmp_path / 'package.json').write_bytes(raw)
    (tmp_path / 'activation.json').write_text(json.dumps(dict(enabled=True, package_sha256=hashlib.sha256(raw).hexdigest())))
    monkeypatch.setattr(dk, 'ROOT', tmp_path)
    return tmp_path


def observation():
    return ReportObservation('test', 'FOREHEAD', 'forehead_transverse_skin_line', 'unknown', 'crease', 'visible', None,
        (ReportEvidence('P01', 'front', 'forehead_transverse_skin_line'),), ('candidate_only',), '合成观察')


def test_local_package_matches_with_source_and_safe_guidance():
    result = dk.enrich({}, 'meijian.vision.v28', observation(), None)
    assert result['status'] == 'matched'
    assert result['general_guidance']['factors']
    assert result['general_guidance']['improvement']
    assert result['general_guidance']['source_sha256']
    assert len(result['knowledge']) == 2
    assert result['general_guidance']['personal_cause_confirmed'] is False


@pytest.mark.parametrize('changes', [dict(appearance='flat'), dict(feature='shadow'), dict(subregion='other'), dict(evidence=())])
def test_no_nearby_or_unsupported_match(changes):
    assert dk.enrich({}, 'meijian.vision.v28', replace(observation(), **changes), None)['status'] == 'unavailable'


def test_versions_and_missing_package_fail_closed(monkeypatch,tmp_path):
    assert dk.enrich({}, 'meijian.vision.v1', observation(), None)['status'] == 'unavailable'
    assert dk.enrich({}, 'meijian.vision.v28', observation(), 'wrong')['status'] == 'unavailable'
    monkeypatch.setattr(dk, 'ROOT', tmp_path / 'missing')
    assert dk.enrich({}, 'meijian.vision.v28', observation(), None)['status'] == 'unavailable'


@pytest.mark.parametrize('file', ['package.json','source.docx','activation.json'])
def test_changed_or_withdrawn_package_fails_closed(synthetic_package,file):
    (synthetic_package / file).write_text('{}')
    assert dk.enrich({}, 'meijian.vision.v28', observation(), None)['status'] == 'unavailable'


def test_profile_evidence_does_not_match_front_only():
    item = replace(observation(), evidence=(ReportEvidence('P02','left_profile','forehead_transverse_skin_line'),))
    assert dk.enrich({}, 'meijian.vision.v28', item, None)['reason'] == 'evidence_unavailable'


def test_retrieve_keeps_report_binding_and_does_not_use_demo():
    from meijian_v2.knowledge_retrieval import _retrieve
    item = observation()
    region = SimpleNamespace(code=item.region_code, conclusion='candidate_observed', assessment='partial',
        observations=[item], limitations=['assessment_incomplete'])
    report = SimpleNamespace(status='partial', error_code=None, regions=[region],request_id='synthetic-report',notice='合成提示')
    result = _retrieve(report, 'meijian.vision.v28', 'test')
    assert result['status'] == 'matched'
    assert result['request_id'] == 'synthetic-report'
    assert result['plain_language']['binding']['limitations'] == ['assessment_incomplete']
    assert result['plain_language']['binding']['evidence'][0]['photo_id'] == 'P01'
    region.assessment = 'unassessable'
    from meijian_v2.structured_report import StructuredReportError
    with pytest.raises(StructuredReportError):
        _retrieve(report, 'meijian.vision.v28', 'test')
