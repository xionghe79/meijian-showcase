import hashlib
import importlib
import json
from datetime import date

import pytest

TARGET = ('NASOLABIAL_FOLD', 'nasolabial_fold_segment', 'crease', 'visible')


def snapshot():
    value = {
        'package_format': 'meijian.advice-knowledge.v1', 'release_version': 'synthetic-v1',
        'entries': [{
            'knowledge_id': 'synthetic-only', 'revision': '1', 'target': list(TARGET),
            'purpose': 'general_factor_education', 'knowledge_type': 'general_factor',
            'claim_scope': 'general_only', 'text': 'Synthetic gate fixture; no medical claim.',
            'population': ['adult'], 'jurisdiction': ['CN'], 'required_conditions': ['frontal'],
            'exclusions': ['Synthetic fixture only; never activate in the project.'],
            'limitations': ['Does not establish personal causes.'],
            'source': {'source_id': 'SYNTHETIC', 'title': 'Synthetic source',
                       'url': 'https://example.org/synthetic', 'version': '1',
                       'locator': 'fixture paragraph 1', 'accessed_on': '2026-12-02',
                       'published_on': '2026-12-01', 'evidence_type': 'synthetic',
                       'conflicts_of_interest': 'synthetic fixture',
                       'snapshot_file': 'source.txt', 'snapshot_sha256': hashlib.sha256(b'Synthetic source').hexdigest(),
                       'supported_claim': 'Synthetic gate fixture; no medical claim.',
                       'permission_status': 'authorized_for_advice', 'permission_record': 'fixture-only'},
            'review': {'status': 'approved', 'reviewer_id': 'synthetic-professional',
                       'qualification_record': 'fixture-only', 'review_record': 'fixture-only',
                       'reviewed_on': '2026-12-02', 'review_due': '2027-01-01',
                       'purpose': 'general_factor_education', 'review_level': 'professional_content',
                       'content_sha256': 'pending'},
        }],
    }

    entry = value['entries'][0]
    content = {key: val for key, val in entry.items() if key != 'review'}
    entry['review']['content_sha256'] = hashlib.sha256(json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return value


def write_release(root, value):
    (root / 'source.txt').write_bytes(b'Synthetic source')
    raw = json.dumps(value).encode()
    (root / 'snapshot.json').write_bytes(raw)
    (root / 'activation.json').write_text(json.dumps({
        'package_format': 'meijian.advice-activation.v1', 'enabled': True,
        'release_version': 'synthetic-v1', 'snapshot_sha256': hashlib.sha256(raw).hexdigest(),
    }))


def load(root, **kw):
    mod = importlib.import_module('meijian_v2.advice_knowledge')
    return mod.load_advice_knowledge(root, purpose='general_factor_education', target=TARGET,
                                    population='adult', jurisdiction='CN', conditions={'frontal'},
                                    today=date(2026, 12, 2), **kw)


def test_synthetic_snapshot_passes_explicit_gates(tmp_path):
    write_release(tmp_path, snapshot())
    assert load(tmp_path)[0]['knowledge_id'] == 'synthetic-only'


@pytest.mark.parametrize('mutation', [
    lambda e: e['review'].update(status='pending'),
    lambda e: e['review'].update(qualification_record=''),
    lambda e: e['review'].update(review_due='2026-12-01'),
    lambda e: e['review'].update(purpose='local_product_term_explanation'),
    lambda e: e['source'].update(permission_status='publicly_readable'),
    lambda e: e['source'].update(permission_status='authorized_local_project_terms_only'),
    lambda e: e['source'].update(locator=''),
    lambda e: e.pop('source'),
    lambda e: e.update(target=['B04', 'nasal_base', 'crease', 'visible']),
    lambda e: e.update(population=['child']),
    lambda e: e.update(jurisdiction=['US']),
    lambda e: e.update(required_conditions=['profile']),
    lambda e: e.update(purpose='clinical_option_education'),
    lambda e: e.update(claim_scope='personal_diagnosis'),
    lambda e: e.update(knowledge_type='clinical_option'),
    lambda e: e.update(extra='unexpected'),
])
def test_rejects_unapproved_or_inapplicable_entries(tmp_path, mutation):
    value = snapshot()
    mutation(value['entries'][0])
    entry = value['entries'][0]
    content = {key: val for key, val in entry.items() if key != 'review'}
    entry['review']['content_sha256'] = hashlib.sha256(json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write_release(tmp_path, value)
    with pytest.raises(ValueError, match='^ADVICE_KNOWLEDGE_UNAVAILABLE$'):
        load(tmp_path)


def test_withdrawal_and_tampering_are_rechecked(tmp_path):
    write_release(tmp_path, snapshot())
    assert load(tmp_path)
    (tmp_path / 'snapshot.json').write_text('{}')
    with pytest.raises(ValueError, match='ADVICE_KNOWLEDGE_UNAVAILABLE'):
        load(tmp_path)
    write_release(tmp_path, snapshot())
    (tmp_path / 'activation.json').unlink()
    with pytest.raises(ValueError, match='ADVICE_KNOWLEDGE_UNAVAILABLE'):
        load(tmp_path)


def test_bounded_read_and_safe_error(tmp_path):
    (tmp_path / 'activation.json').write_text('PRIVATE' * 100000)
    with pytest.raises(ValueError, match='^ADVICE_KNOWLEDGE_UNAVAILABLE$') as error:
        load(tmp_path)
    assert error.value.__cause__ is None

@pytest.mark.parametrize('kind', ['basic_care', 'information_rule', 'consultation_preparation'])
def test_nonclinical_use_requires_own_content_review(tmp_path, kind):
    value = snapshot()
    entry = value['entries'][0]
    entry['purpose'] = 'nonclinical_personalization'
    entry['knowledge_type'] = kind
    entry['review']['purpose'] = 'nonclinical_personalization'
    content = {key: val for key, val in entry.items() if key != 'review'}
    entry['review']['content_sha256'] = hashlib.sha256(json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write_release(tmp_path, value)
    mod = importlib.import_module('meijian_v2.advice_knowledge')
    assert mod.load_advice_knowledge(tmp_path, purpose='nonclinical_personalization', target=TARGET,
                                    population='adult', jurisdiction='CN', conditions={'frontal'},
                                    today=date(2026, 12, 2))


def test_content_edit_invalidates_review_even_with_rehashed_activation(tmp_path):
    value = snapshot()
    value['entries'][0]['text'] = 'Changed after professional review'
    write_release(tmp_path, value)
    with pytest.raises(ValueError, match='ADVICE_KNOWLEDGE_UNAVAILABLE'):
        load(tmp_path)


@pytest.mark.parametrize('field,value', [('snapshot_file', '../source.txt'), ('snapshot_sha256', 'bad'), ('supported_claim', 'Other claim')])
def test_source_snapshot_binding(tmp_path, field, value):
    package = snapshot()
    package['entries'][0]['source'][field] = value
    content = {key: val for key, val in package['entries'][0].items() if key != 'review'}
    package['entries'][0]['review']['content_sha256'] = hashlib.sha256(json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write_release(tmp_path, package)
    with pytest.raises(ValueError, match='ADVICE_KNOWLEDGE_UNAVAILABLE'):
        load(tmp_path)


def test_mixed_purpose_snapshot_cannot_cross_authorize(tmp_path):
    package = snapshot()
    other = snapshot()['entries'][0]
    other['knowledge_id'] = 'other-purpose'
    other['purpose'] = 'nonclinical_personalization'
    other['knowledge_type'] = 'basic_care'
    other['review']['purpose'] = 'nonclinical_personalization'
    content = {key: val for key, val in other.items() if key != 'review'}
    other['review']['content_sha256'] = hashlib.sha256(json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    package['entries'].append(other)
    write_release(tmp_path, package)
    with pytest.raises(ValueError, match='ADVICE_KNOWLEDGE_UNAVAILABLE'):
        load(tmp_path)
