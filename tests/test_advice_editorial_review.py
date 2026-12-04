from datetime import date
import hashlib
import json

import pytest

from meijian_v2.advice_knowledge import load_advice_knowledge
from test_advice_knowledge import TARGET, snapshot, write_release


def bind_review(entry):
    content = {key: val for key, val in entry.items() if key != 'review'}
    entry['review']['content_sha256'] = hashlib.sha256(json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def editorial_snapshot(purpose, kind):
    value = snapshot()
    entry = value['entries'][0]
    entry.update(purpose=purpose, knowledge_type=kind)
    entry['review'].update(purpose=purpose, review_level='ai_editorial', reviewer_id='synthetic-ai-editor')
    entry['review'].pop('qualification_record')
    bind_review(entry)
    return value


def retrieve(root, purpose):
    return load_advice_knowledge(root, purpose=purpose, target=TARGET, population='adult',
        jurisdiction='CN', conditions={'frontal'}, today=date(2026, 12, 3))


@pytest.mark.parametrize('purpose,kind', [
    ('general_factor_education', 'general_factor'),
    ('nonclinical_personalization', 'basic_care'),
    ('nonclinical_personalization', 'information_rule'),
    ('nonclinical_personalization', 'consultation_preparation'),
])
def test_phase_a_accepts_ai_editorial_without_professional_qualification(tmp_path, purpose, kind):
    write_release(tmp_path, editorial_snapshot(purpose, kind))
    entry = retrieve(tmp_path, purpose)[0]
    assert entry['review']['review_level'] == 'ai_editorial'
    assert 'qualification_record' not in entry['review']


@pytest.mark.parametrize('mutation', [
    lambda e: e['review'].update(qualification_record='pretend-professional'),
    lambda e: e['review'].update(status='pending'),
    lambda e: e['review'].update(review_record=''),
    lambda e: e['review'].update(review_due='2026-12-02'),
    lambda e: e['review'].update(review_level='skip_all'),
    lambda e: e['review'].update(content_sha256='changed'),
    lambda e: e['source'].update(permission_status='publicly_readable'),
    lambda e: e.update(claim_scope='personal_diagnosis'),
    lambda e: e.update(knowledge_type='clinical_option'),
])
def test_ai_editorial_does_not_bypass_remaining_gates(tmp_path, mutation):
    value = editorial_snapshot('general_factor_education', 'general_factor')
    entry = value['entries'][0]
    original_hash = entry['review']['content_sha256']
    mutation(entry)
    if entry['review']['content_sha256'] == original_hash:
        bind_review(entry)
    write_release(tmp_path, value)
    with pytest.raises(ValueError, match='^ADVICE_KNOWLEDGE_UNAVAILABLE$'):
        retrieve(tmp_path, 'general_factor_education')
