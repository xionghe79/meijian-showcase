"""Local-only, exact, report-bound educational knowledge; no model or network."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'local-data' / 'document-knowledge'
BOUNDARY = '以下为一般资料说明，不能确认你的个人病因。照片无法验证骨骼、脂肪、肌肉或韧带状态；本条不提供个人医疗方案。'


def storage_root():
    location = ROOT / 'location.json'
    if not location.exists():
        return ROOT
    value = json.loads(location.read_text(encoding='utf-8'))
    path = Path(value['directory'])
    if not path.is_absolute() or str(path).startswith('\\\\'):
        raise ValueError()
    return path


def read_json(name):
    raw = (storage_root() / name).read_bytes()
    if len(raw) > 512 * 1024:
        raise ValueError()
    return raw, json.loads(raw)


def enrich(output, schema, observation, requested_version):
    result = dict(output, status='unavailable', reason='local_knowledge_unavailable', knowledge=[])
    try:
        _, activation = read_json('activation.json')
        raw, package = read_json('package.json')
        if activation['enabled'] is not True or hashlib.sha256(raw).hexdigest() != activation['package_sha256']:
            return result
        if (package['schema'] != schema or schema != 'meijian.vision.v28'
                or package['scope'] != 'local_general_education'
                or package['permission'] != 'user_authorized_local_only'
                or package['review'] != 'ai_editorial_checked'
                or requested_version not in (None, package['version'])):
            return result
        with (storage_root() / 'source.docx').open('rb') as stream:
            source = stream.read(4 * 1024 * 1024 + 1)
        if len(source) > 4 * 1024 * 1024 or hashlib.sha256(source).hexdigest() != package['source_sha256']:
            return result
        result['release_version'] = package['version']
        result['reason'] = 'no_match'
        matches = [entry for entry in package['entries'] if all(
            entry['match'][key] == getattr(observation, key)
            for key in ('region_code', 'subregion', 'feature', 'appearance', 'reference'))]
        if len(matches) != 1:
            return result
        entry = matches[0]
        if not observation.evidence or not all(e.view in entry['views'] and e.subregion == observation.subregion
                                               for e in observation.evidence):
            result['reason'] = 'evidence_unavailable'
            return result
        for key in ('id', 'topic', 'meaning', 'factors', 'improvement'):
            if not isinstance(entry[key], str) or not 0 < len(entry[key]) <= 1500:
                raise ValueError()
        if not entry['locators'] or not all(isinstance(p, str) for p in entry['locators']):
            raise ValueError()
        citations = [dict(source_id='DOC33-LOCAL', locator=locator) for locator in entry['locators']]
        binding = {key: result.get(key) for key in ('request_id', 'observation_id', 'region_code', 'subregion',
            'side', 'feature', 'appearance', 'reference', 'evidence', 'uncertainty_codes', 'limitations')}
        return dict(result, status='matched', reason=None, message='本地文档的一般因素与改善方向，非个人诊疗方案。',
            knowledge=[dict(knowledge_id=entry['id'] + '-' + role, revision=1, role=role,
                            text=text, citations=citations) for role, text in
                       (('position', entry['topic']), ('term', entry['meaning']))],
            plain_language=dict(explanation_id=entry['id'], revision=1, meaning=entry['meaning'],
                scope=BOUNDARY, general_limitations=[BOUNDARY, '仅作AI编辑核查，非专业人员对你本人的诊断或签审。'], binding=binding),
            general_guidance=dict(factors=entry['factors'], improvement=entry['improvement'],
                personal_cause_confirmed=False, source_title=package['source_title'],
                source_sha256=package['source_sha256'], review_status=package['review'], boundary=BOUNDARY))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return result
