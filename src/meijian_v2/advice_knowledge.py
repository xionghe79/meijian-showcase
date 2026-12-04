"""Explicit, bounded advice snapshots. Backend-only paths; never fetch source URLs."""
from datetime import date
import hashlib
import json
from pathlib import Path

MAX_FILE_BYTES = 256 * 1024
TARGET = ('NASOLABIAL_FOLD', 'nasolabial_fold_segment', 'crease', 'visible')
PURPOSE_TYPES = {
    'general_factor_education': {'general_factor'},
    'nonclinical_personalization': {'basic_care', 'information_rule', 'consultation_preparation'},
}


class AdviceKnowledgeError(ValueError):
    pass


def _require(condition):
    if not condition:
        raise AdviceKnowledgeError('ADVICE_KNOWLEDGE_UNAVAILABLE')


def _read(root, name):
    path = root / name
    _require(path.resolve().is_relative_to(root.resolve()))
    with path.open('rb') as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    _require(len(raw) <= MAX_FILE_BYTES)
    return raw


def _strings(value):
    return (type(value) is list and 0 < len(value) <= 32
            and all(type(x) is str and bool(x.strip()) and len(x) <= 2000 for x in value)
            and len(set(value)) == len(value))


def _fields(value, fields):
    _require(type(value) is dict and set(value) == set(fields.split()))


def load_advice_knowledge(root: Path, *, purpose: str, target: tuple[str, ...],
                          population: str, jurisdiction: str, conditions: set[str],
                          today: date | None = None) -> tuple[dict, ...]:
    """Recheck local activation, hashes, permissions and applicability on every read.

    root is selected by trusted backend configuration, never an HTTP parameter.
    Review level identifies AI editorial or professional review; no implicit upgrade.
    Invalid entries fail the whole snapshot; valid entries are filtered by applicability.
    """
    try:
        today = today or date.today()
        _require(purpose in PURPOSE_TYPES and tuple(target) == TARGET)
        root = Path(root)
        activation = json.loads(_read(root, 'activation.json'))
        _fields(activation, 'package_format enabled release_version snapshot_sha256')
        _require(activation['package_format'] == 'meijian.advice-activation.v1'
                 and activation['enabled'] is True)
        raw = _read(root, 'snapshot.json')
        _require(hashlib.sha256(raw).hexdigest() == activation['snapshot_sha256'])
        package = json.loads(raw)
        _fields(package, 'package_format release_version entries')
        _require(package['package_format'] == 'meijian.advice-knowledge.v1'
                 and type(package['release_version']) is str
                 and bool(package['release_version'].strip())
                 and package['release_version'] == activation['release_version'])
        entries = package['entries']
        _require(type(entries) is list and 0 < len(entries) <= 64)
        ids = set()
        applicable = []
        for entry in entries:
            _fields(entry, 'knowledge_id revision target purpose knowledge_type claim_scope text '
                    'population jurisdiction required_conditions exclusions limitations source review')
            for field in ('knowledge_id', 'revision', 'text'):
                _require(type(entry[field]) is str and 0 < len(entry[field].strip()) <= 4000)
            _require(entry['knowledge_id'] not in ids)
            ids.add(entry['knowledge_id'])
            _require(entry['target'] == list(TARGET) and entry['purpose'] == purpose
                     and entry['knowledge_type'] in PURPOSE_TYPES[purpose]
                     and entry['claim_scope'] == 'general_only')
            for field in ('population', 'jurisdiction', 'required_conditions', 'exclusions', 'limitations'):
                _require(_strings(entry[field]))
            matches = (population in entry['population'] and jurisdiction in entry['jurisdiction']
                       and set(entry['required_conditions']) <= conditions)
            source = entry['source']
            _fields(source, 'source_id title url version locator accessed_on published_on evidence_type '
                    'conflicts_of_interest permission_status permission_record snapshot_file snapshot_sha256 supported_claim')
            _require(all(type(x) is str and 0 < len(x.strip()) <= 4000
                         for key, x in source.items() if key != 'published_on'))
            published = source['published_on']
            _require(published is None or (type(published) is str
                     and date.fromisoformat(published) <= today))
            public_demo_source = (source['permission_status'] == 'original_public_demo_content'
                and source['url'] == 'project://docs/demo-knowledge.md'
                and source['evidence_type'] == 'synthetic_workflow_example')
            _require((public_demo_source or (source['permission_status'] == 'authorized_for_advice'
                     and source['url'].startswith('https://')))
                     and date.fromisoformat(source['accessed_on']) <= today)
            source_name = source['snapshot_file']
            _require('/' not in source_name and '\\' not in source_name
                     and ':' not in source_name and source_name not in {'.', '..'}
                     and source_name not in {'snapshot.json', 'activation.json'})
            _require(hashlib.sha256(_read(root, source_name)).hexdigest() == source['snapshot_sha256']
                     and source['supported_claim'] == entry['text'])
            review = entry['review']
            _require(type(review) is dict and review.get('review_level') in {'ai_editorial', 'professional_content'})
            review_fields = 'status reviewer_id review_record reviewed_on review_due purpose review_level content_sha256'
            if review['review_level'] == 'professional_content':
                review_fields += ' qualification_record'
            _fields(review, review_fields)
            _require(all(type(x) is str and bool(x.strip()) for x in review.values()))
            content = {key: value for key, value in entry.items() if key != 'review'}
            digest = hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True,
                                               separators=(',', ':')).encode()).hexdigest()
            _require(review['status'] == 'approved' and review['purpose'] == purpose
                     and review['content_sha256'] == digest
                     and date.fromisoformat(review['reviewed_on']) <= today
                     <= date.fromisoformat(review['review_due']))
            if matches:
                applicable.append(entry)
        _require(applicable)
        return tuple(applicable)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        raise AdviceKnowledgeError('ADVICE_KNOWLEDGE_UNAVAILABLE') from None
