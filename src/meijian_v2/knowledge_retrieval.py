"""Bounded local exact retrieval; callers must pass the live session report gate."""
from dataclasses import asdict
from datetime import date
import hashlib
import json
from pathlib import Path
import re

from .structured_report import StructuredReportError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_ROOT = PROJECT_ROOT / 'knowledge'
SCOPE = 'local_product_term_explanation'
APPROVED = 'approved_for_public_demo_terms'
PERMISSION = 'original_public_demo_terms_only'
MAX_FILE_BYTES = 512 * 1024
COMPATIBILITY_FILES = {
    'src/meijian_v2/vision_contract.py', 'src/meijian_v2/vision_validation.py',
    'src/meijian_v2/strict_report.py', 'src/meijian_v2/inner_c_region.py',
}


class _Unavailable(ValueError):
    pass


def _require(condition, reason='package_invalid'):
    if not condition:
        raise _Unavailable(reason)


def _read(path):
    with path.open('rb') as stream:
        value = stream.read(MAX_FILE_BYTES + 1)
    _require(len(value) <= MAX_FILE_BYTES)
    return value


def _unique(items, key):
    result = {item[key]: item for item in items}
    _require(len(result) == len(items))
    return result


def _load(version, schema_version):
    # Re-read local policy and files on each lookup so withdrawal is not cached.
    policy = json.loads(_read(KNOWLEDGE_ROOT / 'local-policy.json'))
    _require(policy['policy_version'] == 'meijian.knowledge.activation.v1')
    _require(policy['usage_scope'] == SCOPE, 'unsupported_scope')
    version = policy['active_release'] if version is None else version
    _require(type(version) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', version),
             'release_unavailable')
    authorization = policy['releases'].get(version)
    _require(authorization is not None and authorization['enabled'] is True, 'release_unavailable')
    folder = KNOWLEDGE_ROOT / 'releases' / version
    _require(folder.resolve().is_relative_to((KNOWLEDGE_ROOT / 'releases').resolve()))
    raw = _read(folder / 'manifest.json')
    _require(hashlib.sha256(raw).hexdigest() == authorization['manifest_sha256'])
    manifest = json.loads(raw)
    _require(manifest['release_version'] == version and manifest['status'] == 'released_local',
             'release_unavailable')
    package_format = manifest['package_format']
    _require(package_format in {'meijian.local-knowledge.v1', 'meijian.local-knowledge.v2'})
    _require(manifest['scope'] == SCOPE, 'unsupported_scope')
    _require(manifest['analysis_schema_version'] == schema_version, 'version_mismatch')
    files = _unique(manifest['files'], 'path')
    required_files = {'entries.jsonl', 'mapping.json', 'sources.json', 'README.md'}
    if package_format == 'meijian.local-knowledge.v2':
        required_files.add('explanations.jsonl')
    _require(set(files) == required_files)
    content = {}
    for name, meta in files.items():
        _require((folder / name).resolve().is_relative_to(folder.resolve()))
        content[name] = _read(folder / name)
        _require(hashlib.sha256(content[name]).hexdigest() == meta['sha256'])
    snapshots = _unique(manifest['source_snapshots'], 'path')
    for name in COMPATIBILITY_FILES:
        _require(hashlib.sha256(_read(PROJECT_ROOT / name)).hexdigest() == snapshots[name]['sha256'],
                 'version_mismatch')
    entries = [json.loads(line) for line in content['entries.jsonl'].splitlines() if line.strip()]
    _require(0 < len(entries) <= 128)
    entries = _unique(entries, 'knowledge_id')
    mapping = json.loads(content['mapping.json'])
    _require(mapping['release_version'] == version and mapping['analysis_schema_version'] == schema_version,
             'version_mismatch')
    _require(mapping['review_status'] == APPROVED, 'knowledge_not_approved')
    _require(mapping['usage_scope'] == SCOPE, 'unsupported_scope')
    _require(mapping['match_fields'] == ['region_code', 'subregion', 'feature', 'appearance'])
    _require(0 < len(mapping['mappings']) <= 256)
    _unique(mapping['mappings'], 'mapping_id')
    keys = [tuple(row[k] for k in mapping['match_fields']) for row in mapping['mappings']]
    _require(len(set(keys)) == len(keys))
    sources = json.loads(content['sources.json'])
    _require(0 < len(sources) <= 64)
    sources = _unique(sources, 'source_id')
    for source in sources.values():
        _require(source['path'] in {'src/meijian_v2/strict_report.py', 'docs/vision-contract-v1.md'})
        _require(hashlib.sha256(_read(PROJECT_ROOT / source['path'])).hexdigest() == source['sha256'],
                 'version_mismatch')
        _require(source['permission_status'] == PERMISSION, 'knowledge_not_approved')
    explanations = None
    if package_format == 'meijian.local-knowledge.v2':
        rows = [json.loads(line) for line in content['explanations.jsonl'].splitlines() if line.strip()]
        _require(0 < len(rows) <= 128)
        explanations = _unique(rows, 'explanation_id')
    return version, mapping, entries, sources, explanations


def _plain_language(row, observation, entries, explanations, version, output):
    item = explanations[row['explanation_id']]
    _require(item['mapping_id'] == row['mapping_id'], 'no_match')
    _require(item['release_version'] == version, 'version_mismatch')
    _require(item['review_status'] == APPROVED and item['permission_status'] == PERMISSION
             and item['usage_scope'] == SCOPE and SCOPE in item['allowed_uses'], 'knowledge_not_approved')
    today = date.today()
    _require(date.fromisoformat(item['effective_from']) <= today
             and (item['review_due'] is None or date.fromisoformat(item['review_due']) > today),
             'knowledge_not_approved')
    _require(type(item['revision']) is int and item['revision'] >= 1)
    for field in ('region_code', 'subregion', 'feature', 'appearance', 'reference'):
        _require(item[field] == getattr(observation, field), 'no_match')
    _require(item['allowed_evidence_views'] == row['allowed_evidence_views'], 'evidence_unavailable')
    refs = _unique(item['knowledge_refs'], 'knowledge_id')
    _require(set(refs) == {binding['knowledge_id'] for binding in row['knowledge_bindings']})
    for key, ref in refs.items():
        _require(type(ref['revision']) is int and ref['revision'] == entries[key]['revision']
                 and ref['citations'] == entries[key]['citations'])
    for field in ('meaning', 'scope'):
        _require(type(item[field]) is str and 0 < len(item[field]) <= 2000)
    limitations = item['general_limitations']
    _require(type(limitations) is list and 0 < len(limitations) <= 8
             and all(type(text) is str and 0 < len(text) <= 2000 for text in limitations))
    return dict(explanation_id=item['explanation_id'], revision=item['revision'],
        meaning=item['meaning'], scope=item['scope'], general_limitations=list(limitations),
        binding={key: output[key] for key in ('request_id', 'observation_id', 'region_code', 'subregion',
            'side', 'feature', 'appearance', 'reference', 'evidence', 'uncertainty_codes', 'limitations')})


def _terms(row, observation, entries, sources, version):
    fields = ('region_code', 'subregion', 'feature', 'appearance', 'reference')
    applicability = {field: getattr(observation, field) for field in fields}
    result = []
    _require(len(row['knowledge_bindings']) == 2)
    _require({b['role'] for b in row['knowledge_bindings']} == {'position', 'term'})
    for binding in row['knowledge_bindings']:
        entry = entries[binding['knowledge_id']]
        _require(entry['release_version'] == version, 'version_mismatch')
        _require(entry['review_status'] == APPROVED and entry['permission_status'] == PERMISSION
                 and SCOPE in entry['allowed_uses'], 'knowledge_not_approved')
        today = date.today()
        _require(date.fromisoformat(entry['effective_from']) <= today
                 and (entry['review_due'] is None or date.fromisoformat(entry['review_due']) > today),
                 'knowledge_not_approved')
        _require(type(entry['revision']) is int and entry['revision'] >= 1)
        _require(entry['knowledge_type'] == 'definition' and entry['role'] == binding['role'])
        _require(applicability in entry['applicability'], 'no_match')
        render_key = 'subregion' if binding['role'] == 'position' else 'appearance'
        _require(entry['render_key'] == render_key)
        text = entry['plain_explanation'][getattr(observation, render_key)]
        _require(type(text) is str and 0 < len(text) <= 500)
        _require(0 < len(entry['citations']) <= 8)
        citations = []
        for citation in entry['citations']:
            _require(citation['source_id'] in sources)
            _require(type(citation['locator']) is str and 0 < len(citation['locator']) <= 500)
            citations.append(dict(source_id=citation['source_id'], locator=citation['locator']))
        result.append(dict(knowledge_id=entry['knowledge_id'], revision=entry['revision'],
                           role=binding['role'], text=text, citations=citations))
    return result


def _retrieve(report, schema_version, observation_id, *, release_version=None, allow_demo=False):
    """Internal: only called after session.project checks identity and snapshots."""
    if report.status not in {'completed', 'partial'} or report.error_code is not None:
        raise StructuredReportError()
    found = [(region, observation) for region in report.regions for observation in region.observations
             if observation.observation_id == observation_id]
    if len(found) != 1:
        raise StructuredReportError()
    region, observation = found[0]
    if region.conclusion != 'candidate_observed' or region.assessment not in {'assessable', 'partial'}:
        raise StructuredReportError()
    if observation.region_code != region.code:
        raise StructuredReportError()
    output = dict(status='unavailable', message='解释暂缺', reason='no_match',
        release_version=release_version, observation_id=observation_id, request_id=report.request_id,
        region_code=observation.region_code, subregion=observation.subregion, side=observation.side,
        feature=observation.feature, appearance=observation.appearance, reference=observation.reference,
        evidence=[asdict(e) for e in observation.evidence],
        uncertainty_codes=list(observation.uncertainty_codes), limitations=list(region.limitations),
        notice=report.notice, knowledge=[])
    if not allow_demo:
        from .document_knowledge import enrich
        return enrich(output, schema_version, observation, release_version)
    try:
        version, mapping, entries, sources, explanations = _load(release_version, schema_version)
        _require(allow_demo is True, 'demo_package_not_applicable')
        output['release_version'] = version
        fields = mapping['match_fields']
        row = next((row for row in mapping['mappings'] if all(
            row[key] == getattr(observation, key) for key in fields)), None)
        _require(row is not None and row['reference'] == observation.reference, 'no_match')
        _require(row['review_status'] == APPROVED, 'knowledge_not_approved')
        # No v28 field independently proves near-90 degrees and lower-lip clarity.
        _require(observation.feature != 'relative_projection', 'reference_evidence_unavailable')
        _require(row['eligibility'] == 'eligible_subject_to_report_gates', 'knowledge_not_approved')
        _require(observation.evidence and all(e.view in row['allowed_evidence_views']
                 and e.subregion == observation.subregion for e in observation.evidence), 'evidence_unavailable')
        terms = _terms(row, observation, entries, sources, version)
        plain = (_plain_language(row, observation, entries, explanations, version, output)
                 if explanations is not None else None)
        output.update(status='matched', message='项目术语解释，仅说明本次候选观察。', reason=None, knowledge=terms)
        if plain is not None:
            output['plain_language'] = plain
    except _Unavailable as error:
        output['reason'] = error.args[0]
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, UnicodeError):
        # Never expose paths, source contents or parsing exceptions to clients.
        output['reason'] = 'package_invalid'
    return output
