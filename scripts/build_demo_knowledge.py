"""Build original synthetic workflow text; does not read any prior knowledge pack."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = '2026-12-04-public-demo-v1'
DAY = '2026-12-04'
SCOPE = 'local_product_term_explanation'
APPROVED = 'approved_for_public_demo_terms'
PERMISSION = 'original_public_demo_terms_only'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def build():
    folder = ROOT/'knowledge/releases'/VERSION
    folder.mkdir(parents=True, exist_ok=True)
    source = dict(source_id='PUBLIC-CODE', path='src/meijian_v2/strict_report.py',
        sha256=digest((ROOT/'src/meijian_v2/strict_report.py').read_bytes()),
        source_type='original_project_vocabulary', permission_status=PERMISSION)
    write(folder/'sources.json', [source])
    citations = [dict(source_id='PUBLIC-CODE', locator='SUBREGIONS.nasal_bridge and APPEARANCES.contour')]
    keys = [dict(region_code='B07',subregion='nasal_bridge',feature='contour',appearance=a,reference=None)
            for a in ('convex','concave','flat')]
    common = dict(revision=1, release_version=VERSION, knowledge_type='definition',
        review_status=APPROVED, permission_status=PERMISSION, allowed_uses=[SCOPE],
        effective_from=DAY, review_due=None, citations=citations)
    entries = [dict(common,knowledge_id='DEMO-POSITION',role='position',render_key='subregion',
        plain_explanation={'nasal_bridge':'演示词表中的鼻梁区域'},applicability=keys)]
    rows=[]; explanations=[]
    labels={'convex':'凸形','concave':'凹形','flat':'较平'}
    for i,key in enumerate(keys,1):
        term_id='DEMO-TERM-'+key['appearance'];mid=f'DEMO-MAP-{i}';eid=f'DEMO-EXPLAIN-{i}'
        entries.append(dict(common,knowledge_id=term_id,role='term',render_key='appearance',
            plain_explanation={key['appearance']:f'合成演示标签：{labels[key["appearance"]]}'},applicability=[key]))
        bindings=[dict(knowledge_id='DEMO-POSITION',role='position'),dict(knowledge_id=term_id,role='term')]
        rows.append(dict(key,mapping_id=mid,review_status=APPROVED,
            eligibility='eligible_subject_to_report_gates',allowed_evidence_views=['left_profile','right_profile'],
            knowledge_bindings=bindings,explanation_id=eid))
        explanations.append(dict(key,explanation_id=eid,mapping_id=mid,revision=1,release_version=VERSION,
            review_status=APPROVED,permission_status=PERMISSION,usage_scope=SCOPE,allowed_uses=[SCOPE],
            effective_from=DAY,review_due=None,allowed_evidence_views=['left_profile','right_profile'],
            meaning=f'这里的{labels[key["appearance"]]}是演示词表中的轮廓描述，用于说明系统如何解释一条已绑定图号的候选。当前报告是预置合成样例，并非照片识别结果。',
            scope='只解释本条候选所用的演示标签，不代表真实面部状态。',
            general_limitations=['示意图不是人脸照片，不能验证模型是否看对。','本包不包含个人成因、治疗建议或完整的72条私人解释。'],
            knowledge_refs=[dict(knowledge_id=b['knowledge_id'],revision=1,citations=citations) for b in bindings]))
    for name, values in [('entries.jsonl',entries),('explanations.jsonl',explanations)]:
        (folder/name).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values),encoding='utf-8',newline='\n')
    write(folder/'mapping.json',dict(release_version=VERSION,analysis_schema_version='meijian.vision.v28',
        review_status=APPROVED,usage_scope=SCOPE,match_fields=['region_code','subregion','feature','appearance'],mappings=rows))
    (folder/'README.md').write_text('# Original public demonstration vocabulary\n\nThree synthetic B07 contour labels. Newly authored for portfolio evaluation; no prior private knowledge text is included.\nPermission: the root LICENSE applies. This is not medical knowledge or a clinical review.\n',encoding='utf-8',newline='\n')
    names=['entries.jsonl','explanations.jsonl','sources.json','mapping.json','README.md']
    compatibility=['src/meijian_v2/'+name for name in ['vision_contract.py','vision_validation.py','strict_report.py','inner_c_region.py']]
    write(folder/'manifest.json',dict(package_format='meijian.local-knowledge.v2',release_version=VERSION,
        status='released_local',released_on=DAY,analysis_schema_version='meijian.vision.v28',scope=SCOPE,
        source_snapshots=[dict(path=n,sha256=digest((ROOT/n).read_bytes())) for n in compatibility],
        files=[dict(path=n,sha256=digest((folder/n).read_bytes())) for n in names],
        provenance='Original synthetic portfolio material, not a medical release or independent clinical review.'))
    write(ROOT/'knowledge/local-policy.json',dict(policy_version='meijian.knowledge.activation.v1',usage_scope=SCOPE,
        active_release=VERSION,releases={VERSION:dict(enabled=True,manifest_sha256=digest((folder/'manifest.json').read_bytes()))}))

    texts={
        'DEMO-FACTOR':'合成演示：本页候选来自固定样例。证据的图号和视角决定可引用的范围；这些内容不能说明真实面部特征的形成原因。',
        'DEMO-CARE':'合成演示：你选择了基础护理目标，这里演示如何按目标组织行动提示。可先记录想了解的部位；本包没有实际护理处方，也不承诺外观改善。',
        'DEMO-CONSULT':'合成演示：可把本条候选的图号、局限和想了解的问题记下来，作为阅读报告的提纲。这不是医疗项目推荐。',
    }
    source_text='# Original synthetic workflow examples\n\n'+'\n\n'.join(f'{k}\n{v}' for k,v in texts.items())+'\n'
    (ROOT/'docs/demo-knowledge.md').write_text(source_text,encoding='utf-8',newline='\n')
    source_bytes=source_text.encode('utf-8');target=['NASOLABIAL_FOLD','nasolabial_fold_segment','crease','visible']
    for purpose in ('general_factor_education','nonclinical_personalization'):
        advice_folder=ROOT/'knowledge/advice-releases'/VERSION/purpose
        advice_folder.mkdir(parents=True,exist_ok=True)
        (advice_folder/'original-demo-source.txt').write_bytes(source_bytes)
        selected=[]
        kinds=[('DEMO-FACTOR','general_factor',None)] if purpose=='general_factor_education' else [
            ('DEMO-CARE','basic_care','basic_care'),('DEMO-CONSULT','consultation_preparation','consultation_preparation')]
        for kid,kind,goal in kinds:
            entry=dict(knowledge_id=kid,revision='1',target=target,purpose=purpose,knowledge_type=kind,
                claim_scope='general_only',text=texts[kid],population=['adult'],jurisdiction=['CN'],
                required_conditions=['view:front']+([f'answer:goal:reported_positive:{goal}'] if goal else []),
                exclusions=['none_declared'],limitations=['Original synthetic workflow text; not medical advice or an approved private knowledge release.'],
                source=dict(source_id='ORIGINAL-DEMO',title='Original synthetic workflow examples',
                    url='project://docs/demo-knowledge.md',version=VERSION,locator=kid,accessed_on=DAY,published_on=DAY,
                    evidence_type='synthetic_workflow_example',conflicts_of_interest='Project-authored demonstration, not external clinical evidence.',
                    permission_status='original_public_demo_content',permission_record='LICENSE and docs/publication-scope.md',
                    snapshot_file='original-demo-source.txt',snapshot_sha256=digest(source_bytes),supported_claim=texts[kid]))
            content_hash=digest(json.dumps(entry,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())
            entry['review']=dict(status='approved',reviewer_id='AI-technical-editorial-demo-only',review_record='docs/demo-knowledge.md',
                reviewed_on=DAY,review_due='2027-03-04',purpose=purpose,review_level='ai_editorial',content_sha256=content_hash)
            selected.append(entry)
        write(advice_folder/'snapshot.json',dict(package_format='meijian.advice-knowledge.v1',release_version=VERSION,entries=selected))
        write(advice_folder/'activation.json',dict(package_format='meijian.advice-activation.v1',enabled=True,
            release_version=VERSION,snapshot_sha256=digest((advice_folder/'snapshot.json').read_bytes())))
    print('Original demo package built:',VERSION,'- no private package or external source was read.')


if __name__=='__main__':
    build()
