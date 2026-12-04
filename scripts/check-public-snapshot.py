"""Verify demo integrity and optionally re-check actual Git-index checkout bytes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def check():
    from meijian_v2 import knowledge_retrieval as knowledge
    from meijian_v2.advice_knowledge import load_advice_knowledge
    from meijian_v2.advice_context import TARGET
    from meijian_v2.public_demo import DemoCore
    assert knowledge.PROJECT_ROOT==ROOT, 'Wrong project import'
    version,*_=knowledge._load(None,'meijian.vision.v28')
    assert version=='2026-12-04-public-demo-v1'
    for purpose in ('general_factor_education','nonclinical_personalization'):
        entries=load_advice_knowledge(ROOT/'knowledge/advice-releases'/version/purpose,
            purpose=purpose,target=TARGET,population='adult',jurisdiction='CN',
            conditions={'view:front','answer:goal:reported_positive:basic_care'})
        assert all(e['source']['evidence_type']=='synthetic_workflow_example' for e in entries)
    core=DemoCore()
    try:
        assert core.project(core.result).remote_api_called is False
        assert core.project_explanation(core.result,observation_id='demo-bridge')['status']=='matched'
    finally:
        core.close()
    for name in (*knowledge.COMPATIBILITY_FILES,'docs/vision-contract-v1.md'):
        assert b'\r\n' not in (ROOT/name).read_bytes(), 'Protected file must remain LF: '+name
    assert not (ROOT/'.env').exists(), 'Real configuration must stay outside the public candidate snapshot'
    assert not (ROOT/'docs/source-materials').exists()
    assert not (ROOT/'knowledge/drafts').exists()
    print('PASS public demo knowledge, applicability, source bytes and synthetic result; model calls=0')


def check_index():
    # Exercise Git's export instead of rehashing the current working tree only.
    subprocess.run(['git','rev-parse','--show-toplevel'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    temp_root=ROOT/'tmp';temp_root.mkdir(exist_ok=True)
    for autocrlf in ('false','true'):
        with tempfile.TemporaryDirectory(prefix='index-export-',dir=temp_root) as name:
            dest=Path(name).resolve();assert dest.is_relative_to(temp_root.resolve())
            subprocess.run(['git','-c','core.autocrlf='+autocrlf,'checkout-index','--all','--prefix='+dest.as_posix()+'/'],cwd=ROOT,check=True)
            env=os.environ.copy();env['PYTHONPATH']=str(dest/'src')
            subprocess.run([sys.executable,'-B',str(dest/'scripts/check-public-snapshot.py')],cwd=dest,env=env,check=True)
            print('PASS Git-index export with core.autocrlf='+autocrlf)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',action='store_true',help='Also verify staged snapshot via Git checkout-index; never commits or contacts a remote.')
    args=parser.parse_args()
    check()
    if args.index:
        check_index()
