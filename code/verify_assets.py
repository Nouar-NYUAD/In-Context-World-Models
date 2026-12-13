"""Independent archive, structure, and headline-number checks for the paper."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import tarfile

ROOT=Path(__file__).resolve().parent.parent


def check():
    archive=ROOT/'results/results_jsons.tar.gz'
    manifest=json.loads((ROOT/'results/manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==manifest['archive_sha256']
    records={}
    with tarfile.open(archive) as source:
        for member in source.getmembers():
            if not member.isfile():continue
            data=source.extractfile(member).read()
            assert hashlib.sha256(data).hexdigest()==manifest['files'][member.name]['sha256'],member.name
            records[member.name]=json.loads(data)
    assert set(records)==set(manifest['files'])
    groups=defaultdict(lambda:defaultdict(list));seen=set()
    for name,obj in records.items():
        if not isinstance(obj,dict) or not isinstance(obj.get('results'),list):continue
        args=obj.get('args',{})
        for r in obj['results']:
            if not all(k in r for k in ('t0','rollout_nrmse','system','strategy','H','model')):continue
            system=r['system'];noise=r.get('obs_noise',0) or 0
            config=(system,noise,r.get('lags',1),r.get('l96_dim'),r.get('target','delta'),
                    r.get('retrieval_metric','std'),r.get('retrieve_every',1),r.get('tabpfn_version','v3.5'),
                    args.get('n_train'),r['strategy'],r['H'],r['model'],r.get('wall'),r.get('camels_features'))
            identity=(config,r['seed'],r['t0'])
            assert identity not in seen,('Duplicate rollout',name,identity)
            seen.add(identity)
            if noise or r.get('lags',1)!=1 or r.get('target','delta')!='delta':continue
            if r.get('retrieval_metric') not in (None,'std') or r.get('retrieve_every',1)!=1:continue
            if r.get('model')=='tabpfn' and r.get('tabpfn_version','v3.5')!='v3.5':continue
            if args.get('n_train')!=(10 if system in ('hopper','walker2d','halfcheetah') else 4):continue
            if r['model']=='gp' and r.get('code_version') not in ('2026-11-14g','2026-11-15h'):continue
            horizon='100' if system in ('hopper','walker2d','halfcheetah') else '300'
            value=r['rollout_nrmse'].get(horizon)
            value=value if value is not None and math.isfinite(value) else 1000.0
            groups[(system,r['strategy'],r['H'],r['model'])][r['seed']].append(max(value,1e-12))
    means={k:{seed:math.exp(statistics.mean(math.log(v) for v in values)) for seed,values in seeds.items()}
           for k,seeds in groups.items()}
    macros=dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}',(ROOT/'numbers.tex').read_text()))
    comparisons=[('RetVsSlidingHopperFactor','hopper',('retrieval',100,'tabpfn'),('sliding',100,'tabpfn')),
        ('RetVsSlidingWalkerFactor','walker2d',('retrieval',100,'tabpfn'),('sliding',100,'tabpfn')),
        ('RetVsSlidingLorenzFactor','lorenz',('retrieval',100,'tabpfn'),('sliding',100,'tabpfn')),
        ('RetVsRecentLorenzFactor','lorenz',('retrieval',100,'tabpfn'),('recent',100,'tabpfn')),
        ('RetVsRandomLorenzFactor','lorenz',('retrieval',100,'tabpfn'),('random',100,'tabpfn')),
        ('RetVsFullLorenzFactor','lorenz',('retrieval',100,'tabpfn'),('full',0,'tabpfn')),
        ('RegimeHopperGPOverDyna','hopper',('retrieval',100,'dynapfn'),('retrieval',100,'gp')),
        ('RegimeWalkerGPOverDyna','walker2d',('retrieval',100,'dynapfn'),('retrieval',100,'gp'))]
    for macro,system,a,b in comparisons:
        aa=means[(system,)+a];bb=means[(system,)+b];seeds=set(aa)&set(bb)
        result=statistics.median(bb[s]/aa[s] for s in seeds)
        expected=macros[macro];decimals=len(expected.split('.')[1]) if '.'in expected else 0
        assert f'{result:.{decimals}f}'==expected,(macro,result,expected)
    main=(ROOT/'main.tex').read_text(encoding='utf-8')
    files=[ROOT/'main.tex',ROOT/'checklist.tex',*sorted((ROOT/'tables').glob('*.tex'))]
    cited={k.strip() for p in files for m in re.finditer(r'\\cite\w*\{([^}]+)\}',p.read_text(encoding='utf-8')) for k in m[1].split(',')}
    keys=re.findall(r'@\w+\s*\{([^,]+),',(ROOT/'references.bib').read_text(encoding='utf-8'))
    assert len(keys)==len(set(keys)) and cited<=set(keys),'Invalid reference keys'
    used=set(re.findall(r'\\([A-Z][A-Za-z]+)\b',main.split('\\begin{document}',1)[1]))-{'Delta'}
    assert used<=set(macros),('Undefined macros',used-set(macros))
    narrative=re.sub(r'\\begin\{(figure|table)\}.*?\\end\{\1\}','',main,flags=re.S).split('\\label{lastmainpage}',1)[0]
    labels=re.findall(r'\\label\{((?:fig|tab):[^}]+)\}',main)
    assert all('\\ref{'+label+'}' in narrative for label in labels),'Missing main-text figure/table mention'
    assert len(re.findall(r'\\begin\{(?:figure|table)\}',main))==len(re.findall(r'\\caption\{',main))==len(labels)
    print(f'PASS: {len(records)} archive files; {len(seen)} unique rollout rows; {len(comparisons)} independent headline ratios; '
          f'{len(macros)} numerical macros; {len(keys)} references; {len(labels)} captioned and mentioned figures/tables.')


if __name__=='__main__':check()
