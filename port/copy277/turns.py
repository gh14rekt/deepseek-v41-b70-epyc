"""Copied drafts in later turns of a conversation: a file is changed, then changed again. turns.py RUN_DIR LOG API OUT.json SETTINGS RUN
Every setting has its own spaces; the earlier answers of the base are used as the history of all settings, so the prompts are the same."""
import sys,json,os,re as _re,urllib.request
from pathlib import Path
rd,log,A_,out,sets,run=sys.argv[1:7];S=[x.strip() for x in sets.split(',')];run=int(run)
cfg=json.load(open(A_+'/config.json'));K=json.load(open(cfg['keys']))['keys'][0]['key'];lib=Path(os.__file__).parent
Q=['Return the complete file in one Python code block after each request, no explanation.\n\nRename every function argument called x to value.\n\n','Now add a one-line docstring to every function without one.','Now add type hints to every function.']
C2,F=(Path(rd)/'build'/x for x in('copy277','mode276'));F.write_text('31');F.chmod(0o644);R=[]
try:
    for i,name in enumerate(('bisect','fnmatch','colorsys')):
        h=[]
        for turn,q in enumerate(Q):
            h.append(dict(role='user',content=q+((lib/(name+'.py')).read_text() if not turn else '')));base=None
            for s in S:
                C2.write_text(s);C2.chmod(0o644);off=Path(log).stat().st_size
                b=dict(model='deepseek-v4.1-flash-512k-chat',messages=h,max_tokens=700,temperature=0)
                H={'Authorization':'Bearer '+K,'Content-Type':'application/json','X-B70-Space':f'{278000+run*100+S.index(s):015d}','X-Local-Proof':Path(A_+'/verify-only').read_text().strip()}
                r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:47386/v1/chat/completions',json.dumps(b).encode(),H),timeout=300));t=r['timings'];a=r['choices'][0]['message']['content']
                with open(log,'rb') as f:f.seek(off);c=_re.findall(r'copy277 (mode=.*)',f.read().decode(errors='replace'))
                base=base or a;R.append(dict(file=name,turn=turn,set=s,prompt=t['prompt_tokens'],reused=t['reused'],tokens=t['answer_tokens'],s=t['total_s']-t['ttft_s'],same=a==base,copy=c))
            h.append(dict(role='assistant',content=base))
finally:
    F.unlink();C2.unlink(missing_ok=True);Path(out).write_text(json.dumps(R))
for turn in range(3):
    for s in S:
        x=[r for r in R if r['turn']==turn and r['set']==s];print(f"turn {turn+1} [{s}] reused {[r['reused'] for r in x]} {sum(r['tokens']-1 for r in x)/sum(r['s'] for r in x):6.1f} tokens/s, same answers {sum(r['same'] for r in x)} of {len(x)}")
