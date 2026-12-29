"""Writing speed with copied drafts, in turns on one start. writing.py RUN_DIR LOG API OUT.json SETTINGS RUN [TOKENS] [KINDS|all] [PAD]
SETTINGS: values of build/copy277, separated by commas, for example "0,2 8,3 8"; the first is the base. RUN: a number not used before on this start.
KINDS: letters of edit, json, patch, quote, new (nothing to copy), think (an edit with reasoning); all by default.
PAD: about this many tokens of unrelated text before each task. From 4,096 tokens on a prompt is read in spans and the answer runs in the borrowed
state of long conversations, where narrow drafts exist; below that it does not. Public or synthetic text only.
Greedy, mode276=31, separate spaces, nothing reused. The speed is the adapter's: tokens after the first one over the time after the first one."""
import sys,json,os,random,re as _re,statistics as st,urllib.request
rd,log,A_,out,sets,run=sys.argv[1:7];mx=int((sys.argv+['600'])[7]) if len(sys.argv)>7 else 600;only=sys.argv[8].split(',') if len(sys.argv)>8 and sys.argv[8]!='all' else None;pad=int((sys.argv+['0'])[9]) if len(sys.argv)>9 else 0
S=[x.strip() for x in sets.split(',')];run=int(run);sys.argv=['x','writing',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
lib=Path(os.__file__).parent;src=lambda n:(lib/(n+'.py')).read_text()
r=random.Random(277);name=lambda:''.join(r.choice('bcdfghklmnprstvz')+r.choice('aeiou') for _ in range(3))
recs=[dict(id=1000+i,host=name()+'-'+name(),port=r.randrange(2000,9000),owner=name(),tags=[name(),name()],weight=round(r.random(),3)) for i in range(40)]
notes='\n'.join(f'{i+1}. {name().title()} {r.choice(["moved","closed","opened","checked","repaired"])} the {r.choice(W)} {r.choice(W)} near the {r.choice(W)} at {r.randrange(6,22)}:{r.randrange(10,60)}.' for i in range(90))
whole='Return the complete file in one Python code block, nothing left out, no explanation.\n\n'
P=[('edit','Rename the function insort_right to insert_right everywhere. '+whole+src('bisect')),
   ('edit','Rename the parameter pat to pattern in every function. '+whole+src('fnmatch')),
   ('edit','Rename the class scheduler to Scheduler and add type hints to its methods. '+whole+src('sched')),
   ('json','Add "active": true to every record and change the owner of record 1007 to "nobody". Return the complete JSON list, one record per line, nothing else.\n\n'+'\n'.join(json.dumps(x) for x in recs)),
   ('json','Convert these records to YAML. Return all of them, nothing else.\n\n'+json.dumps(recs)),
   ('patch','Improve the error messages and add a docstring to every method without one. Answer only with blocks of the form <<<<<<< SEARCH, the old lines, =======, the new lines, >>>>>>> REPLACE.\n\n'+src('graphlib')),
   ('patch','Replace the magic numbers by named constants. Answer only with blocks of the form <<<<<<< SEARCH, the old lines, =======, the new lines, >>>>>>> REPLACE.\n\n'+src('colorsys')),
   ('quote','List every note about something that was repaired or closed. Quote each one completely with its number, then say in one sentence what it means.\n\n'+notes),
   ('new','Explain in detail how a B-tree splits its nodes, with a worked example in words.'),
   ('new','Write a Python program that simulates an elevator in a building with ten floors. Code only.'),
   ('new','Napisz opowiadanie o latarniku, który znalazł na plaży stary kompas.'),
   ('think','Rename the function rgb_to_yiq to rgb_to_yiq_ntsc everywhere and validate its arguments. '+whole+src('colorsys')),
   ('think','Which functions of this file can raise an exception, and which one? Quote the lines.\n\n'+src('shlex')[:9000])]
if pad:P=[(k,'Station log, for reference only:\n'+text(500+i,lines(pad))+'\n\nThe task:\n\n'+t) for i,(k,t) in enumerate(P)]
if only:P=[p for p in P if p[0] in only]
C2,F=(Path(rd)/'build'/x for x in('copy277','mode276'));R=[]
def ask(setting,kind,body,i,k):
    C2.write_text(setting);C2.chmod(0o644)
    h={'Authorization':'Bearer '+KEYS[0],'Content-Type':'application/json','X-B70-Space':f'{277000+run*100+k:015d}'}
    if (Path(A_)/'verify-only').exists():h['X-Local-Proof']=(Path(A_)/'verify-only').read_text().strip()
    b=dict(model='deepseek-v4.1-flash-512k'+('' if kind=='think' else '-chat'),messages=[dict(role='user',content=body)],max_tokens=mx,temperature=0,stream=False)
    off=Path(log).stat().st_size
    a=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:47386/v1/chat/completions',json.dumps(b).encode(),h),timeout=600))
    with open(log,'rb') as f:f.seek(off);blob=f.read().decode(errors='replace')
    t=a['timings'];m=a['choices'][0]['message'];assert t['reused']==0,t
    c=_re.findall(r'copy277 (mode=.*)',blob);assert len(c)==(setting[0]!='0') and (not c or c[0].startswith(f'mode={setting[0]} ')),(setting,c)
    R.append(dict(set=setting,kind=kind,i=i,prompt=t['prompt_tokens'],tokens=t['answer_tokens'],s=t['total_s']-t['ttft_s'],ttft=t['ttft_s'],answer=(m.get('reasoning_content') or '')+'\0'+(m['content'] or ''),
        copy=dict((k,int(v)) for k,v in (x.split('=') for x in c[0].split())) if c else None,rounds=_re.findall(r'round277 (.*)',blob)))
C2.write_text('0');F.write_text('31');[x.chmod(0o644) for x in(C2,F)]
try:
    ask('0','new','Say hello.',-1,0);R.clear()
    for i,(kind,body) in enumerate(P):
        n=i%len(S)
        for s in S[n:]+S[:n]:ask(s,kind,body,i,1+S.index(s))
finally:
    C2.unlink();F.unlink();Path(out).write_text(json.dumps(R))
v=lambda x:sum(r['tokens']-1 for r in x)/sum(r['s'] for r in x)
print(f'{"kind":7}{"tokens":>7}'+''.join(f'{"["+s+"]":>18}' for s in S))
for kind in list(dict.fromkeys(p[0] for p in P))+['all']:
    x={s:[r for r in R if r['set']==s and kind in(r['kind'],'all')] for s in S};b=v(x[S[0]])
    print(f'{kind:7}{sum(r["tokens"] for r in x[S[0]]):7}'+''.join(f'{v(x[s]):10.1f} {100*(v(x[s])/b-1):+6.1f}%' for s in S))
for s in S:
    x=[r for r in R if r['set']==s];same=sum(r['answer']==next(q['answer'] for q in R if q['set']==S[0] and q['i']==r['i']) for r in x);c=[r['copy'] for r in x if r['copy']]
    print(f'[{s}] same answers {same} of {len(x)}'+(f", rounds {sum(y['rounds'] for y in c)}, copied {sum(y['copied'] for y in c)}, tokens per copy {sum(y['kept_copied'] for y in c)/max(1,sum(y['copied'] for y in c)):.2f}, per other round {sum(y['kept_other'] for y in c)/max(1,sum(y['rounds']-y['copied'] for y in c)):.2f}" if c else ''))
