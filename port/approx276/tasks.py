"""Coding tasks with unit tests at the end of a prompt of about 5,000 tokens, for several values of mode276 on one start.
tasks.py RUN_DIR LOG API OUT.json MODES RUN MINUTES JUDGE_DIR [SKIP]   JUDGE_DIR holds test.json (MBPP, 500 tasks) and safecheck.py (sandboxed judge).
The prompt is a list of solved tasks and one open task, so what stands before matters. Greedy, no thinking, the same text in every mode, separate spaces,
nothing reused. A task counts only when every mode has answered it. SKIP: tasks already done by an earlier run."""
import sys,json,os,random,time,re as _re,collections as C
rd,log,A_,out,modes,run,mins,jd=sys.argv[1:9];skip=int((sys.argv+['0'])[9]);M=[int(x) for x in modes.split(',')];run=int(run);sys.argv=['x','tasks',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
sys.path.insert(0,jd);import safecheck as S;S.selftest()
rows=json.load(open(jd+'/test.json'));order=list(range(500));random.Random(276).shuffle(order)
def show(r):return 'Task: '+r['text'].strip()+'\nTests:\n'+'\n'.join(r['test_list'])
def prompt(i):
    o=random.Random(i);ex=[rows[j] for j in o.sample([j for j in range(500) if j!=i],60)];p=''
    for r in ex:
        if len(p)>13500:break
        p+=show(r)+'\nSolution:\n```python\n'+r['code'].replace('\r','').strip()+'\n```\n\n'
    return [dict(role='system',content='You write correct Python functions.'),
            dict(role='user',content='Solved tasks:\n\n'+p+'Solve this one. Answer with one Python code block and nothing else.\n\n'+show(rows[i]))]
def code(a):
    m=_re.search(r'```(?:python3?|py)?\s*\n(.*?)```',a,_re.S);return (m[1] if m else a).strip()
F=Path(rd)/'build/mode276';F.unlink(missing_ok=True);R=[];end=time.time()+60*float(mins)
try:
    for n,i in enumerate(order[skip:]):
        if time.time()>end:break
        q=prompt(i);x={}
        for m in M[n%len(M):]+M[:n%len(M)]:
            F.write_text(str(m));F.chmod(0o644);r,w,b=call(0,q,600,f'{276000+run*100+m:015d}');t=r['timings']
            assert _re.findall(r'mode276 value=(\d+)',b)==[str(m)] and t['reused']==0,(m,t);h=b.count('half276 arm=');assert h==(8 if m&30 else 0),('FP16 lines',m,h)
            a=r['choices'][0]['message']['content'] or '';x[m]=dict(answer=a,tokens=t['prompt_tokens'],ttft=t['ttft_s'],verdict=S.judge(rows[i],code(a)))
        R.append(dict(task=rows[i]['task_id'],x={str(m):v for m,v in x.items()}))
finally:F.unlink(missing_ok=True);Path(out).write_text(json.dumps(R))
ok=lambda r,m:r['x'][str(m)]['verdict']=='pass'
print('tasks',len(R),'prompt tokens',min(v['tokens'] for r in R for v in r['x'].values()),'to',max(v['tokens'] for r in R for v in r['x'].values()))
for m in M:
    print(f"mode {m}: pass {sum(ok(r,m) for r in R)}, first token {sum(r['x'][str(m)]['ttft'] for r in R)/len(R):.2f} s",end='')
    if m!=M[0]:print(f", only base passes {sum(ok(r,M[0]) and not ok(r,m) for r in R)}, only this mode passes {sum(ok(r,m) and not ok(r,M[0]) for r in R)}, equal answers {sum(r['x'][str(m)]['answer']==r['x'][str(M[0])]['answer'] for r in R)}",end='')
    print()
