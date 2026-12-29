"""Several values of mode276 in turns on one start of the lab build. modes.py RUN_DIR LOG API OUT.json MODES RUN speed|long|code|code2
MODES: comma-separated, the first is the base (0 = exact). RUN: a number not used before on this start, it separates the spaces.
speed: prompts of 2K to 116K, the order of the modes rotates. long: 116K alone. code, code2: 24 public Python files each, cut in the middle, 160 greedy tokens.
Every request checks the mode in the engine's log. For FP16 exchanges it adds up the counters of all eight cards: exchanges, largest value, values out of range."""
import sys,json,glob,os,collections as C,statistics as st
rd,log,A_,out,modes,run,what=sys.argv[1:8];M=[int(x) for x in modes.split(',')];run=int(run);sys.argv=['x','modes',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
sys.path.insert(0,A_);import server;T_=server.Tokenizer(cfg['tokhelper'],cfg['gguf'],cfg['libdir']);enc=lambda c:list(T_.encode(c.encode()))
F=Path(rd)/'build/mode276';F.unlink(missing_ok=True);R=[];H=C.defaultdict(lambda:C.defaultdict(float))
def ask(m,msgs,mx,name,i):
    F.write_text(str(m));F.chmod(0o644)
    r,w,b=call(0,msgs,mx,f'{276000+run*100+m:015d}');v=re.findall(r'mode276 value=(\d+)',b);assert v==[str(m)],('mode asked and logged',m,v)
    h=[dict(x.split('=') for x in l.split()) for l in re.findall(r'half276 (arm=.*)',b)];span='wave275 arm=' in b or 'ff179 arm=' in b
    assert (len(h)==8 and {x['card'] for x in h}==set('01234567') and {x['mode'] for x in h}=={str(m)} and
            all(len({x[k] for x in h})==1 for k in('act','ob','direct','oa','h'))) if m&30 and span else not h,('FP16 counters',m,h)
    for x in h[:1]:
        for k in('act','ob','direct','oa','h'):H[m][k]+=int(x[k])
    for x in h:
        for k in('act_max','ob_max','oa_max'):H[m][k]=max(H[m][k],float(x[k]))
        for k in('act_over','ob_over','oa_over'):H[m][k]+=int(x[k])
        assert not m&8 or int(x['direct']),('no direct exchange in FP16',m,x)
    t=r['timings'];assert t['reused']==0,('reused',name,t);c=r['choices'][0]['message']['content'] or ''
    R.append(dict(cards=h,name=name,i=i,mode=m,tokens=t['prompt_tokens'],ttft=t['ttft_s'],answer=c));return c
try:
    if what in('speed','long'):
        for m in M:ask(m,Conv(9000+run,6000).m,4,'warm',0)
        k=0
        T=(('2K',9400,2100,3),('3.4K',9500,3500,3),('5K',9100,5000,3),('12K',9200,12000,3),('29K',9300,30000,2),('116K',9710,120000,1))
        T=T if what=='speed' else T[-1:]
        for name,seed,n,reps in T:
            for i in range(reps):
                for m in M[k%len(M):]+M[:k%len(M)]:ask(m,Conv(seed+i+100*run,n).m,40,name,i)
                k+=1
        for name in[x[0] for x in T]:
            x={m:[r['ttft'] for r in R if r['name']==name and r['mode']==m] for m in M};b=st.mean(x[M[0]])
            print(f'{name:5} base {b:7.3f} s  '+'  '.join(f'mode {m}: {st.mean(x[m]):7.3f} {100*(st.mean(x[m])/b-1):+5.1f}%' for m in M[1:]),flush=True)
        for m in M[1:]:
            g=C.defaultdict(dict)
            for r in R:g[r['name'],r['i']][r['mode']]=(r['tokens'],r['answer'])
            assert all(v[m][0]==v[M[0]][0] for v in g.values());print('mode',m,'same 40-token answers',sum(v[m]==v[M[0]] for k,v in g.items() if k[0]!='warm'),'of',len(g)-1)
    else:
        fs=sorted(f for d in sys.path if d.endswith('python3.'+str(sys.version_info[1])) for f in glob.glob(d+'/*.py') if 14000<os.path.getsize(f)<70000)
        random.Random(276).shuffle(fs);fs=fs[24:48] if what=='code2' else fs[:24]
        for i,f in enumerate(fs):
            s=Path(f).read_text(errors='replace');s=s[:s.rfind('\n',0,min(len(s)*2//3,24000))+1]
            q=[dict(role='system',content='You complete source files.'),dict(role='user',content='Continue this Python file from exactly where it stops. Output only code, no markdown.\n\n'+s)]
            for m in M[i%len(M):]+M[:i%len(M)]:ask(m,q,160,os.path.basename(f),i)
        for m in M[1:]:
            same=eq=0
            for i in range(len(fs)):
                a,b=(enc(next(r['answer'] for r in R if r['i']==i and r['mode']==x)) for x in(M[0],m));same+=a==b;eq+=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
            print(f'mode {m}: {same} of {len(fs)} continuations equal, {eq} equal tokens before the first differences')
    for m,k in sorted(H.items()):print(f'mode {m}:',' '.join(f'{a}={b:g}' for a,b in k.items()))
finally:F.unlink(missing_ok=True);Path(out).write_text(json.dumps(R))
