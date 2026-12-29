"""Exact and XMX dense rows in turns on one start of the lab build. ab276.py RUN_DIR LOG API speed|code|edge|long OUT.json
mode276: 0 exact (dense269), 1 XMX (dense276). Same text in both modes, in separate spaces, so nothing is reused between them.
code: public Python files (the standard library of this host), cut in the middle; greedy continuations. Both answers are encoded again with the
model's tokenizer and compared up to the first different token, because the API returns text. An addition is measured only behind equal first answers, which favours
easy texts; the number of skipped ones is printed. Prompt and reused tokens must be equal in both modes."""
import sys,json,glob,os,collections as C,statistics as st
rd,log,A_,what,out=sys.argv[1:6];sys.argv=['x','ab276',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
sys.path.insert(0,A_);import server;T_=server.Tokenizer(cfg['tokhelper'],cfg['gguf'],cfg['libdir']);enc=lambda c:list(T_.encode(c.encode()))
F=Path(rd)/'build/mode276';SP=tuple(c*15 for c in os.environ.get('SPACES','123'))   # used once each, or the engine reuses the prompts of an earlier run
F.unlink(missing_ok=True);
R=[]
def mode(m):F.write_text(str(m));F.chmod(0o644)   # the worker runs as another user
def ask(o,msgs,mx,m,space=None):
    mode(m);r,w,b=call(o,msgs,mx,space or SP[m]);v=re.findall(r'mode276 value=(\d)',b);assert v==[str(m)],('mode asked and logged',m,v)
    t=r['timings'];return r['choices'][0]['message']['content'] or '',t
try:
    if what=='speed':
        for m in(1,0,1,0):ask(0,Conv(9000+m,6000).m,4,m)
        T=C.defaultdict(lambda:([],[]))
        for name,seed,n,k in(('5K',9100,5000,2),('12K',9200,12000,3),('29K',9300,30000,2)):
            for i in range(k):
                order=((0,1),(1,0))[i%2];X={}
                for m in order:
                    x=Conv(seed+i,n);c,t=ask(0 if name!='29K' else m,x.m,40,m);T[name][m].append(t['ttft_s']);R.append((name,i,m,t['prompt_tokens'],t['reused'],t['ttft_s'],c));X[m]=(x,c,t['prompt_tokens'])
                if name!='29K':continue
                if X[0][1]!=X[1][1]:print('no addition: first answers differ, seed',seed+i);continue   # the stored prefix holds the answer
                for m in order:
                    x,c,had=X[m];q=x.m+[dict(role='assistant',content=c),dict(role='user',content=text(seed*1000+i,lines(4000))+'\nContinue.')]
                    c,t=ask(m,q,8,m);assert t['reused']>=.9*had,('not reused',t);T['29K +4K'][m].append(t['ttft_s']);R.append(('29K +4K',i,m,t['prompt_tokens'],t['reused'],t['ttft_s'],c))
        for n,(a,b) in T.items():print(f'{n:8} exact {st.mean(a):7.3f} s  xmx {st.mean(b):7.3f} s  {100*(st.mean(b)/st.mean(a)-1):+5.1f}%  n={len(a)}')
        g=C.defaultdict(dict)
        for n,i,m,p,u,t,c in R:g[n,i][m]=(p,u,c)
        assert all(v[0][:2]==v[1][:2] for v in g.values()),'prompt or reused tokens differ'
        print('reused in both modes',sorted({(k[0],v[0][1]) for k,v in g.items()}))
        print('same short answers',sum(v[0][2]==v[1][2] for v in g.values()),'of',len(g))
    elif what=='edge':                            # exact kernels only: first token around the shortest prompt that uses spans
        def fresh(n,i):
            x=Conv(9600,int(n*.9),SP[0]);x.m[0]['content']=f'Archive assistant {n} {i}.';base=len(enc(x.m[1]['content']))
            x.m[1]['content']+=' river'*(n-base-PAD[0]);return x.m
        PAD=[0];PAD[0]=ask(0,fresh(3000,99),1,0)[1]['prompt_tokens']-3000
        for i in range(2):
            for n in((2048,3000,4095,4096,4097,4352),(4352,4097,4096,4095,3000,2048))[i]:
                c,t=ask(0,fresh(n,i),4,0,('4'*15,'8'*15)[i]);R.append((n,i,t['prompt_tokens'],t['reused'],t['ttft_s']))
        for n in sorted({r[0] for r in R}):print(n,'tokens in fact',[r[2] for r in R if r[0]==n],'reused',[r[3] for r in R if r[0]==n],'first token',[round(r[4],2) for r in R if r[0]==n])
    elif what=='long':
        for m in(0,1):
            for name,seed,n in(('29K',9700,30000),('116K',9710,120000)):
                x=Conv(seed,n);c,t=ask(m,x.m,24,m);R.append((name,m,t['prompt_tokens'],t['reused'],t['ttft_s'],c))
                if name=='29K':
                    x.m+=[dict(role='assistant',content=c),dict(role='user',content=text(seed,lines(4000))+'\nContinue.')];c,t=ask(m,x.m,8,m);R.append(('29K +4K',m,t['prompt_tokens'],t['reused'],t['ttft_s'],c))
        for a in R[:3]:b=next(r for r in R if r[0]==a[0] and r[1]==1);print(a[0],'prompt',a[2],b[2],'reused',a[3],b[3],f'exact {a[4]:.2f} s  xmx {b[4]:.2f} s  {100*(b[4]/a[4]-1):+.1f}%  same answer {a[5]==b[5]}')
    else:
        fs=sorted(f for d in sys.path if d.endswith('python3.'+str(sys.version_info[1])) for f in glob.glob(d+'/*.py') if 14000<os.path.getsize(f)<70000)
        random.Random(276).shuffle(fs);fs=fs[:24];MX=160
        Q=[]
        for f in fs:
            s=Path(f).read_text(errors='replace');s=s[:s.rfind('\n',0,min(len(s)*2//3,24000))+1]
            Q.append([dict(role='system',content='You complete source files.'),dict(role='user',content='Continue this Python file from exactly where it stops. Output only code, no markdown.\n\n'+s)])
        E0=[ask(0,q,MX,0) for q in Q];E1=[ask(0,q,MX,1) for q in Q];E2=[ask(0,q,MX,0,SP[2]) for q in Q[:4]]
        for i,f in enumerate(fs):
            (a,t),(b,u)=E0[i],E1[i];assert t['prompt_tokens']==u['prompt_tokens'] and t['reused']==u['reused'],(f,t,u)
            ia,ib=enc(a),enc(b);k=next((j for j,(x,y) in enumerate(zip(ia,ib)) if x!=y),min(len(ia),len(ib)))
            R.append(dict(file=os.path.basename(f),prompt=t['prompt_tokens'],answer=t['answer_tokens'],ttft=(t['ttft_s'],u['ttft_s']),reused=t['reused'],same=ia==ib,equal=k,tokens=len(ia),exact_again=E2[i][0]==a if i<4 else None,exact=a,xmx=b))
        e=sum(r['same'] for r in R);tok=sum(r['equal'] for r in R)
        print(f'{len(R)} files, {e} equal continuations of up to {MX} tokens; {tok} equal tokens and {len(R)-e} first differences; exact repeated {[r["exact_again"] for r in R if r["exact_again"] is not None]}')
        print('first token',round(sum(r['ttft'][0] for r in R),2),'->',round(sum(r['ttft'][1] for r in R),2),'s in all')
        for r in R:
            if not r['same']:k=next((j for j,(x,y) in enumerate(zip(r['exact'],r['xmx'])) if x!=y),0);print(r['file'],r['prompt'],'token',r['equal'],'of',r['tokens'],'|',repr(r['exact'][max(0,k-30):k+40]),'|',repr(r['xmx'][max(0,k-30):k+40]))
finally:F.unlink(missing_ok=True);Path(out).write_text(json.dumps(R))
