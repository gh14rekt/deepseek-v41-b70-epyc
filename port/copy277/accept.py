"""Checks before a release with build/copy277, on one private start. accept.py RUN_DIR LOG API OUT.json PART RUN [MINUTES]
Exit code 0 only when every requirement of the part holds; every miss is printed and kept in OUT.json.
short: prompts of 60 to 6,000 tokens with "0", "0 16 1" (verifier cache only) and "3 16 1": equal greedy answers, the cache taken exactly where it should be.
tools: edits of public files through tool calls. The call is applied to the file: right path, passage found once, result still parses. Greedy calls equal with
       and without copies, plain and streamed, and through the sampler with top_p 1e-6; then sampled at 0.7.
long:  two passages from 150,000 and 400,000 tokens repeated in one conversation, cold and in later turns: every answer is the passage itself, copies used and counted.
many:  three clients at once, each answer against the same client alone; clients that leave in the middle.
soak:  a random mix with "3 16 1" for MINUTES, one client, then three; repeated greedy requests must give the same answer, beside others also that of the exact kernels, every client works to the end.
PLANT=1 in the environment spoils one answer of the part: it must fail. The adapter ignores seeds, so sampled runs are compared by outcome only.
Public or synthetic text only."""
import ast,sys,json,os,random,re,time,threading,traceback,urllib.request,urllib.error,collections as C
from pathlib import Path
rd,log,A,out,part,run=sys.argv[1:7];run=int(run);mins=float((sys.argv+['10'])[7]) if len(sys.argv)>7 else 10
cfg=json.load(open(A+'/config.json'));K={k['owner']:k['key'] for k in json.load(open(cfg['keys']))['keys']};proof=Path(A+'/verify-only').read_text().strip()
C2,F=(Path(rd)/'build'/x for x in('copy277','mode276'));lib=Path(os.__file__).parent;R=[];ON=os.environ.get('SET','3 16 1');BAD=[];plant=[os.environ.get('PLANT')=='1'];count=[0];ctx=['512k']   # three clients need the 64k class to run together
W="station archive river gate counter ledger valve copper report signal index harbor window engine paper column winter bridge token record module sector field number green circle train letter market".split()
def put(s,mode='31'):
    for f,t in((C2,s),(F,mode)):
        g=f.with_suffix('.new');g.write_text(t);g.chmod(0o644);g.replace(f)
def words(seed,n):
    r=random.Random(seed);return '\n'.join(f'Entry {r.randrange(10**6)}: '+' '.join(r.choice(W) for _ in range(12))+'.' for _ in range(max(0,int(n/18.6))))
def space():count[0]+=1;return f'{279000+run:06d}{count[0]:09d}'
def ask(msgs,mx,o=0,sp=None,temp=0,tools=None,think=False,timeout=300,stream=False,top_p=None):
    b=dict(model=f'deepseek-v4.1-flash-{ctx[0]}'+('' if think else '-chat'),messages=msgs,max_tokens=mx,temperature=temp,stream=stream)
    if stream:b['stream_options']=dict(include_usage=True)
    if tools:b['tools']=tools
    if top_p:b['top_p']=top_p
    h={'Authorization':'Bearer '+K[o],'Content-Type':'application/json','X-B70-Space':sp or space(),'X-Local-Proof':proof}
    f=urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:47386/v1/chat/completions',json.dumps(b).encode(),h),timeout=timeout)
    if stream:
        m=dict(content='',tool_calls=[]);t=None;end=None
        for l in f:
            l=l.strip()
            if not l.startswith(b'data: ') or l==b'data: [DONE]':continue
            e=json.loads(l[6:]);t=e.get('timings') or t
            for c in e.get('choices') or []:
                end=c.get('finish_reason') or end;d=c.get('delta') or {};m['content']+=d.get('content') or ''
                for x in d.get('tool_calls') or []:
                    while len(m['tool_calls'])<=x['index']:m['tool_calls'].append(dict(function=dict(name='',arguments='')))
                    for k in('name','arguments'):m['tool_calls'][x['index']]['function'][k]+=(x.get('function') or {}).get(k) or ''
    else:
        r=json.load(f);c=r['choices'][0];m=c['message'];t=r['timings'];end=c['finish_reason']
    m['end']=end
    if plant[0] and count[0]>=2 and part!='soak':
        plant[0]=False;m['content']=(m.get('content') or '')+' spoiled'
        for x in m.get('tool_calls') or []:x['function']['arguments']=x['function']['arguments'].replace('return','retrun')
    return m,t,t['total_s']-t['ttft_s']
def size():return Path(log).stat().st_size
def since(off):
    with open(log,'rb') as f:f.seek(off);return f.read().decode(errors='replace')
def need(ok,*what):
    if not ok:BAD.append(' '.join(map(str,what)));print('MISS',*what,flush=True)
def gave_up(e):       # only the client's own time limit, not a refused or broken connection
    if not isinstance(getattr(e,'reason',e),TimeoutError):raise e
def user(t):return [dict(role='user',content=t)]
src=lambda n:(lib/(n+'.py')).read_text()
def short():
    S=['0','0 16 1',ON];T=['Write a Python class for a bounded queue with tests. Code only.','Explain step by step how a lighthouse lamp was kept burning before electricity.']
    k=0
    for n in(0,250,700,1300,2500,3800,6000):
        for j,t in enumerate(T):
            q=user((words(1000*run+n+j,n)+'\n\nIgnore the entries above.\n\n' if n else '')+t);base=None
            for s in S[k%3:]+S[:k%3]:
                put(s);off=size();m,tm,sec=ask(q,300);b=since(off);R.append(dict(n=n,j=j,set=s,prompt=tm['prompt_tokens'],tokens=tm['answer_tokens'],s=sec,ttft=tm['ttft_s'],borrow=b.count('borrow95 rid'),a=m['content']))
            k+=1
    for r in R:
        base=next(x for x in R if x['set']=='0' and (x['n'],x['j'])==(r['n'],r['j']));want=int(r['prompt']>=4096 or r['set']!='0')
        need(r['a']==base['a'] and r['tokens']==base['tokens'] and r['tokens']>=128,'answer differs or is short',r['set'],r['prompt'],r['tokens'])
        need(r['borrow']==want,'verifier cache',r['set'],r['prompt'],'taken',r['borrow'],'expected',want)
    for n in dict.fromkeys(r['n'] for r in R):
        x={s:[r for r in R if r['n']==n and r['set']==s] for s in S}
        print(f"prompt {x['0'][0]['prompt']:5}",*(f"[{s}] {sum(r['tokens']-1 for r in x[s])/sum(r['s'] for r in x[s]):6.1f} tok/s, first {sum(r['ttft'] for r in x[s])/2:.2f} s;" for s in S),flush=True)
def fn(name,desc,**p):return dict(type='function',function=dict(name=name,description=desc,parameters=dict(type='object',properties={k:dict(type='string',description=v) for k,v in p.items()},required=list(p))))
TOOLS=[fn('edit_file','Replace one exact passage of a file. old must occur exactly once.',path='file',old='exact text now in the file, at least three lines',new='the text that replaces it'),fn('read_file','Read a file.',path='file')]
EDITS=[('bisect','insort_left','raise ValueError when lo is larger than len(a)'),('bisect','bisect_right','add a docstring line that mentions the running time'),('fnmatch','fnmatch','rename its parameter pat to pattern'),('colorsys','rgb_to_hsv','replace the computation of maxc and minc by one line'),('sched','cancel','return the cancelled event'),('graphlib','static_order','add a comment before the loop'),('shlex','push_token','print the token count in the debug message'),('heapq','heappush','rename item to value')]
def edit(i,temp=0,think=False,o=0,**kw):
    n,f,what=EDITS[i];s=src(n);m,t,sec=ask(user(f'Use edit_file to change {n}.py: in the function {f}, {what}. Make the old passage the complete function, then do nothing else.\n\n{n}.py:\n```python\n{s}\n```'),1500,o,temp=temp,tools=TOOLS,think=think,**kw)
    c=[(x['function']['name'],x['function']['arguments']) for x in m.get('tool_calls') or []];why=None
    if len(c)!=1 or c[0][0]!='edit_file':why=f'calls {[x[0] for x in c]}'
    elif m['end']!='tool_calls':why=f"end {m['end']}"
    else:
        try:
            a=json.loads(c[0][1])
            if set(a)!={'path','old','new'}:why='arguments'
            elif Path(a['path']).name!=n+'.py':why='path'
            elif s.count(a['old'])!=1:why=f"passage found {s.count(a['old'])} times"
            elif a['old']==a['new'] or 'def '+f not in a['old']+a['new']:why='wrong passage'
            else:ast.parse(s.replace(a['old'],a['new']))
        except (ValueError,SyntaxError) as e:why=type(e).__name__
    return c,why,t,sec
def tools():
    tot=C.defaultdict(lambda:[0,0.]);copied=0
    for i in range(len(EDITS)):
        x={}
        for s,how,kw in((('0','plain',{}),(ON,'plain',{}),(ON,'streamed',dict(stream=True)),(ON,'sampler',dict(temp=1,top_p=1e-6)))[::1 if i%2 else -1]):
            put(s);off=size();c,why,t,sec=edit(i,**kw);x[s,how]=(c,why);copied+=sum(int(v) for v in re.findall(r'\bcopied=(\d+)',since(off)))
            if how=='plain':tot[s][0]+=t['answer_tokens']-1;tot[s][1]+=sec
        base=x['0','plain'];R.append(dict(i=i,x={' '.join(k):v for k,v in x.items()}))
        for k,v in x.items():need(v[0]==base[0] and v[0],EDITS[i][:2],'call differs from the one without copies or is empty',k)
        print(EDITS[i][:2],'result without copies:',base[1] or 'applies',flush=True)
    good=sum(r['x']['0 plain'][1] is None for r in R);print('greedy edits that apply',good,'of',len(EDITS),{s:round(a/b,1) for s,(a,b) in tot.items()},'tok/s, copies',copied)
    need(good>=len(EDITS)-2,'too few greedy edits apply, the test says little');need(copied>50,'copies not used',copied)
    n=C.Counter();S=[]
    for k in range(32):
        s=(ON,'0')[(k+k//2)%2];put(s);c,why,t,_=edit(k//2%8,.7,think=k>=16);n[s]+=why is None;S.append(dict(set=s,k=k,why=why,calls=c))
    R.extend(S);print('sampled edits that apply, of 16:',dict(n),'reasons',C.Counter((x['set'],x['why']) for x in S if x['why']));need(n[ON]>=12 and n[ON]>=n['0']-2,'sampled edits',dict(n))
def long():
    for size_ in(150000,400000):
        text=words(run,size_);L=text.split('\n');sp=space();h=[]
        for k,(s,at) in enumerate(((ON,2),('0',3),(ON,3),('0',2))):       # one conversation, each passage with and without copies
            b=len(L)*at//4;want='\n'.join(L[b:b+30]);h=h+user((text+'\n\n' if not k else '')+f'Repeat the entries from "{L[b]}" to "{L[b+29]}", both included, exactly as they are, nothing else.')
            put(s);off=size();m,t,sec=ask(h,1000,sp=sp,timeout=900);b=since(off);a=(m['content'] or '').strip();h=h+[dict(role='assistant',content=m['content'])];c=re.findall(r'copy277 mode=3.* rounds=(\d+) copied=(\d+).*kept_copied=(\d+)',b)
            R.append(dict(size=size_,set=s,a=a,want=want,timings=t,copy=c));print(f"[{s}] prompt {t['prompt_tokens']} reused {t['reused']}, {t['answer_tokens']} tokens, {(t['answer_tokens']-1)/sec:.1f} tok/s, rounds, copied, kept {c}",flush=True)
            need(a==want and m['end']=='stop','the passage is not exact',size_,s,k);need(t['reused']==0 if not k else t['reused']>t['prompt_tokens']*.9,'reuse',size_,k,t['reused'])
            need(not c if s=='0' else len(c)==1 and int(c[0][1])>20,'copies',size_,s,c)
def many():
    ctx[0]='64k'
    q=[user('Rename every local variable called x to item and return the complete file, code only.\n\n'+src('bisect')),user(words(run+1,3000)+'\n\nRepeat the first 12 entries exactly.'),user('Write a Python program that prints a calendar of a year. Code only.')];res={}
    for s in('0',ON):
        put(s);one=[ask(m,350,o)[0]['content'] for o,m in enumerate(q)];got=[None]*3;res[s]=one
        def go(o,wait):
            try:time.sleep(wait);got[o]=ask(q[o],350,o)[0]['content']
            except Exception as e:need(False,'client',o,type(e).__name__,e)
        t=[threading.Thread(target=go,args=(o,.7*o)) for o in range(3)];[x.start() for x in t];[x.join() for x in t]
        print(f'[{s}] together as alone',[a==b for a,b in zip(one,got)],flush=True)
        for o in range(3):need(one[o] and got[o]==one[o],'answer beside others',s,o)
    need(res['0']==res[ON],'alone, with and without copies');left=0
    for k in range(6):                       # leave while the answer runs, then ask again
        try:ask(q[k%3],350,k%3,timeout=1.5+k/4)
        except (TimeoutError,urllib.error.URLError) as e:gave_up(e);left+=1
        need(ask(q[k%3],350,k%3)[0]['content']==res[ON][k%3],'answer after leaving',k)
    need(left>=3,'only',left,'clients left early');print('left early',left)
TEXTS=(100,900,2200,3900,9000,20000);LAST='\n\nRepeat the last 15 entries exactly.';STORY='Write story number %d about a river, about 250 words.'
def soak():
    ctx[0]='64k';exact={};put('0','0')           # mode 31 sends FP16 between the cards only for a client that is alone
    for i in range(8):exact['edit',i],why,*_=edit(i);need(why is None,'exact edit',i,why)
    for x in TEXTS:exact['text',x]=ask(user(words(7,x)+LAST),400)[0]['content']
    for x in range(6):exact['new',x]=ask(user(STORY%x),400)[0]['content']
    put(ON);end=[time.time()+30*mins];seen={};n=C.Counter();lock=threading.Lock();t0=time.time();off=size()
    def one(o,r):
        done=0
        try:
            while time.time()<end[0]:
                k=r.randrange(5);key=None
                if k==0:i=r.randrange(8);key=('edit',i);a,why,*_=edit(i,o=o);need(why is None,'edit',i,phase[0],why)
                elif k==1:n_=r.choice(TEXTS);key=('text',n_);a=ask(user(words(7,n_)+LAST),400,o)[0]['content']
                elif k==2:key=('new',r.randrange(6));a=ask(user(STORY%key[1]),400,o)[0]['content']
                elif k==3:a=ask(user('Improve this file and return it completely.\n\n'+src(r.choice(('bisect','fnmatch','colorsys')))),600,o,temp=.8)[0]['content'];need(a,'empty sampled answer')
                else:
                    try:ask(user(words(r.randrange(99),r.choice((500,5000)))+'\n\nSummarize.'),500,o,timeout=r.uniform(1,5))
                    except (TimeoutError,urllib.error.URLError) as e:
                        gave_up(e);n['left']+=1
                    a=None
                with lock:
                    done+=1;n[f'{phase[0]} client {o}']+=1
                    if key:
                        n['compared']+=key in seen
                        if plant[0] and key in seen:plant[0]=False;a=[a]
                        if phase[0]=='three' and a==exact[key]:n['as the exact kernels']+=a!=seen.get(key,a)
                        elif seen.setdefault(key,a)!=a:R.append(dict(key=str(key),a=seen[key],b=a));need(False,'different answer',key)
        except Exception as e:need(False,'client',o,'stopped after',done,type(e).__name__,e);R.append(dict(error=traceback.format_exc()))
        need(time.time()>=end[0],'client',o,'did not work to the end')
    phase=['alone'];one(0,random.Random(run));phase[0]='three';end[0]=time.time()+30*mins
    t=[threading.Thread(target=one,args=(o,random.Random(run*10+o))) for o in range(3)];[x.start() for x in t];[x.join() for x in t]
    print(dict(n),f'{time.time()-t0:.0f} s, copies',sum(int(v) for v in re.findall(r'\bcopied=(\d+)',since(off))));need(n['compared']>=10,'too few repeated requests',n['compared']);need(len(set(k for k in n if 'client' in k))==4,'a client did nothing')
try:dict(short=short,tools=tools,long=long,many=many,soak=soak)[part]()
except BaseException as e:need(False,part,'stopped',type(e).__name__,e);R.append(dict(error=traceback.format_exc()))
finally:
    for f in(C2,F):f.unlink(missing_ok=True)
    Path(out).write_text(json.dumps(dict(missed=BAD,records=R)))
print(part,'PASS' if not BAD else f'FAIL, {len(BAD)} missed');sys.exit(bool(BAD))
