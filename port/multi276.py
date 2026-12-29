"""Short fresh prompts around the threshold, next to other users, and in restored conversations. multi276.py LOG API OUT.json
Needs BENCH262 and one start per run. Greedy. Every text runs alone and next to others, in different spaces, and must give one answer.
Compare two engines: multi276.py --compare A.json B.json"""
import sys,json,os,threading,time
if sys.argv[1]=='--compare':
    a,b=(json.load(open(f)) for f in sys.argv[2:4]);bad=0
    for k in sorted(set(a)|set(b)):
        if k not in a or k not in b:print('only in one',k);bad+=1;continue
        x,y=a[k],b[k];same=x['answer']==y['answer'] and x['tokens']==y['tokens'];bad+=not same
        print(f"{k:>24} {x['tokens']:6} reused {x['reused']}/{y['reused']} {x['ttft']:6.2f} -> {y['ttft']:6.2f} s {'equal' if same else 'DIFFER'}  {y['path']}")
    print('differ:',bad);sys.exit(bad>0)
log,A_,out=sys.argv[1:4];sys.argv=['x','multi276',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
sys.path.insert(0,A_);import server;T_=server.Tokenizer(cfg['tokhelper'],cfg['gguf'],cfg['libdir']);enc=lambda c:len(T_.encode(c.encode()))
R={};PAD=0;space=lambda n:f'{n:015d}'
def ask(name,o,msgs,mx,sp,alone=True):
    r,w,b=call(o,msgs,mx,space(sp));t=r['timings'];c=r['choices'][0]['message']['content'] or ''
    p=' '.join(re.findall(r'(?:wide262 base=\d+ rows=\d+|suffix195 tiles=\d+ verify=\d+|tail245 visits=\d+)',b)) if alone else ''
    R[name]=dict(tokens=t['prompt_tokens'],reused=t['reused'],ttft=t['ttft_s'],answer=c,path=p);return c
def fresh(n,i):
    body=text(9800+i,max(1,int(n*.9/18.6)));q='\nContinue with the next entries.';m=[dict(role='system',content=f'Archive assistant {n} {i}.'),dict(role='user',content='')]
    m[1]['content']=body+' river'*max(0,n-PAD-enc(body+q)-enc(m[0]['content']))+q;return m
def together(jobs):
    e=[]
    def run(j):
        try:ask(*j,alone=False)
        except Exception as x:e.append((j[0],repr(x)[:200]))
    t=[threading.Thread(target=run,args=(j,)) for j in jobs]
    for x in t:x.start()
    for x in t:x.join()
    assert not e,e
ask('warm',0,fresh(3000,99),1,90);PAD=R.pop('warm')['tokens']-3000
for n in(1279,1280,1281,1282,1408,1409,3999,4095):ask(f'edge {n}',0,fresh(n,1),24,91)
P={k:fresh(k,2) for k in(1300,2048,2700,3900)}
for k,m in P.items():ask(f'{k} alone',0,m,120,92)
together([(f'{k} burst',i,m,120,100+i) for i,(k,m) in enumerate(P.items())])
D=[dict(role='system',content='Archive assistant long.'),dict(role='user',content=text(77,60)+'\nWrite a long, commented Python program that parses these entries. Code only.')]
ask('writer alone',3,D,700,93)
w=threading.Thread(target=lambda:ask('writer next',3,D,700,110,False));w.start();time.sleep(3)
for i,(k,m) in enumerate(P.items()):ask(f'{k} beside a writer',i%3,m,120,120+i,False)
w.join()
# Three short conversations take turns: each return follows a fresh short prompt of somebody else.
C=[fresh(n,3) for n in(1500,2600,3800)]
for turn in range(3):
    for i,m in enumerate(C):
        a=ask(f'talk {i} turn {turn}',i,m,160,130+i);m+= [dict(role='assistant',content=a),dict(role='user',content=text(500+10*i+turn,40)+'\nContinue.')]
for i,m in enumerate(C):ask(f'talk {i} whole, fresh',i,m[:-2],160,140+i)
bad=[k for k in P if len({R[f'{k} {s}']['answer'] for s in('alone','burst','beside a writer')})>1]+[i for i in range(3) if R[f'talk {i} turn 2']['answer']!=R[f'talk {i} whole, fresh']['answer']]
if R['writer alone']['answer']!=R['writer next']['answer']:bad.append('writer')
json.dump(R,open(out,'w'),indent=1)
for k,d in R.items():print(f"{k:>24} {d['tokens']:6} reused {d['reused']:6} first token {d['ttft']:6.2f} {d['path']}")
print('answers that depend on the company:',bad)
