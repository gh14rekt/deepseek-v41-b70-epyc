"""First token of short fresh prompts on a running private worker. short276.py LOG API OUT.json [load]
Needs BENCH262 and one start per run: every prompt has its own first line, so nothing may be reused. The same texts on every engine, greedy.
Compare two results: short276.py --compare A.json B.json
load: long prompts first (12K, 29K, 116K), to check the cards and to compare with earlier releases."""
import sys,json,os,statistics as st
if sys.argv[1]=='--compare':
    a,b=(json.load(open(f)) for f in sys.argv[2:4]);bad=0
    for k in a:
        x,y=a[k],b[k];assert x['tokens']==y['tokens'],('prompt lengths differ',k)
        same=x['answers']==y['answers'];bad+=not same;t,u=st.mean(x['ttft']),st.mean(y['ttft'])
        print(f"{k:>7} {t:7.2f} -> {u:7.2f} s {100*(u/t-1):+6.1f}%  n={len(x['ttft'])}/{len(y['ttft'])}  answers {'equal' if same else 'DIFFER'}")
    sys.exit(bad>0)
log,A_,out=sys.argv[1:4];load='load' in sys.argv[4:];sys.argv=['x','short276',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
sys.path.insert(0,A_);import server;T_=server.Tokenizer(cfg['tokhelper'],cfg['gguf'],cfg['libdir']);enc=lambda c:len(T_.encode(c.encode()))
R={};PAD=0
def ask(name,msgs,mx,rep):
    r,w,b=call(0,msgs,mx,'9'*15);t=r['timings'];assert t['reused']==0,('reused',name,t)
    d=R.setdefault(name,dict(tokens=[],ttft=[],answers=[],path=[]));d['tokens'].append(t['prompt_tokens']);d['ttft'].append(t['ttft_s']);d['answers'].append(r['choices'][0]['message']['content'] or '')
    d['path'].append(' '.join(re.findall(r'(?:wide262 base=\d+ rows=\d+|suffix195 tiles=\d+ verify=\d+|tail245 visits=\d+ verify=\d+)',b)));return t
def fresh(n,i):
    body=text(9600,max(1,int(n*.9/18.6)));q='\nContinue with the next entries.';m=[dict(role='system',content=f'Archive assistant {n} {i}.'),dict(role='user',content='')]
    m[1]['content']=body+' river'*max(0,n-PAD-enc(body+q)-enc(m[0]['content']))+q;return m
if load:
    for name,seed,n in(('12K',9210,12000),('29K',9310,30000),('116K',9710,120000)):ask(name,Conv(seed,n).m,16,0)
t=ask('warm',fresh(3000,99),1,0);PAD=t['prompt_tokens']-3000;R.clear() if not load else R.pop('warm')
N=(300,500,760,1024,1300,1536,2048,2700,3400,4095,4096,4352)
for i in range(3):
    for n in(N if i%2==0 else N[::-1]):ask(str(n),fresh(n,i),24,i)
json.dump(R,open(out,'w'),indent=1)
for k,d in R.items():print(f"{k:>7} tokens {sorted(set(d['tokens']))} first token {[round(x,2) for x in d['ttft']]} {d['path'][0]}")
