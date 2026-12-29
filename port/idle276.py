"""A short fresh prompt next to an idle long conversation, and the return to it. idle276.py LOG API OUT.json  (needs BENCH262, one run per start)
Compare: multi276.py --compare A.json B.json"""
import sys,json,os
log,A_,out=sys.argv[1:4];sys.argv=['x','idle276',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
R={};sp=lambda n:f'{n:015d}'
def ask(name,o,m,mx,s):
    r,w,b=call(o,m,mx,sp(s));t=r['timings'];c=r['choices'][0]['message']['content'] or ''
    R[name]=dict(tokens=t['prompt_tokens'],reused=t['reused'],ttft=t['ttft_s'],answer=c,path=' '.join(re.findall(r'(?:wide262 base=\d+ rows=\d+|suffix195 tiles=\d+ verify=\d+|shelf260 (?:take|put)|relabel260|alone261|borrow95)',b))[:160])
    print(f"{name:>22} {t['prompt_tokens']:7} reused {t['reused']:7} first token {t['ttft_s']:6.2f} wall {w:6.2f} {R[name]['path']}",flush=True);return c
x=Conv(41,100000);m=x.m
for k in range(4):
    a=ask(f'long turn {k}',0,m,48,201);m=m+[dict(role='assistant',content=a),dict(role='user',content=text(4100+k,16)+'\nContinue.')]
    if k<3:ask(f'short {k}',1,Conv(50+k,(2000,1400,3600)[k]).m,48,210+k)
json.dump(R,open(out,'w'),indent=1)
