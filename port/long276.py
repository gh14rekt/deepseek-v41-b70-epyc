"""long276.py LOG API OUT.json: three different 116K prompts, first token each, no reuse."""
import sys,json,os
log,A_,out=sys.argv[1:4];sys.argv=['x','long276',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
R=[]
for seed in(9711,9712,9713):
    r,w,b=call(0,Conv(seed,120000).m,16,'9'*15);t=r['timings'];assert t['reused']==0
    R.append(dict(tokens=t['prompt_tokens'],ttft=t['ttft_s'],answer=r['choices'][0]['message']['content']));print(R[-1]['tokens'],round(t['ttft_s'],2),flush=True)
json.dump(R,open(out,'w'),indent=1)
