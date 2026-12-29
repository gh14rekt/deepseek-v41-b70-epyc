"""First token of an addition of about 3,900 tokens to a kept conversation of about 29,000, for several values of mode276 on one start.
append.py RUN_DIR LOG API OUT.json MODES RUN PAIRS   Each mode keeps a conversation of its own; the text and the answer in the history are the same."""
import sys,json,os,statistics as st
rd,log,A_,out,modes,run,pairs=sys.argv[1:8];M=[int(x) for x in modes.split(',')];run,pairs=int(run),int(pairs);sys.argv=['x','append',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
F=Path(rd)/'build/mode276';F.unlink(missing_ok=True);R=[]
def ask(o,m,msgs,mx):
    F.write_text(str(m));F.chmod(0o644);r,w,b=call(o,msgs,mx,f'{276000+run*100+m:015d}')
    assert re.findall(r'mode276 value=(\d+)',b)==[str(m)];return r['choices'][0]['message']['content'] or '',r['timings']
try:
    for i in range(pairs):
        for m in M[i%len(M):]+M[:i%len(M)]:
            c=Conv(9600+i+100*run,30000);a,t=ask(m%4,m,c.m,8);had=t['prompt_tokens']
            q=c.m+[dict(role='assistant',content=a),dict(role='user',content=text((9600+i)*1000+run,lines(4000))+'\nContinue.')]
            b,u=ask(m%4,m,q,24);R.append(dict(i=i,mode=m,first=t['ttft_s'],tokens=u['prompt_tokens'],reused=u['reused'],ttft=u['ttft_s'],had=had,answers=[a,b]));assert u['reused']>=.9*had,u
    b=st.mean(r['ttft'] for r in R if r['mode']==M[0])
    for m in M:x=[r for r in R if r['mode']==m];y=st.mean(r['ttft'] for r in x);print(f"mode {m}: addition {y:.3f} s {100*(y/b-1):+.1f}%, {x[0]['tokens']-x[0]['reused']} new tokens, fresh {st.mean(r['first'] for r in x):.2f} s")
finally:F.unlink(missing_ok=True);Path(out).write_text(json.dumps(R))
