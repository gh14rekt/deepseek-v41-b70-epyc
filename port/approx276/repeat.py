"""Prompts that leave FP16 on purpose, on eight cards. repeat.py RUN_DIR LOG API OUT.json RUN
Needs a build with -DOWN_LAB_FORCE276=1 on a private start. RUN: a number not used before on this start, it separates the spaces.
build/force276 lowers the limit for one admission. Each such prompt must be read twice, first in mode 31, then in mode 0, start once for the
client and give the answer of mode 0. Then: the next prompt is on FP16 again, prompts that wait, a client beside it, a conversation from RAM."""
import sys,json,os,re,time,threading
from pathlib import Path
rd,log,A_,out,run=sys.argv[1:6];run=int(run);ONLY=sys.argv[6] if len(sys.argv)>6 else ''     # 12K, append ...: that case alone
sys.argv=['x','repeat',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
F,L=Path(rd)/'build/mode276',Path(rd)/'build/force276';R=[];bad=[]
def put(f,s):t=f.with_suffix('.new');t.write_text(s);t.chmod(0o644);t.replace(f)
def ok(c,*what):
    if not c:bad.append(what);print('FAILED',*what,flush=True)
def look(b):          # modes: admissions, without those that were put back into the queue
    h=[dict(x.split('=') for x in l.split()) for l in re.findall(r'half276 (arm=.*)',b)]
    return dict(modes=[int(x) for x in re.findall(r'mode276 value=(\d+)\n(?!admit203 defer|elastic234 wait)',b)],redo=len(re.findall(r'redo276 .*counters=0',b)),forced=b.count('force276 id='),ranks=sorted(int(x['card']) for x in h if x['mode']=='31'),
        kept=[int(x) for x in re.findall(r'admit203 input=\d+ reused=(\d+)',b)],
        over=sorted({int(x['card']) for x in h if any(int(x[k]) for k in('act_over','ob_over','oa_over'))}),counted=[sum(int(x[k]) for x in h) for k in('act_over','ob_over','oa_over')])
def force(most,card=-1):put(L,f'{time.time_ns()//1000} {most} {card}')
def ask(name,mode,msgs,space,o=0,mx=48):
    put(F,str(mode));r,w,b=call(o,msgs,mx,f'{277000+run*100+space:015d}');t=r['timings'];c=r['choices'][0]['message']['content'] or ''
    x=dict(name=name,mode=mode,tokens=t['prompt_tokens'],reused=t['reused'],ttft=t['ttft_s'],answer=c,**look(b));R.append(x)
    print(f"{name:26} {x['tokens']:6} tokens, first {x['ttft']:6.2f} s, modes {x['modes']}, read again {x['redo']}, cards {x['over']}, values {x['counted']}",flush=True);return x
try:
    L.unlink(missing_ok=True);n=1000*run;last={}
    for k,(name,tokens,most,card) in enumerate((('2K',2100,100,-1),('5K',5000,1000,3),('12K',12000,200,6),('29K',30000,100,0))):
        if ONLY and name!=ONLY:continue
        m=Conv(n+k,tokens).m;e=ask(name+' exact',0,m,1);p=ask(name+' FP16',31,m,2);ok(p['modes']==[31] and not p['redo'] and not p['over'],name,'plain')
        force(most,card);x=ask(name+f' over {most} card {card}',31,m,3)
        ok(x['modes']==[31,0] and x['redo']==1 and x['forced']==1 and x['over']==(list(range(8)) if card<0 else [card]),name,'repeat')
        ok(x['ranks']==list(range(8)) and x['reused']==0 and not any(x['kept']) and len(x['kept'])==2*(x['tokens']>=8192),name,'eight cards, nothing reused')
        ok(x['answer']==e['answer'] and x['tokens']==e['tokens'],name,'answer of the exact mode')
        y=ask(name+' FP16 again',31,m,4);ok(y['modes']==[31] and not y['redo'] and y['answer']==p['answer'],name,'afterwards');last[name]=(m,e,p,x)
    if ONLY in('','append'):
        # An append right behind its own conversation, so that it runs in spans. A conversation brought back to another place in the pool runs in
        # ordinary tiles, which exchange nothing in FP16. The kept part is read again as well: the answer is that of the whole prompt in mode 0.
        m=Conv(n+2,12000).m;k='Continue. No markdown.';p=ask('12K kept',31,m,16);more=m+[dict(role='assistant',content=p['answer']),dict(role='user',content=text(n+50,lines(4000))+'\n'+k)]
        force(100);x=ask('12K+4K over 100',31,more,16);e=ask('12K+4K exact, whole',0,more,15,1);ok(e['reused']==0 and e['kept']==[0],'append reference reads everything')
        ok(x['modes']==[31,0] and x['redo']==1 and x['answer']==e['answer'],'append')
        ok(x['reused']>11000 and x['kept']==[x['reused'],0] and x['ranks']==list(range(8)),'append kept the first part, the repeat nothing')
    if ONLY:print('PASS' if not bad else f'FAILED {len(bad)}: {bad}');raise SystemExit(bool(bad))
    # A kept conversation of another owner, one that waits, and a short one beside the repeated prompt.
    c=Conv(n+60,6000).m;a=Conv(n+61,30000).m;b=Conv(n+62,5000).m;s=Conv(n+63,300).m
    c1=ask('kept conversation',31,c,5,2);c2=c+[dict(role='assistant',content=c1['answer']),dict(role='user',content='Go on with one more function.')]
    c3=ask('kept, next turn, undisturbed',31,c2,5,2);c0=ask('kept conversation again',31,c,6,2);ok(c0['answer']==c1['answer'],'kept text')
    ea=ask('A exact',0,a,1);pb=ask('B FP16',31,b,2);es=[ask(f'S mode {i}',i,s,7+i//31)['answer'] for i in(0,31)]
    def together(name,want,*jobs):
        got={};off=Path(log).stat().st_size;put(F,'31');force(100)
        def go(k,o,m,mx,wait,sp):
            time.sleep(wait);r,w,_=call(o,m,mx,f'{277000+run*100+sp:015d}');got[k]=r['choices'][0]['message']['content'] or '',r['timings']['ttft_s'],r['timings']['answer_tokens']
        t=[threading.Thread(target=go,args=z) for z in jobs]
        for i in t:i.start()
        for i in t:i.join()
        with open(log,'rb') as f:f.seek(off);z=look(f.read().decode(errors='replace'))
        print(name,z,{k:v[1:] for k,v in got.items()},flush=True)
        ok(len(got)==len(jobs) and z['redo']==1 and z['forced']==1 and z['modes']==want,name);return lambda k:got.get(k,('',))[0]
    v=together('one waits',[31,0,31],('A',0,a,300,0,10),('B',1,b,48,1,11))
    ok(v('A').startswith(ea['answer']),'A: answer of the exact mode');ok(v('B')==pb['answer'],'B: answer of mode 31')
    v=together('one beside',[31,0,0],('A',0,b,1200,0,13),('S',3,s,48,2.5+last['5K'][3]['ttft'],14))
    ok(v('S')==es[0],'S: answer of the exact mode')
    c4=ask('kept, next turn, from RAM',31,c2,6,2);ok(c4['reused']>5000 and c4['answer']==c3['answer'],'kept conversation from RAM')
    print('PASS' if not bad else f'FAILED {len(bad)}: {bad}')
finally:put(F,'31');L.unlink(missing_ok=True);Path(out).write_text(json.dumps(R))
sys.exit(bool(bad))
