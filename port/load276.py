"""Mixed load of four users for some minutes. load276.py LOG API OUT.json MINUTES [turns]  (needs BENCH262)
turns: one request at a time, so fresh short prompts find the cards alone and park the others.
Fresh short prompts around the span sizes, long prompts, additions to returning conversations and longer answers, in random order.
A fixed set of short texts comes back again and again in new spaces: every repeat must give the same answer, whatever runs beside it."""
import sys,json,os,threading,time,random,hashlib
log,A_,out,mins=sys.argv[1:5];turns=threading.Lock() if 'turns' in sys.argv[5:] else None;sys.argv=['x','load276',log,'none',A_]
exec(open(os.environ['BENCH262']).read().split("def want(x)")[0])
END=time.time()+60*float(mins);lock=threading.Lock();rows=[];seen={};bad=[];count=[0]
def ask(o,kind,key,m,mx,sp):
    t0=time.time()
    try:
        if turns:
            with turns:r,w,_=call(o,m,mx,f'{sp:015d}')
        else:r,w,_=call(o,m,mx,f'{sp:015d}')
        t=r['timings'];c=r['choices'][0]['message']['content'] or '';h=hashlib.sha256(c.encode()).hexdigest()
    except Exception as x:
        with lock:bad.append(('error',kind,key,repr(x)[:200]))
        time.sleep(2);return None
    with lock:
        rows.append(dict(at=round(t0,1),user=o,kind=kind,key=key,tokens=t['prompt_tokens'],reused=t['reused'],ttft=round(t['ttft_s'],3),wall=round(w,3),answer=t['answer_tokens'],hash=h[:16]))
        if key is not None and seen.setdefault(key,h)!=h:bad.append(('answer',kind,key,o))
    return c
FIX=[Conv(700+i,n).m for i,n in enumerate((350,900,1350,1500,1800,2100,2500,2900,3400,3800,4300,6000))]
def user(o):
    r=random.Random(100+o);talk=None;n=0;s=0
    while time.time()<END:
        with lock:count[0]+=1;s=300000+count[0]
        x=r.random()
        if x<.55:
            i=r.randrange(len(FIX));ask(o,'short',i,FIX[i],64,s)
        elif x<.62:ask(o,'long',None,Conv(5000+count[0],r.choice((12000,30000,60000))).m,64,s)
        elif x<.70:ask(o,'write',None,Conv(6000+count[0],r.choice((800,2000))).m,900,s)
        else:
            if talk is None or n>8:talk,n=(Conv(7000+count[0],r.choice((1500,3000,9000,25000))).m,s),0
            m,sp=talk;c=ask(o,'talk',None,m,200,sp)
            if c is None:talk=None;continue
            talk=(m+[dict(role='assistant',content=c),dict(role='user',content=text(8000+count[0],r.choice((8,16,60,220)))+'\nContinue.')],sp);n+=1
        time.sleep(r.choice((0,0,0,1,4,10)))
T=[threading.Thread(target=user,args=(o,)) for o in range(4)]
for t in T:t.start()
while any(t.is_alive() for t in T):
    time.sleep(30)
    with lock:print(time.strftime('%T'),'requests',len(rows),'repeats',sum(x['key'] is not None for x in rows)-len(seen),'bad',len(bad),flush=True);json.dump(dict(rows=rows,bad=bad),open(out,'w'))
json.dump(dict(rows=rows,bad=bad),open(out,'w'));print('done',len(rows),'bad',bad[:5])
