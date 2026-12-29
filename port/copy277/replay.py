"""What other settings would have given, from a run in mode 1 of a test build (OWN_LAB_TRACE277). replay.py OUT.json
Each answer is replayed with its own token numbers: a copy is kept exactly as far as it agrees with the answer. A draft round is known where the run
had one; between those places the nearest earlier draft round of the same answer is used, so the draft side is an estimate and the copy side is exact."""
import sys,json,statistics as st
R=[r for r in json.load(open(sys.argv[1])) if r['set'][0]=='1' and r['rounds']];W=8
def parse(l):
    d=dict(x.split('=',1) for x in l.split());num=lambda s:[int(v) for v in s.split(',') if v]
    return dict(match=int(d['match']),agree=int(d['agree']),dwidth=int(d['dwidth']),keep=int(d['keep']),ids=num(d['ids']),copy=num(d['copy']),ns=int(d['ns']),find=int(d['find_ns']),draft=int(d['draft_ns']))
X=[(r['kind'],[parse(l) for l in r['rounds']]) for r in R]
ms={}
for _,q in X:
    for a in q:ms.setdefault(a['dwidth'],[]).append(a['ns']/1e6)
print('round ms by width:',{k:(len(v),round(st.median(v),1),round(st.mean(v),1)) for k,v in sorted(ms.items())},'draft ms',round(st.median(a['draft']/1e6 for _,q in X for a in q),2),'lookup us median, max',round(st.median(a['find']/1e3 for _,q in X for a in q)),round(max(a['find']/1e3 for _,q in X for a in q)))
print('kept by the draft and by the copy at the same places, by match length')
B=[(0,3),(4,5),(6,7),(8,11),(12,19),(20,39),(40,999)];rows={b:[] for b in B}
for kind,q in X:
    text=[t for a in q for t in a['ids']];at=0
    for a in q:
        end=at+len(a['ids'])           # the anchor is the token before this place
        k=1
        while a['copy'] and k<W and at+k<=len(text) and a['copy'][k-1]==text[at+k-1]:k+=1
        if at+W<=len(text):rows[next(b for b in B if b[0]<=a['match']<=b[1])].append((a['keep'],k,a['dwidth'],a['agree']))
        at=end
for b,v in rows.items():
    if v:
        n=[x for x in v if x[2]<8 and x[3]>=2]
        print(f'match {b[0]:3}-{b[1]:3}: {len(v):5} rounds, draft keeps {st.mean(x[0] for x in v):.2f}, copy {st.mean(x[1] for x in v):.2f}'+(f'; narrow draft that agrees with 2 copied tokens: {len(n)} rounds, draft {st.mean(x[0] for x in n):.2f}, copy {st.mean(x[1] for x in n):.2f}' if n else ''))
