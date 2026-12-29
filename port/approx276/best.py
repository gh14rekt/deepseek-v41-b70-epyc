"""best.py LOG   per shape: the engine's time, the fastest variants, and the error"""
import re,sys,collections as C
D=C.defaultdict(list)
for l in open(sys.argv[1]):
    m=re.match(r'(\w+)\s+T(\d+)\s+(.+?)\s+([\d.]+) us \(min [\d.]+\)\s+rel error (\S+)\s+worst/\|sum\| (\S+)\s+stray (\d+)',l)
    if m:D[m[1],m[2]].append((float(m[4]),m[3].strip(),m[5],int(m[7])))
for k,v in D.items():
    e=next(x for x in v if x[1].startswith('269'));o=sorted(x for x in v if x is not e and not x[1].startswith('pack'))
    assert all(x[3]==0 for x in o+[e]),k
    p=[x[0] for x in v if x[1].startswith('pack')]
    print(f'{k[0]:5} T{k[1]:4} engine {e[0]:6.1f}  pack {p}  '+'  '.join(f'{n} {t:.1f}' for t,n,_,_ in o[:7])+f'  ({e[0]/o[0][0]:.2f}x, error {o[0][2]})')
