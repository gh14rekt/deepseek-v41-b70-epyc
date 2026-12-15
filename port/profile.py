"""Generate Steve's tables from actual GGUF tensor offsets and verify the ABI."""
import argparse
import json, struct, math, sys, collections
from pathlib import Path
base=Path(__file__).resolve().parents[1]
src=base/'engine'
if not __debug__:raise SystemExit("Require assertions")
parser=argparse.ArgumentParser()
parser.add_argument("root",type=Path)
parser.add_argument("--version",choices=["1017","1214"],default="1214")
parser.add_argument("--headers",type=Path,help="Use flat GGUF prefixes for a geometry check only. Never write runnable profiles.")
args=parser.parse_args()
new=args.version=="1214"
out=base/("port/profile1214" if new else "port/profile")
root=args.root.resolve()
manifest=json.loads((base/("port/manifest1214.json" if new else "port/manifest.json")).read_bytes())
assert len(manifest["files"])==10
types={0:('F32',1,4),8:('Q8_0',32,34),39:('MXFP4',32,17),30:('BF16',1,2),43:('MXFP8',32,33)}
def reader(f):
 def num(t):
    return struct.unpack('<'+t,f.read(struct.calcsize('<'+t)))[0]
 def string():
    n=num('Q'); assert n<16<<20
    return f.read(n).decode(errors='replace')
 def val(t):
    if t==8:return string()
    if t==9:
        item,count=num('I'),num('Q');assert count<1000000
        return [val(item) for _ in range(count)]
    return num('BbHhIif?xxQqd'[t])
 assert f.read(4)==b'GGUF' and num('I')==3
 n,m=num('Q'),num('Q')
 assert n<10000 and m<4096
 meta={string():val(num('I')) for i in range(m)}
 rows=[]
 for _ in range(n):
    k=string(); shape=[num('Q') for _ in range(num('I'))]; ty,off=num('I'),num('Q')
    _,block,size=types[ty];assert shape[0]%block==0 and 1<=len(shape)<=3
    rows.append((k,shape,ty,off,math.prod(shape)//block*size))
 start=(f.tell()+31)//32*32
 return meta,rows,start
def tab(p):return [i.split() for i in (src/p).read_text().splitlines()]
tags={v[0]:v[-1] for v in tab('planning/dsv41-fixtures/data/dsv41-directory.tsv')}
original={v[1]:v for v in tab('profiles/dsv41-iq2xxs/placement.tsv')}
draft={v[1]:v for v in tab('profiles/dspark-q8/placement.tsv')}
def save(name,lines):
 data=''.join(' '.join(map(str,line))+'\n' for line in lines)
 if args.headers:return
 out.mkdir(exist_ok=True)
 (out/name).write_text(data)
seen=set();place=[];shards=[];directory=[];types_seen=collections.Counter();dr=[];dplace=[];total=0
for i,j in enumerate(manifest['files']):
 path=root/j['name']
 if args.headers and not path.exists():path=args.headers.resolve()/path.name
 assert path.resolve()==path and path.is_file()
 if not args.headers:assert path.stat().st_size==j['size']
 with path.open('rb') as f:meta,rows,start=reader(f)
 if i==0:target=meta
 if i==9:side=meta
 else:
    assert meta['split.no']==i and meta['split.count']==9
    shards.append((path.name,'/weights/'+j['name'],start))
 end=0
 for k,shape,ty,off,size in sorted(rows,key=lambda a:a[3]):
    assert off==(end+31)//32*32 and start+off+size<=j['size'],(k,off,end)
    end=off+size
    if i==9:
        r=draft['dsp.'+k];assert [ty,size]==[int(r[3]),int(r[5])] and shape==list(map(int,r[9:])),(r,k,shape)
        if not new:assert start+off==int(r[4])
        dplace.append([path.name,r[1],r[2],ty,start+off,size,*r[6:]])
        dr.append(k);continue
    assert k in tags and k not in seen,k
    seen.add(k);types_seen[ty]+=1;total+=size
    directory.append([k,types[ty][0],','.join(map(str,shape)),size,tags[k]])
    if k=='per_layer_token_embd.weight':
        assert (i,start,off,ty,shape,size)==(7,192,0,8 if new else 43,[256,768022850],768022850*(272 if new else 264))
        continue
    r=original[k];assert shape==list(map(int,r[9:])),(r,shape)
    if r[2]=='routed_experts':assert ty==39 and shape[-1]==384
    else:assert ty in (0,8)
    place.append([path.name,k,r[2],ty,off,size,*r[6:]])
 assert (not rows and 0<=start-j['size']<32) or start+end<=j['size']<=start+end+31,(path,start,end,j['size'])
assert seen==set(tags) and len(dr)==len(set(dr))==78 and types_seen[39]==120
assert target['general.architecture']=='deepseek41' and side['general.architecture']=='dflash'
for k in ['tokenizer.ggml.tokens','tokenizer.ggml.merges','tokenizer.ggml.pre']:
 assert target[k]==side[k],k
prep=(base/'data/dsv41-reference/engram_prep.bin').read_bytes()
assert struct.pack('<129280i',*target['deepseek41.engram.token_map'])==prep[:129280*4]
print('geometry',len(seen),types_seen,'draft',len(dr),'prep',len(prep),'bytes',total)
primes=target['deepseek41.ple.head_vocab_sizes']
off=target['deepseek41.ple.head_offsets']
assert target['deepseek41.ple.layers']==[1,14] and len(primes)==len(off)==48
assert sum(primes)==768022850 and sum(primes[:24])==off[24]==384006168
assert off==[sum(primes[:i]) for i in range(48)]
assert struct.pack('<106q',*primes,*off[:24],*(x-off[24] for x in off[24:]),
    *target['deepseek41.ple.layer_multipliers'],target['deepseek41.engram.pad_token_id'],
    target['deepseek41.engram.compressed_vocab_size'])==prep[129280*4:]
v=target['tokenizer.ggml.tokens']
assert [v[i] for i in (0,128803,20,13,20,31,128804,128822)]==['<｜begin▁of▁sentence｜>','<｜User｜>','2','+','2','=','<｜Assistant｜>','</think>']
tokens=[v[int(i)] for i in (base/'port/mul.txt').read_text().split()]
assert ''.join(tokens).replace('Ġ',' ')=='<｜begin▁of▁sentence｜><｜User｜>What is 23 times 17? Answer with only the integer.<｜Assistant｜></think>'
assert v[23005]=='391' and v[1]=='<｜end▁of▁sentence｜>'
save('shards.tsv',shards);save('placement.tsv',place);save('directory.tsv',directory)
if new:save('draft.tsv',dplace)
print('checked',args.version,'headers only' if args.headers else 'complete file geometry','draft first byte',dplace[0][4])
