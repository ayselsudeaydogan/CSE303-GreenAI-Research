"""Run at project root with .venv/bin/python research/audit_source.py."""
import hashlib, json, pathlib, collections
import pyarrow.parquet as pq
root=pathlib.Path('.cache/assets')
def digest(data):
    return hashlib.sha256(data).hexdigest()
def read(split):
    path,=(root/'imdb/plain_text').glob(split+'-*.parquet')
    t=pq.read_table(path,use_threads=False)
    rows=collections.defaultdict(list)
    for i,(x,y) in enumerate(zip(t['text'],t['label'])):
        rows[digest(x.as_py().encode('utf-8'))].append((i,y.as_py()))
    print(split,path.name,digest(path.read_bytes()),len(t),len(rows),dict(collections.Counter(t['label'].to_pylist())))
    print('conflicting text groups',sum(len(set(y for i,y in group))>1 for group in rows.values()))
    return rows
a,b=map(read,['train','test'])
overlap=a.keys() & b.keys()
print('shared texts',len(overlap),'train rows',sum(len(a[k]) for k in overlap),'test rows',sum(len(b[k]) for k in overlap))
print('eligible unique train labels',dict(collections.Counter(v[0][1] for k,v in a.items() if k not in b and len(set(y for i,y in v))==1)))
for m in ['bert','distilbert','albert']:
    config=(root/m/'config.json').read_bytes()
    c=json.loads(config)
    d=c.get('dim',c.get('hidden_size'))
    f=c.get('hidden_dim',c.get('intermediate_size'))
    l=c.get('n_layers',c.get('num_hidden_layers'))
    print(m,digest(config),d,f,l,c.get('num_hidden_groups',l))
    for s in [96,128]:
        attn=2*s*s*d
        total=4*s*d*d+attn+2*s*d*f
        print('length',s,'block MACs',total,'stack MACs',l*total,'pairwise share',attn/total)
