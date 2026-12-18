"""基于角色和日期的条款索引。兼容 SQLite-vec 和无扩展的精确向量检索。"""
from collections import Counter
from functools import lru_cache
import math,re,json,sqlite3,csv
from lookup_data import P,connect
G=json.loads((P/'glossary.json').read_text(encoding='utf8'))
D=[]
for line in (P/'policies.txt').read_text(encoding='utf8').splitlines():
    if not line:continue
    if line.startswith('Q'):
        group,title,version,date,role=line.split('|')
    else:
        num,label,text=line.split('|')
        D.append(dict(id=group+'-'+num,group=group,title=title,version=version,date=date,role=role,label=label,text=text))
with (P/'cases.psv').open(encoding='utf8') as f:
    cases=list(csv.DictReader(f,delimiter='|'))
db=connect()
vendors=[dict(r) for r in db.execute((P/'rank.sql').read_text(encoding='utf8'),dict(begin=1,cut=13,end=25,d=0))]
db.close()
def tokens(s,n=2):
    return [v for w in re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]+',s.lower())
            for v in ([w] if w.isascii() else [w[i:i+n] for i in range(len(w)-n+1)])]
def words(s):
    return tokens(s)+tokens(s,1)
def visible(role,day):
    latest={}
    for d in D:
        if d['date']<=day:latest[d['group']]=max(latest.get(d['group'],''),d['date'])
    return [d for d in D if latest.get(d['group'])==d['date'] and d['role'] in ('公开',role)]
def sparse(counter,idf):
    v={k:(1+math.log(n))*idf[k] for k,n in counter.items() if k in idf}
    z=math.sqrt(sum(t*t for t in v.values())) or 1
    return {k:x/z for k,x in v.items()}
@lru_cache(16)
def index(role,day):
    docs=visible(role,day)
    raw=[' '.join([x['label'],x['label'],x['title'],x['text']]) for x in docs]
    B=[Counter(tokens(s)) for s in raw]
    V=[Counter(words(s)) for s in raw]
    df=lambda seq:Counter(k for c in seq for k in c)
    idf={k:math.log((1+len(raw))/(1+n))+1 for k,n in df(V).items()}
    return docs,B,df(B),idf,[sparse(c,idf) for c in V]
def cosine(V,q,idf,use_vec):
    if not use_vec or not q:
        return [sum(v.get(k,0)*t for k,t in q.items()) for v in V]
    import sqlite_vec
    db=sqlite3.connect(':memory:')
    try:
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        blob=lambda v:sqlite_vec.serialize_float32([v.get(k,0.) for k in idf])
        db.execute(f'CREATE VIRTUAL TABLE parts USING vec0(v float[{len(idf)}] distance_metric=cosine)')
        db.executemany('insert into parts(rowid,v) values(?,?)',[(i+1,blob(v)) for i,v in enumerate(V)])
        scores=dict(db.execute('select rowid,distance from parts where v match ? and k=?',(blob(q),len(V))))
        return [1-scores[i+1] for i in range(len(V))]
    finally:db.close()
def lookup(q):
    name='停工时长' if re.search('停工|停机|downtime',q) else '缺陷件数' if re.search('缺陷件数|多少件缺陷|缺陷数',q) else ''
    if not name:return
    key,unit=('mins','分钟') if name=='停工时长' else ('qty','件')
    hits=[x for x in vendors if re.search('(?<![a-z0-9])'+re.escape(x['vendor'].lower())+'(?![a-z0-9])',q)]
    if not hits and not re.search('前五|前5|最多|排名第一',q):return
    if not re.search('2013|2014',q):return 'ASK','请指定 2013 年或 2014 年。'
    year='2014' if '2014' in q else '2013'
    if len(hits)>1:return 'ASK','请核对供应商编号。'
    if hits:
        x=hits[0]
        if year=='2014' and not x['seen']:return 'NONE','该年度无记录。'
        v=x[key+('2' if year=='2014' else '')]
        return 'DATA',f"{x['vendor']}（编号 {x['vid']}）{year} 年{name}为 {v:,} {unit}。"
    if year=='2014':return 'NONE','只提供 2013 年全量排名。'
    items=sorted(vendors,key=lambda x:x['r'+key[0]])[:5 if '前' in q else 1]
    return 'DATA',year+' 年'+name+'排名为 '+'、'.join(x['vendor'] for x in items)+'。'
def ask(q,role='公开',day='2026-12-15',mode='vector',use_vec=True,threshold=.25):
    q=q.strip().lower()
    def ret(choice,answer,hits=None):return dict(choice=choice,answer=answer,hits=hits or [])
    exp=q+' '+' '.join(v for k,v in G.items() if k in q)
    if role!='采购' and re.search('折扣|结算|索赔|账期|扣款|折让',exp):return ret('DENY','该主题限采购角色查阅。')
    if re.search('罚款|赔偿金额|损失金额|运费|银行账|电话|手机号|成本价|身份证',q):return ret('NONE','资料未提供该信息。')
    info=lookup(q)
    if info:return ret(*info)
    if re.search('缺陷率.{0,4}(最高|最低|排名)',q):return ret('NONE','缺少同期实收总件数，无法排序。')
    docs,B,df,idf,V=index(role,day)
    if not docs:return ret('NONE','尚无生效规程。')
    n=len(docs)
    mean=sum(sum(c.values()) for c in B)/n
    b=[sum(math.log(1+(n-df[k]+.5)/(df[k]+.5))*c[k]*2.2/(c[k]+1.2*(.25+.75*sum(c.values())/mean)) for k in set(tokens(q)) if c[k]) for c in B]
    v=cosine(V,sparse(Counter(words(exp)),idf),idf,use_vec)
    def rank(a):return sorted([i for i,t in enumerate(a) if t>1e-6],key=lambda i:-round(a[i],6))[:8]
    rb,rv=rank(b),rank(v)
    fusion=Counter()
    for ranking in [rb,rv]:
        for i,j in enumerate(ranking):fusion[j]+=1/(11+i)
    order=rb if mode=='bm25' else rv if mode=='vector' else sorted(fusion,key=lambda i:(-fusion[i],-round(v[i],6),i))
    hits=[dict(**docs[i],bm=round(b[i],3),cos=round(v[i],4),rrf=round(fusion[i],5)) for i in order[:3]]
    if not hits or (v[order[0]]<threshold and b[order[0]]<3):return ret('NONE','没有足够依据，请补充对象或工序。',hits)
    return ret(hits[0]['id'],hits[0]['text'],hits)

def evaluate(mode='vector',split='test',use_vec=True,threshold=.25):
    result=[]
    for c in cases:
        if c['split']!=split:continue
        r=ask(c['question'],c['role'],mode=mode,use_vec=use_vec,threshold=threshold)
        ids=[h['id'] for h in r['hits']]
        rank=ids.index(c['gold'])+1 if c['gold'] in ids else 0
        ok=r['choice']==c['gold'] and c['expect'] in r['answer'].replace(' ','')
        result.append(dict(**c,actual=r['choice'],rank=rank,passed=ok,top=' / '.join(ids),answer=r['answer']))
    return result
if __name__=='__main__':
    for m in ['vector','bm25','hybrid']:
        rows=evaluate(m)
        print(m,len(rows),sum(x['passed'] for x in rows),[x['question'] for x in rows if not x['passed']])
        with (P/(m+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
