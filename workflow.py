"""LangGraph for reference-based supplier QA. All models run locally."""
import math, re, time, sqlite3
from typing import TypedDict
from collections import Counter
from functools import lru_cache
from threading import RLock
import numpy as np
from langgraph.graph import StateGraph,START,END
import engine
import neural

INFER=RLock()
class State(TypedDict,total=False):
    q:str
    role:str
    day:str
    generate:bool
    threshold:float
    choice:str
    answer:str
    hits:list
    fused:list
    trace:list
    draft:str
    reason:str
    quote:str
    tokens:int
    status:str
    top:dict
    scores:dict

def document(d):
    return d['title']+' / '+d['label']+' '+d['text']

@lru_cache(1)
def matrix():
    return neural.encode([document(d) for d in engine.D])

def route(s):
    q=s['q'].strip().lower()
    exp=q+' '+' '.join(v for k,v in engine.G.items() if k in q)
    if s['role']!='采购' and re.search('折扣|结算|索赔|账期|扣款|折让',exp):
        return dict(choice='DENY',answer='该主题限采购角色查阅。',status='restricted')
    if re.search('罚款|赔偿金额|损失金额|运费|银行账|电话|手机号|成本价|身份证',q):
        return dict(choice='NONE',answer='资料未提供该信息。',status='abstain')
    if re.search('缺陷率.{0,4}(最高|最低|排名)',q):
        return dict(choice='NONE',answer='缺少实收总件数，不能比较缺陷率。',status='abstain')
    if engine.lookup(q) is not None:return dict(choice='SQL')
    if not engine.visible(s['role'],s['day']):return dict(choice='NONE',status='abstain',answer='尚无有效条款。')
    return dict(choice='SEARCH')

def data(s):
    action,answer=engine.lookup(s['q'].strip().lower())
    return dict(choice=action,answer=answer,status='data' if action=='DATA' else 'clarify')

def retrieve(s):
    import sqlite_vec
    docs,B,df,*_=engine.index(s['role'],s['day'])
    q=s['q'].strip().lower()
    exp=q+' '+' '.join(v for k,v in engine.G.items() if k in q)
    avg=sum(sum(c.values()) for c in B)/len(B)
    bm=[sum(math.log(1+(len(B)-df[k]+.5)/(df[k]+.5))*c[k]*2.2/
        (c[k]+1.2*(.25+.75*sum(c.values())/avg)) for k in sorted(set(engine.tokens(q))) if c[k]) for c in B]
    vecs=matrix()
    # Only insert the current version of visible clauses into the candidate space.
    db=sqlite3.connect(':memory:')
    try:
        db.enable_load_extension(True);sqlite_vec.load(db);db.enable_load_extension(False)
        db.execute('create virtual table parts using vec0(v float[1024] distance_metric=cosine)')
        db.executemany('insert into parts(rowid,v) values(?,?)',
            [(j+1,vecs[engine.D.index(d)].tobytes()) for j,d in enumerate(docs)])
        query=neural.encode([exp.strip()])[0].tobytes()
        dist=dict(db.execute('select rowid,distance from parts where v match ? and k=?',(query,len(docs))))
        cos=[1-dist[i+1] for i in range(len(docs))]
    finally:db.close()
    ranks=lambda values:sorted(range(len(values)),key=lambda i:-values[i])
    dense=ranks(cos)[:8];lex=[i for i in ranks(bm) if bm[i]>0][:8]
    rrf=Counter()
    for rank in [dense,lex]:
        for pos,i in enumerate(rank,1):rrf[i]+=1/(10+pos)
    order=sorted(rrf,key=lambda i:(-rrf[i],-cos[i],i))[:6]
    ids=lambda rank:[docs[i]['id'] for i in rank]
    hits=[dict(**docs[i],cos=round(cos[i],5),bm=round(bm[i],4),rrf=round(rrf[i],6),before=p)
          for p,i in enumerate(order,1)]
    return dict(hits=hits,fused=ids(order),scores={'bge':ids(dense),'bm25':ids(lex),'rrf':ids(order)})

def rerank(s):
    hits=s['hits']
    logits=neural.encode([(s['q'],document(d)) for d in hits],pair=True)
    regraded=[dict(**h,logit=round(float(z),5)) for h,z in zip(hits,logits)]
    regraded.sort(key=lambda d:-d['logit'])
    return dict(hits=regraded,top=regraded[0],scores={**s['scores'],'rerank':[h['id'] for h in regraded]})

def decide(s):
    h=s['top']
    if h['logit']<s['threshold']:
        return dict(choice='NONE',answer='资料不足，请补充所涉物料或具体流程。',status='abstain')
    return dict(choice=h['id'],quote=h['text'],answer=h['text'],status='quote')

def generate(s):
    draft,tokens=neural.generate(s['q'],s['quote'])
    return dict(draft=draft,tokens=tokens)

def validate(draft,source):
    clean=lambda x:re.sub(r'[\s“”「」,，。！？?！:：、；;]+','',x)
    numbers=lambda x:re.findall(r'\d+(?:\.\d+)?(?:个工作日|天|分钟|小时|批|年|%|D)?',clean(x))
    if not draft.strip():return '模型未返回正文'
    if numbers(source)!=numbers(draft):return '数字、单位或时限未完整匹配'
    # Conservative extractive mode: never use an invented or truncated fragment.
    if clean(draft) not in {clean(source),*(clean(v) for v in re.split(r'[。！？]',source) if v)}:
        return '草稿未逐句匹配原文'
    return ''
def verify(s):
    reason=validate(s['draft'],s['quote'])
    if reason:return dict(answer=s['quote'],reason=reason,status='fallback')
    return dict(answer=s['draft'],reason='逐句匹配，关键数字与原文一致',status='generated')

def timed(name,fn):
    def step(s:State):
        start=time.perf_counter()
        result=fn(s)
        result['trace']=s.get('trace',[])+[dict(node=name,ms=round(1000*(time.perf_counter()-start),1))]
        return result
    return step

def build():
    g=StateGraph(State)
    for name,fn in [('route',route),('sql',data),('retrieve',retrieve),('rerank',rerank),
                    ('decide',decide),('generate',generate),('verify',verify)]:
        g.add_node(name,timed(name,fn))
    g.add_edge(START,'route')
    g.add_conditional_edges('route',lambda s:{'SQL':'sql','SEARCH':'retrieve'}.get(s['choice'],END),['sql','retrieve',END])
    g.add_edge('sql',END)
    g.add_edge('retrieve','rerank');g.add_edge('rerank','decide')
    g.add_conditional_edges('decide',lambda s:'generate' if s['status']=='quote' and s['generate'] else END,['generate',END])
    g.add_edge('generate','verify');g.add_edge('verify',END)
    return g.compile()
GRAPH=build()
DEFAULT_THRESHOLD=-4.4
def run(question,role='公开',day='2026-12-15',generate=True,threshold=DEFAULT_THRESHOLD):
    if not question.strip() or len(question)>240:raise ValueError('请输入 1 到 240 字的问题')
    if role not in ('采购','公开'):raise ValueError('Invalid role')
    with INFER:
        return GRAPH.invoke(dict(q=question.strip(),role=role,day=day,generate=generate,
                                 threshold=threshold,hits=[],trace=[]),config={'recursion_limit':12})
