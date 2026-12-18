"""Replay development and test sets through the frozen graph; log every generated draft."""
from pathlib import Path
import csv,json,collections
import engine,workflow
from time import perf_counter
P=Path(__file__).resolve().parent
def score(rows):
    valid=[r for r in rows if r['gold'].startswith('Q')]
    metrics={}
    for k in ['bm25','bge','rrf','rerank']:
        ranks=[]
        for x in valid:
            ids=x['scores'][k][:3]
            ranks.append(ids.index(x['gold'])+1 if x['gold'] in ids else 0)
        metrics[k]=dict(hit1=ranks.count(1),hit3=sum(bool(i) for i in ranks),mrr3=round(sum(1/i for i in ranks if i)/len(ranks),4))
    return dict(total=len(rows),passed=sum(r['passed'] for r in rows),actions=sum(r['route_ok'] for r in rows),
                rules=len(valid),metrics=metrics,status=dict(collections.Counter(r['status'] for r in rows)),
                drafts=sum('draft' in r for r in rows),threshold=workflow.DEFAULT_THRESHOLD)

def main():
    data=[]
    with (P/'runlog.jsonl').open('w',encoding='utf8') as log:
        for i,case in enumerate(engine.cases):
            t=perf_counter()
            r=workflow.run(case['question'],case['role'],generate=case['split']=='test')
            r.update(case)
            r['route_ok']=r['choice']==case['gold']
            r['passed']=r['route_ok'] and case['expect'] in r['answer'].replace(' ','')
            r['ms']=int((perf_counter()-t)*1000)
            log.write(json.dumps(r,ensure_ascii=False)+'\n');log.flush()
            print(i,r['choice'],r['gold'],r['status'],r['passed'],r['ms'],flush=True)
            if case['split']=='test':data.append(r)
    summary=score(data);print(summary)
    (P/'rag_result.json').write_text(json.dumps(dict(summary=summary,tests=data),ensure_ascii=False,indent=2),encoding='utf8')
    with (P/'rag_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['问题','角色','目标','实际','编号或动作匹配','最终通过','重排前','重排后','生成状态','模型原始草稿','校验说明','最终展示','检索原文','毫秒'])
        for r in data:
            ranks=r.get('scores',{})
            writer.writerow([r['q'],r['role'],r['gold'],r['choice'],r['route_ok'],r['passed'],' / '.join(ranks.get('rrf',[])[:3]),' / '.join(ranks.get('rerank',[])[:3]),r['status'],r.get('draft',''),r.get('reason',''),r['answer'],r.get('quote',''),r['ms']])
if __name__=='__main__':main()
