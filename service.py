from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from datetime import date
from typing import Literal
import json,os,httpx
import engine
app=FastAPI(title='QualityRAG 规程问答')
Mode=Literal['vector','bm25','hybrid']
class Query(BaseModel):
    question:str=Field(min_length=1,max_length=240)
    role:Literal['公开','采购']='公开'
    as_of:date=date(2026,12,15)
    mode:Mode='vector'
    generate:bool=False
def expand(r,q,transport=None):
    model=os.getenv('LOCAL_MODEL')
    if not model or not r['choice'].startswith('Q'):return r
    data={'model':model,'stream':False,'temperature':0,'max_tokens':260,'messages':[
        {'role':'system','content':'只依据规程回答。返回含 summary 和 quote 的 JSON 对象，引文须逐字复制原文连续至少八个字符。'},
        {'role':'user','content':json.dumps({'question':q,'source':r['answer']},ensure_ascii=False)}]}
    try:
        with httpx.Client(timeout=25,trust_env=False,transport=transport) as c:
            res=c.post('http://127.0.0.1:11434/v1/chat/completions',json=data)
            res.raise_for_status()
            draft=json.loads(res.json()['choices'][0]['message']['content'])
        if not isinstance(draft['quote'],str) or len(draft['quote'])<8 or draft['quote'] not in r['answer'] or not isinstance(draft['summary'],str):raise ValueError()
        return dict(**r,draft=draft,status='本机生成草稿，须核对原文')
    except (ValueError,TypeError,httpx.HTTPError,KeyError,IndexError):
        return dict(**r,status='生成失败或引文不符，返回原文')
@app.get('/')
def home():return FileResponse(engine.P/'RAG.html')
@app.post('/ask')
def ask(item:Query):
    if not item.question.strip():raise HTTPException(422,'请输入问题')
    r=engine.ask(item.question,item.role,item.as_of.isoformat(),item.mode)
    return expand(r,item.question) if item.generate else r
@app.get('/eval')
def run(mode:Mode='vector'):return engine.evaluate(mode)
# Original /ask is preserved for comparison. /api/rag always uses real ONNX models.
class RagQuery(BaseModel):
    question:str=Field(min_length=1,max_length=240)
    role:Literal['公开','采购']='公开'
    as_of:date=date(2026,12,18)
    generate:bool=True
@app.get('/rag')
def rag_page():return FileResponse(engine.P/'RAG.html')
@app.get('/RAG.html')
def rag_link():return rag_page()
@app.post('/api/rag')
def rag(item:RagQuery):
    from workflow import run
    if not item.question.strip():raise HTTPException(422,'请输入问题')
    try:return run(item.question,item.role,item.as_of.isoformat(),item.generate)
    except RuntimeError as e:raise HTTPException(503,'模型未就绪，请先运行 python fetch_models.py 并检查运行日志。') from e
