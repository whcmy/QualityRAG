"""CPU-only inference for BGE-M3, BGE reranker v2 M3 and Qwen2.5-0.5B-Instruct."""
import os
import numpy as np
from functools import lru_cache
from threading import Lock
from fetch_models import DIR,verified

LOAD_LOCK=Lock()
def session(model,token):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    with LOAD_LOCK:
        for f in [model,token]:
            if not verified(f):raise RuntimeError('Model files are missing or corrupt. Run python fetch_models.py')
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=max(1,int(os.environ.get('QUALITY_THREADS','3')))
        opt.inter_op_num_threads=1
        opt.add_session_config_entry('session.intra_op.allow_spinning','0')
        opt.enable_cpu_mem_arena=False
        return ort.InferenceSession(str(DIR/model),opt,providers=['CPUExecutionProvider']),Tokenizer.from_file(str(DIR/token))

@lru_cache(2)
def encoder(pair):
    model,tok=session(*(('rerank.onnx','rtoken.json') if pair else ('bge.onnx','token.json')))
    tok.enable_truncation(max_length=384)
    tok.enable_padding(pad_id=tok.token_to_id('<pad>'),pad_token='<pad>')
    return model,tok
def encode(texts,pair=False):
    model,tok=encoder(pair)
    result=[]
    for start in range(0,len(texts),8):
        batch=tok.encode_batch(texts[start:start+8])
        cols={'input_ids':'ids','attention_mask':'attention_mask','token_type_ids':'type_ids'}
        feed={x.name:np.asarray([getattr(b,cols[x.name]) for b in batch],dtype='int64') for x in model.get_inputs()}
        out=model.run(None,feed)[0]
        if pair:
            result.extend(out.reshape(len(batch),-1)[:,0].tolist())
        else:
            cls=out[:,0,:] if out.ndim==3 else out
            if cls.shape[1]!=1024:raise ValueError(f'Unexpected BGE-M3 output {cls.shape}')
            result.extend(cls / np.maximum(np.linalg.norm(cls,axis=1,keepdims=True),1e-8))
    return np.array(result,dtype=np.float32)

@lru_cache(1)
def decoder():
    return session('qwen.onnx','qtoken.json')
def generate(question,source,max_tokens=72):
    model,tok=decoder()
    # Special chat tokens may only come from the fixed template.
    clean=lambda s:s.replace('<|','').replace('|>','')
    prompt=('<|im_start|>system\n你是质量规程助手。只根据原文回答问题。请直接摘录能回答问题的完整原句，保留所有数字、单位和责任人。不要添加任何解释。<|im_end|>\n'
            +'<|im_start|>user\n原文：'+clean(source)+'\n问题：'+clean(question)+'<|im_end|>\n<|im_start|>assistant\n')
    sequence=tok.encode(prompt,add_special_tokens=False).ids
    cache={}
    names={i.name for i in model.get_inputs()}
    for i in model.get_inputs():
        if i.name.startswith('past_key_values.'):
            cache[i.name]=np.zeros((1,2,0,64),dtype=np.float32)
    outputs=[x.name for x in model.get_outputs()]
    end={tok.token_to_id(t) for t in ['<|im_end|>','<|endoftext|>','<|im_start|>']}
    generated=[]
    for _ in range(max_tokens):
        count=len(sequence)
        step=[sequence[-1]] if generated and cache else sequence
        data={'input_ids':np.array([step],dtype='int64'),
              'attention_mask':np.ones((1,count),dtype='int64'),
              'position_ids':np.arange(count-len(step),count,dtype='int64')[None,:]}
        data.update(cache)
        values=dict(zip(outputs,model.run(None,{k:data[k] for k in names})))
        next_id=int(values['logits'][0,-1].argmax())
        if next_id in end:break
        generated.append(next_id);sequence.append(next_id)
        for key in cache:cache[key]=values[key.replace('past_key_values.','present.')]
    return tok.decode(generated,skip_special_tokens=True).strip(),len(generated)
