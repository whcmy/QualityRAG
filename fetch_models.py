"""Download pinned, checksum-verified ONNX artifacts. No model repository code is executed."""
import json, hashlib, os, time, sys, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DIR=Path(os.environ.get('QUALITY_MODELS',str(ROOT/'models'))).resolve()
FILES=json.loads((ROOT/'models.json').read_text(encoding='utf-8'))
def verified(file):
    path=DIR/file
    if not path.is_file() or path.stat().st_size!=FILES[file][-1]:return False
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()==FILES[file][-2]
def download(file):
    if verified(file):
        print(file, 'verified');return
    repo,rev,name,digest,size=FILES[file]
    dest=DIR/file
    tmp=DIR/(file+'.part')
    for attempt in range(3):
        try:
            pos=tmp.stat().st_size if tmp.exists() else 0
            if pos>=size:tmp.unlink();pos=0
            ep=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')
            if not ep.startswith('https://'): raise ValueError('HF_ENDPOINT must use HTTPS')
            req=urllib.request.Request(f'{ep}/{repo}/resolve/{rev}/{name}',headers={'Range':f'bytes={pos}-'} if pos else {})
            print('Downloading',repo,name,flush=True)
            with urllib.request.urlopen(req,timeout=100) as r:
                append=r.status==206 and pos>0
                if append and not r.headers.get('Content-Range','').startswith('bytes '+str(pos)+'-'):
                    raise ValueError('incorrect byte range')
                with tmp.open('ab' if append else 'wb') as f:
                    while block:=r.read(1024*1024):
                        f.write(block)
                        print(f'\r{file}  {f.tell()/size:.1%}',end='',flush=True)
            with tmp.open('rb') as f:
                if f.seek(0,2)!=size:raise IOError('incomplete download')
                f.seek(0)
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                    tmp.unlink();raise ValueError('checksum mismatch')
            tmp.replace(dest);print(' OK');return
        except (OSError,ValueError) as err:
            print(type(err).__name__,str(err).split('?')[0][:120])
            if attempt==2:raise
            time.sleep(2+attempt)
if __name__=='__main__':
    DIR.mkdir(exist_ok=True,parents=True)
    for file in FILES:
        if '--verify' in sys.argv:
            if not verified(file):sys.exit(file+' unavailable or corrupt')
            print(file,'SHA-256 OK')
        else:download(file)
