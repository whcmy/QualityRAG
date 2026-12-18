"""Run locally with the Python environment prepared by start.cmd."""
import os,threading,webbrowser,subprocess,sys
from pathlib import Path
import uvicorn
if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    subprocess.run([sys.executable,'fetch_models.py'],check=True)
    threading.Timer(2,lambda:webbrowser.open('http://127.0.0.1:8791/rag')).start()
    uvicorn.run('service:app',host='127.0.0.1',port=8791,access_log=False)
