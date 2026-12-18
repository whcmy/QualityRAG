import json
from pathlib import Path
here=Path(__file__).resolve().parent
data=json.loads((here/'rag_result.json').read_text(encoding='utf8'))
page=(here/'rag_template.html').read_text(encoding='utf8')
(here/'RAG.html').write_text(page.replace('__RESULTS__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
