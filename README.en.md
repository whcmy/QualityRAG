# QualityRAG

Open **RAG.html** offline to inspect retrieved clauses, generated drafts and verified answers across 48 Chinese test questions. Run **python replay_metrics.py** with Python 3.11 to check the stored results without downloading weights.

Reranking raised first-place retrieval from 30 to 31 hits on 32 policy questions. Two drafts passed directly and 30 fell back to source text. The pipeline passed 47 of 48 cases including refusals, structured lookups and access checks. One wrong citation survived verification because the selected source itself was wrong.

For live inference, install **requirements.txt** in an isolated Python 3.11 environment and run **python start.py**. The first run downloads about 1.69 GB of model files. Role selection is simulated. Use sample data only. See [setup and evaluation](README.md).
