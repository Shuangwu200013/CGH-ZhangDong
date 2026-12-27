# CGH-ZhangDong

Computational reproduction of Chen, Lu, Chen, Hou, and Zhang,
[Chemist-Guided Human–AI Workflow for Covalent Organic Framework Synthesis](https://doi.org/10.1021/jacs.5c20068),
*J. Am. Chem. Soc.* **2026**, *148*, 7440–7449.

Author code and CS-KB: https://github.com/Hans-12138/Chemist-Guided-Human-AI-Workflow-for-Covalent-Organic-Framework-Synthesis

## What this repo reproduces

The paper’s **computational** loop, not the wet-lab synthesis:

1. Load the published CS-KB (2709 protocols, 2189 binary sets, 284 ternary sets).
2. Embed a 2- or 3-linker query as mean∥std pooling over Qwen `text-embedding-v3` vectors (`d=1024` → `2d=2048`).
3. Retrieve a Top-K neighborhood from the FAISS set2/set3 indices.
4. Assemble an `m=50` evidence block (strategies A–D) and generate a range-type prior.
5. Convert the prior into a 10-experiment Round-1 DoE.

Steps 1–3 plus the statistics-only prior (paper ablation **M2**) run without an LLM.
LLM priors, Round-1 plans, and PXRD diagnosis (Modules 2–3) need Gemini.

## Layout

```
data/rag_database_v2/     published CS-KB, embeddings, FAISS indices
src/cof_workflow/         author’s notebook workflow, with path + cache patches
notebooks/                original research notebook
scripts/reproduce.py      command-line reproduction entry point
```

The author README points at `rag_database/cof_data.json` and `rag_database_v2/`.
Those files are published at the GitHub repo root; here they live together under `data/rag_database_v2/`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Keys (only for unseen ligands and LLM steps):

```bash
export DASHSCOPE_API_KEY="..."   # Qwen text-embedding-v3
export GOOGLE_API_KEY="..."      # Gemini 2.5 Pro
```

Known ligand names that already appear in `ligand_meta.json` reuse the published embeddings and do not call DashScope.

## Run

Validate the knowledge base against the paper counts:

```bash
python scripts/reproduce.py check
```

Retrieve neighbors for a known TAPPy pair (offline):

```bash
python scripts/reproduce.py retrieve --query tappy-ta
python scripts/reproduce.py stats --query tappy-ta
```

Paper case studies TAPPy-4F / TAPPy-8F. The fluorinated biphenyl aldehydes are **unseen**, so retrieval needs `DASHSCOPE_API_KEY`:

```bash
python scripts/reproduce.py paper-cases
python scripts/reproduce.py retrieve --query tappy-4f
python scripts/reproduce.py retrieve --query tappy-8f
```

Full Module 2 + Round-1 plan (needs `GOOGLE_API_KEY`, paper settings `repeats=5`, strategies C/D):

```bash
python scripts/reproduce.py plan --query tappy-4f --repeats 5 --strategies C,D
python scripts/reproduce.py plan --query tappy-8f --repeats 5 --strategies C,D
```

Expected Round-1 neighborhood (from the author’s notebook, not a bit-exact target for a new Gemini call):

- TAPPy-4F: o-DCB/n-BuOH and dioxane/mesitylene, aqueous acetic acid 3–9 M, 120 °C / 72 h.
- TAPPy-8F: mesitylene/dioxane, o-DCB/n-BuOH, anisole/dioxane; acetic acid plus TFA.

## Original notebook

```bash
jupyter notebook notebooks/chemist_guided_human_ai_workflow.ipynb
```

Set the two API keys, then point `Settings` at `data/rag_database_v2` and `data/rag_database_v2/cof_data.json`.
The notebook still hard-codes empty keys in later cells; export the env vars instead of pasting keys into the notebook.
