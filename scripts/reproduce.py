#!/usr/bin/env python3
"""Reproduce the computational workflow from Chen et al., JACS 2026, 148, 7440-7449.

Stages that do not need API keys:
  check     load CS-KB (2709 records) and FAISS indices
  retrieve  ligand-set nearest-neighbor search (cached embeddings or DashScope)
  stats     embedding retrieval + statistics-only prior (paper ablation M2)

Stages that need keys:
  plan      full Module 2/3 LLM prior + 10-experiment Round-1 plan
            requires GOOGLE_API_KEY; unseen ligands also need DASHSCOPE_API_KEY
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cof_workflow.workflow import (  # noqa: E402
    CachedLigandEmbedder,
    RAGDatabaseV2,
    SetRetrieverV2,
    Settings,
    heuristic_extract_ligands,
    pick_context_indices,
)

PAPER_CASES = {
    "tappy-4f": (
        "1,3,6,8-Tetrakis(4-aminophenyl)pyrene (TAPPy) + "
        "2',3',5',6'-Tetrafluorobiphenyl-4,4'-dicarbaldehyde"
    ),
    "tappy-8f": (
        "1,3,6,8-Tetrakis(4-aminophenyl)pyrene (TAPPy) + "
        "2,2',3,3',5,5',6,6'-Octafluoro-4,4'-biphenyldicarboxaldehyde"
    ),
    "tappy-ta": "TAPPy + TA",
}


def default_settings(**kwargs) -> Settings:
    os.chdir(ROOT)
    s = Settings(
        rag_db_path=str(ROOT / "data" / "rag_database_v2"),
        records_file=str(ROOT / "data" / "rag_database_v2" / "cof_data.json"),
        session_json_path=str(ROOT / "outputs" / "cof_session_state.json"),
        audit_jsonl_path=str(ROOT / "outputs" / "cof_audit_log.jsonl"),
    )
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def load_db(settings: Optional[Settings] = None) -> RAGDatabaseV2:
    settings = settings or default_settings()
    db = RAGDatabaseV2(settings)
    db.load()
    return db


def parse_query(query: str) -> List[str]:
    ligq = heuristic_extract_ligands(query)
    if ligq is None or len(ligq.ligands) not in (2, 3):
        raise SystemExit(
            f"Could not parse 2 or 3 ligands from query. Use 'ligand A + ligand B'. Got: {query!r}"
        )
    return ligq.ligands


def cmd_check(_: argparse.Namespace) -> int:
    db = load_db()
    s = default_settings()
    report = {
        "records": len(db.records),
        "set2": len(db.set2_meta),
        "set3": len(db.set3_meta),
        "ligands": len(db.ligand_meta),
        "ligand_embeddings": None if db.ligand_embeddings is None else list(db.ligand_embeddings.shape),
        "set2_embeddings": None if db.set2_embeddings is None else list(db.set2_embeddings.shape),
        "set3_embeddings": None if db.set3_embeddings is None else list(db.set3_embeddings.shape),
        "faiss_set2": db.set2_index is not None,
        "faiss_set3": db.set3_index is not None,
        "paper_targets": {
            "records": 2709,
            "set2": 2189,
            "set3": 284,
        },
        "match_paper_counts": (
            len(db.records) == 2709
            and len(db.set2_meta) == 2189
            and len(db.set3_meta) == 284
        ),
        "dashscope_key": bool(os.getenv(s.dashscope_api_key_env)),
        "google_key": bool(os.getenv(s.google_api_key_env)),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["match_paper_counts"]:
        return 1
    return 0


def retrieve_pack(query: str, top_k: int = 100) -> Dict[str, Any]:
    settings = default_settings()
    db = load_db(settings)
    ligands = parse_query(query)
    embedder = CachedLigandEmbedder(settings, db)
    sources = {name: embedder.source_for(name) for name in ligands}
    missing = [n for n, src in sources.items() if src == "missing"]
    if missing:
        return {
            "ok": False,
            "query": query,
            "ligands": ligands,
            "embedding_source": sources,
            "error": (
                "Unseen ligand names are not in ligand_embeddings.npy. "
                "Set DASHSCOPE_API_KEY to embed them with Qwen text-embedding-v3, "
                "as in the paper. Missing: " + ", ".join(missing)
            ),
        }
    retriever = SetRetrieverV2(db, embedder)
    pack = retriever.search(ligands, top_k=top_k)
    ev = db.evidence_sets_by_indices(pack.get("indices", []))
    hits = []
    for h in pack.get("hits", [])[:20]:
        rec = db.get_record(int(h["row_id"]))
        cond = rec.get("synthesis_conditions") or {}
        cat = cond.get("catalyst") or {}
        hits.append(
            {
                "rank": h.get("rank"),
                "score": h.get("score"),
                "cof_name": rec.get("cof_name"),
                "ligands": db.record_ligand_names(rec),
                "solvents": [
                    (s.get("name") if isinstance(s, dict) else str(s))
                    for s in (cond.get("solvents") or [])
                ],
                "catalyst": cat.get("name") if isinstance(cat, dict) else cat,
                "temperature": cond.get("temperature"),
                "time": cond.get("time"),
            }
        )
    return {
        "ok": True,
        "query": query,
        "ligands": ligands,
        "embedding_source": sources,
        "bucket": pack.get("bucket"),
        "n_hits": len(pack.get("hits") or []),
        "top_k": top_k,
        "unique_solvents": len(ev.get("solvents") or []),
        "unique_catalysts": len(ev.get("catalysts") or []),
        "top20": hits,
        "indices": pack.get("indices"),
        "scores": pack.get("scores"),
    }


def stats_prior(indices: List[int], db: RAGDatabaseV2, m: int = 50) -> Dict[str, Any]:
    """Paper ablation M2: embedding retrieval + frequency aggregation over the head-m context."""
    head = list(indices[:m])
    solvents: List[str] = []
    catalysts: List[str] = []
    temps: List[float] = []
    times_h: List[float] = []
    for i in head:
        rec = db.get_record(int(i))
        cond = rec.get("synthesis_conditions") or {}
        for s in cond.get("solvents") or []:
            nm = s.get("name") if isinstance(s, dict) else str(s)
            if nm:
                solvents.append(nm)
        cat = cond.get("catalyst") or {}
        nm = cat.get("name") if isinstance(cat, dict) else (str(cat) if cat else None)
        if nm and nm not in {"None", "null"}:
            catalysts.append(nm)
        t = cond.get("temperature") or {}
        if isinstance(t, dict) and t.get("value") is not None:
            temps.append(float(t["value"]))
        tm = cond.get("time") or {}
        if isinstance(tm, dict) and tm.get("value") is not None:
            val = float(tm["value"])
            unit = str(tm.get("unit") or "h").lower()
            if unit.startswith("d"):
                val *= 24.0
            elif unit.startswith("min"):
                val /= 60.0
            times_h.append(val)

    def topn(items: List[str], n: int) -> List[Dict[str, Any]]:
        cnt = collections.Counter(items)
        return [{"name": k, "count": v} for k, v in cnt.most_common(n)]

    import numpy as np

    def rng(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0}
        arr = np.array(vals, dtype=float)
        return {
            "n": int(len(arr)),
            "median": float(np.median(arr)),
            "p20": float(np.quantile(arr, 0.2)),
            "p80": float(np.quantile(arr, 0.8)),
        }

    return {
        "m": m,
        "solvent_candidates": topn(solvents, 6),
        "catalyst_candidates": topn(catalysts, 5),
        "temperature_C": rng(temps),
        "time_h": rng(times_h),
    }


def cmd_retrieve(args: argparse.Namespace) -> int:
    query = PAPER_CASES.get(args.query.lower(), args.query)
    pack = retrieve_pack(query, top_k=args.top_k)
    slim = dict(pack)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(pack, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"wrote {args.json_out}")
    slim.pop("indices", None)
    slim.pop("scores", None)
    print(json.dumps(slim, indent=2, ensure_ascii=False, default=str))
    return 0 if pack.get("ok") else 2


def cmd_stats(args: argparse.Namespace) -> int:
    query = PAPER_CASES.get(args.query.lower(), args.query)
    pack = retrieve_pack(query, top_k=args.top_k)
    if not pack.get("ok"):
        print(json.dumps(pack, indent=2, ensure_ascii=False))
        return 2
    db = load_db()
    prior = stats_prior(pack["indices"], db, m=args.m)
    ctx = pick_context_indices("C", pack["indices"], m=args.m, strata=5, seed=2025)
    out = {
        "query": pack["query"],
        "ligands": pack["ligands"],
        "embedding_source": pack["embedding_source"],
        "n_hits": pack["n_hits"],
        "m2_head_prior": prior,
        "strategy_C_sample_row_ids": ctx[:10],
        "note": (
            "m2_head_prior is the paper's M2 ablation (embedding retrieval + statistics-only). "
            "LLM range-type priors (M3-M7) need GOOGLE_API_KEY."
        ),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return 0


def cmd_paper_cases(args: argparse.Namespace) -> int:
    results = {}
    rc = 0
    for key, query in PAPER_CASES.items():
        pack = retrieve_pack(query, top_k=args.top_k)
        entry: Dict[str, Any] = {
            "query": query,
            "ok": pack.get("ok"),
            "embedding_source": pack.get("embedding_source"),
        }
        if pack.get("ok"):
            db = load_db()
            entry["n_hits"] = pack["n_hits"]
            entry["unique_solvents"] = pack["unique_solvents"]
            entry["unique_catalysts"] = pack["unique_catalysts"]
            entry["top5"] = pack["top20"][:5]
            entry["m2_head_prior"] = stats_prior(pack["indices"], db, m=args.m)
        else:
            entry["error"] = pack.get("error")
            entry["needs_dashscope"] = True
        results[key] = entry
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    out = ROOT / "outputs" / "paper_cases_retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nwrote {out}")
    return rc


def cmd_plan(args: argparse.Namespace) -> int:
    try:
        import asyncio
        from llama_index.core.workflow import Context
        from cof_workflow.workflow import COFIntegratedWorkflow, pretty_print
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"llama-index import failed: {e}"}))
        return 3

    query = PAPER_CASES.get(args.query.lower(), args.query)
    settings = default_settings(
        repeats_per_strategy=args.repeats,
        strategies=tuple(args.strategies.split(",")),
        m_context=args.m,
    )
    try:
        wf = COFIntegratedWorkflow(settings=settings, timeout=3600, verbose=False)
    except EnvironmentError as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 2

    async def _run():
        ctx = Context(wf)
        return await wf.run(ctx=ctx, user_msg=query)

    try:
        res = asyncio.run(_run())
    except EnvironmentError as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 2
    pretty_print(res)
    out = Path(args.json_out) if args.json_out else ROOT / "outputs" / "round1_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Validate CS-KB counts against the paper")

    pr = sub.add_parser("retrieve", help="Retrieve Top-K precedents for a linker query")
    pr.add_argument("--query", required=True, help="A+B query, or alias tappy-4f / tappy-8f / tappy-ta")
    pr.add_argument("--top-k", type=int, default=100)
    pr.add_argument("--json-out", default="")
    pr.set_defaults(func=cmd_retrieve)

    ps = sub.add_parser("stats", help="M2 statistics-only prior from retrieved neighbors")
    ps.add_argument("--query", required=True)
    ps.add_argument("--top-k", type=int, default=200)
    ps.add_argument("--m", type=int, default=50)
    ps.add_argument("--json-out", default="")
    ps.set_defaults(func=cmd_stats)

    pc = sub.add_parser("paper-cases", help="Retrieve TAPPy-4F/8F and a known TAPPy pair")
    pc.add_argument("--top-k", type=int, default=100)
    pc.add_argument("--m", type=int, default=50)
    pc.set_defaults(func=cmd_paper_cases)

    pp = sub.add_parser("plan", help="Full Gemini Round-1 plan (needs GOOGLE_API_KEY)")
    pp.add_argument("--query", required=True)
    pp.add_argument("--repeats", type=int, default=5)
    pp.add_argument("--strategies", default="C,D")
    pp.add_argument("--m", type=int, default=50)
    pp.add_argument("--json-out", default="")
    pp.set_defaults(func=cmd_plan)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "check":
        return cmd_check(args)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
