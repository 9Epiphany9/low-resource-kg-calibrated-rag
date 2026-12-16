# -*- coding: utf-8 -*-
"""
app.py
面向低资源场景的图谱路径引导与特征校准检索增强推理系统 — FastAPI 服务端入口
提供：
1. /api/presets        获取低资源测试问题预设与图谱统计
2. /api/query          实时执行跨语种检索、FDCU特征校准、A*/MCTS图谱路径搜索、重排与事实验证
3. /api/metrics        获取 40 题测试集对比实验、消融与搜索效率指标
4. /api/human_eval     获取与提交人工评估三维度打分（1~5分）
5. /                   交互式前后端演示面板
"""

import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

from data.bilingual_kg import build_bilingual_domain_kg
from data.low_resource_qa import build_low_resource_rag_dataset
from modules.generator import LowResourceGenerator
from modules.pipeline import (
    MonoRAGPipeline,
    UnifiedCalibratedKGRAGPipeline,
    train_unified_components,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="低资源图谱路径引导与特征校准检索增强推理系统", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    preset_id: Optional[str] = None
    use_calibrator: bool = True
    use_kg_search: bool = True
    kg_algorithm: str = "astar"
    use_reranker: bool = True
    use_verifier: bool = True


class HumanEvalUpdate(BaseModel):
    id: str
    system: str
    faithfulness: int = Field(..., ge=1, le=5)
    interpretability: int = Field(..., ge=1, le=5)
    completeness: int = Field(..., ge=1, le=5)


STATE: Dict = {}


def ensure_initialized():
    if STATE.get("ready"):
        return
    torch.manual_seed(42)
    dataset = build_low_resource_rag_dataset(noise_ratio=1.0)
    kg = build_bilingual_domain_kg()
    encoder, prior_bank, calibrator, reranker, verifier, _ = train_unified_components(dataset, seed=42)
    gen = LowResourceGenerator(use_api=False)
    kb = dataset["knowledge_base"]

    STATE["dataset"] = dataset
    STATE["kg"] = kg
    STATE["encoder"] = encoder
    STATE["prior_bank"] = prior_bank
    STATE["calibrator"] = calibrator
    STATE["reranker"] = reranker
    STATE["verifier"] = verifier
    STATE["generator"] = gen
    STATE["mono_pipe"] = MonoRAGPipeline(kb, gen, top_k=3)
    STATE["test_map"] = {it["id"]: it for it in dataset["test_items"]}
    STATE["ready"] = True


@app.on_event("startup")
def on_startup():
    ensure_initialized()


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/presets")
def get_presets():
    ensure_initialized()
    items = [
        {
            "id": it["id"],
            "domain": it["domain"],
            "sw_question": it["sw_question"],
            "gold_fact": it["gold_fact"],
            "gold_doc_id": it["gold_doc_id"],
        }
        for it in STATE["dataset"]["test_items"]
    ]
    pb = STATE["prior_bank"]
    skew_red = round((pb.raw_skewness - pb.tukey_skewness) / max(pb.raw_skewness, 1e-8) * 100.0, 2)
    return {
        "presets": items,
        "kg_stats": STATE["kg"].stats(),
        "kb_size": len(STATE["dataset"]["knowledge_base"]),
        "fdcu_stats": {
            "raw_skewness": round(pb.raw_skewness, 4),
            "tukey_skewness": round(pb.tukey_skewness, 4),
            "skew_reduction_pct": skew_red,
        },
    }


@app.post("/api/query")
def run_query(req: QueryRequest):
    ensure_initialized()
    algo = req.kg_algorithm.lower()
    if algo not in ("astar", "mcts", "bfs"):
        algo = "astar"

    if req.preset_id and req.preset_id in STATE["test_map"] and req.query.strip() == STATE["test_map"][req.preset_id]["sw_question"]:
        item = dict(STATE["test_map"][req.preset_id])
    else:
        item = {"id": "custom", "domain": "custom", "sw_question": req.query.strip()}

    pipe = UnifiedCalibratedKGRAGPipeline(
        knowledge_base=STATE["dataset"]["knowledge_base"],
        kg=STATE["kg"],
        encoder=STATE["encoder"],
        calibrator=STATE["calibrator"],
        reranker=STATE["reranker"],
        verifier=STATE["verifier"],
        generator=STATE["generator"],
        use_calibrator=req.use_calibrator,
        use_kg_search=req.use_kg_search,
        kg_algorithm=algo,
        use_reranker=req.use_reranker,
        use_verifier=req.use_verifier,
    )
    full_res = pipe.answer(item)
    mono_res = STATE["mono_pipe"].answer(item)

    return {
        "query": req.query.strip(),
        "preset_id": req.preset_id,
        "gold_fact": item.get("gold_fact"),
        "gold_doc_id": item.get("gold_doc_id"),
        "system_result": full_res,
        "baseline_mono": mono_res,
    }


@app.get("/api/metrics")
def get_metrics():
    metrics_path = RESULTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found. Run run_experiments.py first.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/human_eval")
def get_human_eval():
    he_path = RESULTS_DIR / "human_eval.json"
    if not he_path.exists():
        raise HTTPException(status_code=404, detail="human_eval.json not found.")
    with open(he_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/human_eval")
def update_human_eval(upd: HumanEvalUpdate):
    he_path = RESULTS_DIR / "human_eval.json"
    if not he_path.exists():
        raise HTTPException(status_code=404, detail="human_eval.json not found.")
    with open(he_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    updated = False
    for rec in data["records"]:
        if rec["id"] == upd.id and upd.system in rec["scores"]:
            rec["scores"][upd.system] = {
                "faithfulness": upd.faithfulness,
                "interpretability": upd.interpretability,
                "completeness": upd.completeness,
            }
            updated = True
            break
    if not updated:
        raise HTTPException(status_code=404, detail="Record or system not found.")

    for sys_name in data["systems"]:
        data["summary"][sys_name] = {
            "faithfulness": round(float(np.mean([r["scores"][sys_name]["faithfulness"] for r in data["records"]])), 2),
            "interpretability": round(float(np.mean([r["scores"][sys_name]["interpretability"] for r in data["records"]])), 2),
            "completeness": round(float(np.mean([r["scores"][sys_name]["completeness"] for r in data["records"]])), 2),
        }

    with open(he_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
