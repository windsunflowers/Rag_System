from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json

import streamlit as st

from rag_system.config import EMBEDDING_MODEL_NAME, MEDICAL_JSON_PATH, RERANK_MODEL_NAME, RETRIEVAL_TOP_K, RERANK_TOP_N, RERANK_SCORE_THRESHOLD
from rag_system.core.state import AppResources
from rag_system.services.evaluation import generate_evaluation_dataset, process_single_evaluation
from rag_system.services.fixed_benchmark import (
    FIXED_METRICS, LLM_METRICS, PROJECT_ROOT, SCORER_VERSION,
    file_sha256, load_fixed_benchmark, summarize_results,
)


def _medical_collection():
    # Keep the evaluation panel importable without loading torch/model packages.
    from rag_system.core.resources import get_medical_collection
    return get_medical_collection()


def _generated_cases(resources: AppResources, gen_model: str) -> list[dict]:
    st.session_state.setdefault("test_cases", [])
    st.session_state.setdefault("generated_queries", [])
    left, right = st.columns(2)
    with left:
        count = st.number_input("新增题目数量", min_value=1, max_value=50, value=5, key="generated_case_count")
        generate = st.button("生成评测题目", width="stretch", key="generate_evaluation_cases")
    with right:
        st.caption("生成题目会改变评测集合；版本比较建议使用固定 100 题。")
        if st.button("清空生成题集", width="stretch", key="clear_generated_cases"):
            st.session_state["test_cases"] = []
            st.session_state["generated_queries"] = []
            st.rerun()
    if generate:
        with st.spinner(f"正在调用 {gen_model} 生成题目..."):
            cases = generate_evaluation_dataset(
                st.session_state["chunks"], resources, count, gen_model,
                avoid=st.session_state["generated_queries"],
            )
        seen = set(st.session_state["generated_queries"])
        added = 0
        for case in cases:
            if not isinstance(case, dict) or not all(isinstance(case.get(k), str) and case[k].strip() for k in ("query", "ground_truth")):
                continue
            if case["query"] in seen:
                continue
            case = {**case, "id": f"GEN{len(st.session_state['test_cases'])+1:03d}"}
            st.session_state["test_cases"].append(case)
            st.session_state["generated_queries"].append(case["query"])
            seen.add(case["query"])
            added += 1
        if added:
            st.success(f"新增 {added} 题，当前共 {len(st.session_state['test_cases'])} 题。")
        else:
            st.warning("未获得有效的新题目，请重试。")
    return [{**case, "id": case.get("id", f"GEN{i+1:03d}")} for i, case in enumerate(st.session_state["test_cases"])]


def _fixed_dataset() -> tuple[list[dict], dict]:
    try:
        dataset = load_fixed_benchmark()
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"无法加载固定题集：{exc}")
        return [], {}
    source = PROJECT_ROOT / MEDICAL_JSON_PATH
    try:
        source_matches = file_sha256(source) == dataset["source_sha256"]
    except OSError:
        source_matches = False
    st.success(f"当前题集：{dataset['benchmark_id']} · {dataset['version']} · {dataset['case_count']} 题 · {dataset['disease_count']} 种不同疾病 · 重复疾病 0")
    st.caption(f"口语化问题 · 每种疾病 1 题 · {len(dataset['selection_group_counts'])} 个选题分组各 5 题 · 顺序交错并冻结")
    if not source_matches:
        st.warning("当前 medical.json 与题集来源版本不同。题目和标准答案继续保持冻结；本次结果将记录版本不一致。")
    st.download_button(
        "下载固定 100 题及标准答案", json.dumps(dataset, ensure_ascii=False, indent=2),
        file_name=dataset["benchmark_id"].replace("-", "_")+".json", mime="application/json", key="download_fixed_dataset",
    )
    metadata = {k: dataset[k] for k in ("benchmark_id", "version", "source_sha256")}
    metadata["source_matches"] = source_matches
    metadata["dataset_sha256"] = hashlib.sha256(json.dumps(dataset, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return dataset["cases"], metadata


def _render_saved_report(report: dict, metadata: dict) -> None:
    saved = report["dataset"]
    current = all(saved.get(key) == metadata.get(key) for key in ("benchmark_id", "version", "dataset_sha256"))
    if not metadata or not current:
        st.warning("下面保留的是旧题集或其他题目来源的历史结果，不代表当前题集的评测结果。请重新执行评测。")
        with st.expander(f"历史结果：{saved['benchmark_id']} · {saved.get('version') or '会话生成'}"):
            _render_report(report)
    else:
        _render_report(report)


def _render_report(report: dict) -> None:
    mode = report["scoring_mode"]
    labels = FIXED_METRICS if mode == "fixed" else LLM_METRICS
    summary = report["summary"]
    st.markdown("#### 上次运行结果")
    st.caption(f"题集：{report['dataset']['benchmark_id']} · 版本：{report['dataset'].get('version') or '会话生成'} · 评分：{report['scorer_version']}")
    st.caption(f"答题模型：{report['rag_model']} · 题目：{', '.join(report['case_ids'][:3])}{' …' if len(report['case_ids'])>3 else ''} · 共 {summary['total']} 题 · 成功 {summary['success']} · 失败 {summary['failed']}")
    if summary["failed"]:
        st.warning("失败题单独计数，不按零分混入内容质量均分；请同时关注成功率。")
    for column, (key, label) in zip(st.columns(4), labels.items()):
        score = summary["scores"][key]
        column.metric(label, f"{score:.1f}%" if score is not None else "—")
    rows = []
    for result in report["results"]:
        rows.append({
            "题号": result.get("case_id"), "问题": result["query"], "状态": result["status"],
            **{label: result.get("eval_result", {}).get(key, {}).get("score") for key, label in labels.items()},
            "耗时（秒）": result.get("elapsed_seconds"), "错误": result.get("error"),
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    st.download_button(
        "下载本次逐题评测报告", json.dumps(report, ensure_ascii=False, indent=2),
        file_name=f"evaluation_{mode}_{report['created_at'].replace(':','-')}.json", mime="application/json",
        key=f"download_report_{mode}",
    )
    for result in report["results"]:
        with st.expander(f"{result.get('case_id')}: {result['query']}"):
            st.markdown("**标准答案**")
            st.write(result["ground_truth"])
            st.markdown("**模型回答**")
            st.write(result.get("rag_ans", ""))
            if result.get("error"):
                st.error(result["error"])
            for key, label in labels.items():
                item = result.get("eval_result", {}).get(key, {})
                if item:
                    st.write(f"{label}：{item.get('score')}；{item.get('reason', '')}")
            if mode == "fixed" and result.get("details"):
                details = result["details"]
                st.write("回答遗漏的原文要点：", details["missing_facts"])
                st.write("检索遗漏的原文要点：", details["missing_context_facts"])
                st.write("检索到的疾病：", details["retrieved_diseases"])
                st.write("标准化全文完全一致：", details["exact_match"])
            st.markdown("**实际检索上下文**")
            st.text(result.get("retrieved_context", ""))


def render_evaluation_tab(
    resources: AppResources, selected_rag_model: str, selected_gen_model: str, selected_judge_model: str,
) -> None:
    st.subheader("RAG 系统评测")
    choice = st.radio("评测方式", ["固定问答对评测", "LLM as Judge"], horizontal=True, key="evaluation_mode")
    mode = "fixed" if choice == "固定问答对评测" else "llm"
    if mode == "fixed":
        st.info("使用冻结的 100 道问答对；规则评分不调用裁判模型。被测 RAG 仍需调用答题模型。")
        st.caption("原文要点覆盖率采用字面/已登记别名匹配；答案字符 F1 同时考虑遗漏和冗余。同义改写可能漏计，这些指标不等同于医学正确率。检索指标仅核对目标疾病卡片。")
        cases, metadata = _fixed_dataset()
    else:
        st.info(f"由 {selected_judge_model} 对忠实性、回答相关性和检索质量进行模型评分；结果属于自定义 LLM 裁判评测。")
        source = st.radio("题目来源", ["固定 100 题", "LLM 生成题目"], horizontal=True, key="llm_case_source")
        if source == "固定 100 题":
            cases, metadata = _fixed_dataset()
        else:
            cases, metadata = _generated_cases(resources, selected_gen_model), {"benchmark_id": "session-generated", "version": None}
    report_key = f"evaluation_report_{mode}"
    if not cases:
        st.info("当前没有可用的评测题目。")
        if report_key in st.session_state:
            _render_saved_report(st.session_state[report_key], metadata)
        return
    with st.expander(f"查看问答题集（共 {len(cases)} 题）"):
        st.dataframe([{"题号": c["id"], "选题分组": c.get("selection_group"), "疾病": c.get("disease"), "维度": c.get("dimension"),
                       "问题": c["query"], "标准答案": c["ground_truth"]} for c in cases], width="stretch", hide_index=True)
    case_range = st.slider("本轮题号范围", 1, len(cases), (1, len(cases)), key=f"case_range_{mode}_{metadata.get('benchmark_id')}") if len(cases)>1 else (1,1)
    workers = st.number_input("并发题数", 1, 5, 1, key="evaluation_workers", help="CPU 重排建议从 1 开始。")
    selected = cases[case_range[0]-1:case_range[1]]
    if st.button(f"执行{len(selected)}题评测", type="primary", width="stretch", key=f"run_evaluation_{mode}"):
        collection = _medical_collection()
        knowledge_base = st.session_state["knowledge_base"]
        results = [None]*len(selected)
        progress = st.progress(0)
        status = st.empty()
        status.text(f"评测进度：0 / {len(selected)}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            pending = {executor.submit(process_single_evaluation, case, selected_rag_model, selected_judge_model,
                                       resources, knowledge_base, collection, mode): i for i, case in enumerate(selected)}
            for completed, future in enumerate(concurrent.futures.as_completed(pending), 1):
                index = pending[future]
                case = selected[index]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    results[index] = {
                        "case_id": case["id"], "query": case["query"], "ground_truth": case["ground_truth"],
                        "rag_ans": "", "eval_result": {}, "status": "rag_failed", "error": str(exc),
                        "scoring_mode": mode,
                    }
                progress.progress(completed/len(selected))
                status.text(f"评测进度：{completed} / {len(selected)}")
        # Persist results across Streamlit reruns and mode changes.
        st.session_state[report_key] = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scoring_mode": mode, "scorer_version": SCORER_VERSION if mode == "fixed" else "llm-judge-v1",
            "rag_model": selected_rag_model, "judge_model": selected_judge_model if mode == "llm" else None,
            "dataset": {**metadata, "selected_cases_sha256": hashlib.sha256(json.dumps(selected, ensure_ascii=False, sort_keys=True).encode()).hexdigest()},
            "case_ids": [c["id"] for c in selected],
            "retrieval_config": {"embedding_model": EMBEDDING_MODEL_NAME, "reranker_model": RERANK_MODEL_NAME,
                                 "top_k": RETRIEVAL_TOP_K, "top_n": RERANK_TOP_N, "score_threshold": RERANK_SCORE_THRESHOLD},
            "summary": summarize_results(results, mode), "results": results,
        }
    if report_key in st.session_state:
        _render_saved_report(st.session_state[report_key], metadata)
