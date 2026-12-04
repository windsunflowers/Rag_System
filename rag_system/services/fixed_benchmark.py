"""Versioned, source-grounded QA data and deterministic regression metrics."""
from __future__ import annotations

from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import random
import unicodedata

from rag_system.services.benchmark_plan import (
    BENCHMARK_ID, BENCHMARK_VERSION, CASE_PLAN, CONVERSATIONAL_QUESTIONS,
    DISEASE_GROUPS, DISEASE_TO_GROUP, ORDER_SEED,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "evaluation_data" / "medical_qa_100_v3.json"
ACTIVE_BENCHMARK_MANIFEST = PROJECT_ROOT / "evaluation_data" / "active_benchmark.json"
SCORER_VERSION = "literal-facts-char-f1-v1"

LLM_METRICS = {
    "faithfulness": "忠实性",
    "answer_relevancy": "回答相关性",
    "context_recall": "上下文召回率",
    "context_precision": "上下文精确率",
}
FIXED_METRICS = {
    "fact_recall": "原文要点覆盖率",
    "answer_f1": "答案字符 F1",
    "context_fact_recall": "检索要点覆盖率",
    "disease_hit": "疾病命中率",
}
FIELD_LABELS = {
    "desc": "疾病描述", "symptom": "典型症状", "check": "推荐检查",
    "cure_department": "就诊科室", "cause": "病因", "prevent": "预防措施",
    "cure_way": "治疗方式", "cure_lasttime": "治疗周期", "acompany": "并发症",
    "recommand_drug": "推荐药物", "get_way": "传染性", "do_eat": "宜吃食物",
    "not_eat": "忌吃食物",
}

def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_source_text(value) -> str:
    text = html.unescape(str(value)).replace("\\n", "\n")
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    # Preserve comparisons such as '<0.01'; only remove actual alphabetic tags.
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def source_facts(value) -> list[str]:
    if isinstance(value, list):
        parts = [clean_source_text(item) for item in value if item]
    else:
        parts = re.split(r"[。；;！？\n]+", clean_source_text(value))
    # Keep complete clauses and all qualifiers/numerical details; no summarization.
    return list(dict.fromkeys(part.strip() for part in parts if part.strip()))


def build_fixed_benchmark(
    source_path: str | Path, *, benchmark_id: str = BENCHMARK_ID, version: str = BENCHMARK_VERSION,
) -> dict:
    source_path = Path(source_path)
    wanted = {d for d, _ in CASE_PLAN}
    if set(CONVERSATIONAL_QUESTIONS) != wanted:
        raise ValueError("口语问题清单必须与选定的 100 种疾病一一对应")
    records = {}
    with source_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            disease = record.get("name")
            if disease in wanted:
                if disease in records:
                    raise ValueError(f"疾病名重复，必须先明确选用的原始记录：{disease}")
                records[disease] = (line_number, record)
    cases = []
    for disease, selections in CASE_PLAN:
        if disease not in records:
            raise ValueError(f"知识库没有预定疾病：{disease}")
        line_number, record = records[disease]
        for selection in selections:
            fields = list(selection) if isinstance(selection, tuple) else [selection]
            case_id = f"MED{len(cases) + 1:03d}"
            facts, sections = [], []
            for field in fields:
                if not record.get(field):
                    raise ValueError(f"{disease} 缺少 {field} 字段")
                value = record[field]
                items = source_facts(value)
                if isinstance(value, list) and any(
                    re.search(r"驻站医|占思乔|衣玉品|\.{3}|…", item) for item in items
                ):
                    raise ValueError(f"{disease} 的 {field} 包含抓取噪声或截断项，请更换题目字段")
                answer = "、".join(items) if isinstance(value, list) else clean_source_text(value)
                sections.append(f"【{FIELD_LABELS[field]}】{answer}")
                facts.extend({"text": item, "field": field, "aliases": []} for item in items)
            query = CONVERSATIONAL_QUESTIONS[disease]
            cases.append({
                "id": case_id, "query": query, "ground_truth": "\n".join(sections),
                "disease": disease, "dimension": " / ".join(FIELD_LABELS[f] for f in fields),
                "selection_group": DISEASE_TO_GROUP[disease],
                "source_departments": record.get("cure_department", []),
                "expected_facts": facts,
                "source": {
                    "line": line_number, "record_id": record.get("_id", {}).get("$oid"),
                    "record_sha256": hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                    "fields": {field: record[field] for field in fields},
                },
            })
    # Interleave groups in five rounds; freeze one shuffled order into the JSON.
    # This changes neither the selection nor order at assessment time.
    rng = random.Random(ORDER_SEED)
    grouped = {group: [case for case in cases if case["selection_group"] == group]
               for group, _ in DISEASE_GROUPS}
    for group_cases in grouped.values():
        rng.shuffle(group_cases)
    ordered = []
    for round_index in range(5):
        groups = list(grouped)
        rng.shuffle(groups)
        if ordered and groups[0] == ordered[-1]["selection_group"]:
            groups = groups[1:] + groups[:1]
        ordered.extend(grouped[group][round_index] for group in groups)
    for index, case in enumerate(ordered, 1):
        case["id"] = f"MED{index:03d}"
    cases = ordered
    dataset = {
        "schema_version": 1, "benchmark_id": benchmark_id, "version": version,
        "source_file": source_path.name, "source_sha256": file_sha256(source_path),
        "answer_basis": "标准答案逐字段摘录自 medical.json；用于知识库一致性回归，不代表外部临床指南认证。",
        "case_count": len(cases), "disease_count": len(records), "cases": cases,
        "coverage_policy": "one_question_per_disease",
        "question_style": "conversational",
        "selection_group_counts": dict(Counter(case["selection_group"] for case in cases)),
        "field_counts": dict(Counter(field for case in cases for field in case["source"]["fields"])),
        "ordering": {"method": "interleaved_groups", "seed": ORDER_SEED},
    }
    validate_fixed_benchmark(dataset)
    return dataset


def validate_fixed_benchmark(dataset: dict) -> None:
    if not isinstance(dataset, dict) or dataset.get("schema_version") != 1:
        raise ValueError("不支持的固定题集格式")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or len(cases) != 100 or dataset.get("case_count") != 100:
        raise ValueError("固定题集必须恰好包含 100 题")
    if not dataset.get("benchmark_id") or not dataset.get("version") or not re.fullmatch(r"[0-9a-f]{64}", dataset.get("source_sha256", "")):
        raise ValueError("题集版本或来源校验信息缺失")
    unique_diseases = {case.get("disease") for case in cases if isinstance(case, dict)}
    if dataset.get("disease_count") != len(unique_diseases):
        raise ValueError("疾病数量元数据与题集不一致")
    if dataset.get("coverage_policy") == "one_question_per_disease":
        if len(unique_diseases) != 100:
            raise ValueError("广覆盖题集必须为 100 种不同疾病，每种疾病只能有一题")
        group_counts = Counter(case.get("selection_group") for case in cases)
        if len(group_counts) != 20 or set(group_counts.values()) != {5} or dict(group_counts) != dataset.get("selection_group_counts"):
            raise ValueError("广覆盖题集必须有 20 个选题分组，每组 5 题")
    ids, queries = set(), set()
    for case in cases:
        if not isinstance(case, dict) or not all(isinstance(case.get(key), str) and case[key].strip() for key in ("id", "query", "ground_truth", "disease", "dimension")):
            raise ValueError("每题必须包含 ID、问题、标准答案、疾病和维度")
        if case["id"] in ids or case["query"] in queries:
            raise ValueError("固定题集存在重复 ID 或问题")
        ids.add(case["id"]); queries.add(case["query"])
        facts = case.get("expected_facts")
        source = case.get("source", {}).get("fields")
        if not isinstance(facts, list) or not facts or not isinstance(source, dict) or not source:
            raise ValueError(f"{case['id']} 缺少评分要点或原始字段")
        for fact in facts:
            if not isinstance(fact, dict) or not isinstance(fact.get("text"), str) or not fact["text"].strip() or fact.get("field") not in source:
                raise ValueError(f"{case['id']} 的评分要点格式错误")
            raw = source[fact["field"]]
            evidence = "\n".join(clean_source_text(v) for v in raw) if isinstance(raw, list) else clean_source_text(raw)
            if normalize_text(fact["text"]) not in normalize_text(evidence) or normalize_text(fact["text"]) not in normalize_text(case["ground_truth"]):
                raise ValueError(f"{case['id']} 的评分要点没有原文/答案依据")
            aliases = fact.get("aliases", [])
            if not isinstance(aliases, list) or any(not isinstance(v, str) or not v.strip() for v in aliases):
                raise ValueError(f"{case['id']} 的别名格式错误")
        reconstructed = []
        expected_points = []
        for field, raw in source.items():
            if field not in FIELD_LABELS:
                raise ValueError(f"{case['id']} 使用了不支持的字段")
            value = "、".join(source_facts(raw)) if isinstance(raw, list) else clean_source_text(raw)
            reconstructed.append(f"【{FIELD_LABELS[field]}】{value}")
            expected_points.extend((field, text) for text in source_facts(raw))
        if case["ground_truth"] != "\n".join(reconstructed):
            raise ValueError(f"{case['id']} 的标准答案并非完整原文字段")
        if [(fact["field"], fact["text"]) for fact in facts] != expected_points:
            raise ValueError(f"{case['id']} 的评分要点没有完整覆盖原文")
    if dataset.get("coverage_policy") == "one_question_per_disease":
        if dict(Counter(field for case in cases for field in case["source"]["fields"])) != dataset.get("field_counts"):
            raise ValueError("字段覆盖统计与题集不一致")
        if any(a["selection_group"] == b["selection_group"] for a, b in zip(cases, cases[1:])):
            raise ValueError("广覆盖题集的相邻题目不能来自同一选题分组")


def _active_benchmark_config() -> tuple[Path, dict]:
    # Read on every call: a Streamlit rerun may keep imported Python modules.
    with ACTIVE_BENCHMARK_MANIFEST.open(encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("当前题集配置格式错误")
    filename = config.get("file")
    if (not isinstance(filename, str) or Path(filename).name != filename
            or "/" in filename or "\\" in filename or not filename.endswith(".json")
            or not config.get("benchmark_id") or not config.get("version")):
        raise ValueError("当前题集配置必须指定文件名、题集 ID 和版本")
    return ACTIVE_BENCHMARK_MANIFEST.parent / filename, config


def load_fixed_benchmark(path: str | Path | None = None) -> dict:
    active = path is None
    if active:
        path, config = _active_benchmark_config()
    with Path(path).open(encoding="utf-8") as stream:
        dataset = json.load(stream)
    validate_fixed_benchmark(dataset)
    if active:
        if any(dataset.get(key) != config[key] for key in ("benchmark_id", "version")):
            raise ValueError("当前题集的 ID 或版本与配置不一致")
        if dataset.get("coverage_policy") != "one_question_per_disease" or dataset["disease_count"] != 100:
            raise ValueError("当前评测必须使用 100 种不同疾病的题集，历史重复疾病题集不能启用")
        if dataset.get("question_style") != "conversational":
            raise ValueError("当前评测必须使用口语化问题题集")
    return dataset


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).lower()
    text = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)、]\s+)", "", text, flags=re.M)
    text = text.replace("～", "-").replace("~", "-").replace("—", "-").replace("–", "-")
    text = re.sub(r"-{2,}", "-", text)
    # Keep decimal points, percentages, range/comparison signs; do not turn 3.5 into 35.
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", "", text)
    return "".join(c for c in text if c.isalnum() or c in ".%+-<>=")


def clean_benchmark_answer(text: str) -> str:
    text = re.sub(r"\[\s*来源\s*[:：][^\]\n]*\]", "", text)
    text = re.sub(r"以上内容基于医学知识库整理[\s\S]*?(?:请咨询执业医师[。.]|$)", "", text)
    text = re.sub(r"^\s*#{1,6}[^\n]*$", "", text, flags=re.M)
    return re.sub(r"【[^】]+】", "", text).strip()


def character_f1(answer: str, reference: str) -> float:
    predicted, expected = Counter(normalize_text(answer)), Counter(normalize_text(reference))
    overlap = sum((predicted & expected).values())
    total = sum(predicted.values()) + sum(expected.values())
    return round(200 * overlap / total, 2) if total else 0.0


def evaluate_fixed_answer(case: dict, answer: str, context: str) -> dict:
    cleaned = clean_benchmark_answer(answer)
    normalized_answer = normalize_text(cleaned)
    matches = list(re.finditer(r"【疾病名称】\s*([^\n]+)", context))
    expected_diseases = case.get("expected_diseases", [case["disease"]])
    names = [m.group(1).strip() for m in matches]
    relevant_cards = [context[m.start():matches[i+1].start() if i+1<len(matches) else len(context)]
                      for i, m in enumerate(matches) if m.group(1).strip() in expected_diseases]
    normalized_context = normalize_text("\n".join(relevant_cards))
    covered, missing, retrieved, missing_context = [], [], [], []
    for fact in case["expected_facts"]:
        variants = [normalize_text(v) for v in [fact["text"], *fact.get("aliases", [])]]
        (covered if any(v in normalized_answer for v in variants) else missing).append(fact["text"])
        (retrieved if any(v in normalized_context for v in variants) else missing_context).append(fact["text"])
    total = len(case["expected_facts"])
    # Compare answer content, not the reference's field labels.
    reference_body = re.sub(r"【[^】]+】", "", case["ground_truth"])
    evaluation = {
        "fact_recall": {"score": round(100*len(covered)/total,2), "reason": f"命中 {len(covered)}/{total} 个原文要点"},
        "answer_f1": {"score": character_f1(cleaned, reference_body), "reason": "标准化后按字符多重集计算 F1，包含冗余文本惩罚"},
        "context_fact_recall": {"score": round(100*len(retrieved)/total,2), "reason": f"目标疾病卡片包含 {len(retrieved)}/{total} 个原文要点"},
        "disease_hit": {"score": round(100*sum(d in names for d in expected_diseases)/len(expected_diseases),2), "reason": "严格按卡片疾病名称匹配"},
    }
    return {"metrics": evaluation, "details": {
        "covered_facts": covered, "missing_facts": missing, "missing_context_facts": missing_context,
        "retrieved_diseases": names,
        "exact_match": bool(normalized_answer) and normalized_answer == normalize_text(reference_body),
        "scorer_version": SCORER_VERSION,
        "limitation": "原文/已登记别名的字面匹配；同义改写可能漏计，不能判定医学真实性或额外论断是否正确。",
    }}


def summarize_results(results: list[dict], mode: str) -> dict:
    keys = FIXED_METRICS if mode == "fixed" else LLM_METRICS
    valid = [r for r in results if r.get("status") == "ok"]
    return {
        "total": len(results), "success": len(valid), "failed": len(results)-len(valid),
        "scores": {k: round(sum(r["eval_result"][k]["score"] for r in valid)/len(valid),2) if valid else None for k in keys},
    }
