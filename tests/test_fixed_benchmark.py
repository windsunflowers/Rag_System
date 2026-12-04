from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace as NS

from rag_system.services.fixed_benchmark import (
    DEFAULT_BENCHMARK_PATH, FIXED_METRICS, LLM_METRICS, PROJECT_ROOT,
    build_fixed_benchmark, evaluate_fixed_answer, file_sha256, load_fixed_benchmark,
    normalize_text, summarize_results, validate_fixed_benchmark,
)
from rag_system.services.evaluation import evaluate_answer, process_single_evaluation


def simple_case():
    return {"id":"test", "query":"糖尿病挂什么科？", "disease":"糖尿病",
            "ground_truth":"【就诊科室】内科、内分泌科", "expected_facts":[
                {"text":"内科", "field":"cure_department", "aliases":[]},
                {"text":"内分泌科", "field":"cure_department", "aliases":[]}]}


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_fixed_benchmark()

    def test_exactly_100_unique_frozen_cases(self):
        cases = self.dataset["cases"]
        self.assertEqual(len(cases),100)
        self.assertEqual(len({c["id"] for c in cases}),100)
        self.assertEqual(len({c["query"] for c in cases}),100)
        self.assertEqual(len({c["disease"] for c in cases}),100)
        self.assertEqual(self.dataset["disease_count"],100)

    def test_coverage_groups_are_balanced_and_interleaved(self):
        from collections import Counter
        cases=self.dataset["cases"]
        counts=Counter(c["selection_group"] for c in cases)
        self.assertEqual(len(counts),20)
        self.assertEqual(set(counts.values()),{5})
        self.assertTrue(all(a["selection_group"]!=b["selection_group"] for a,b in zip(cases,cases[1:])))
        self.assertEqual(len({f for c in cases for f in c["source"]["fields"]}),13)

    def test_legacy_v1_remains_readable(self):
        previous=load_fixed_benchmark(PROJECT_ROOT/"evaluation_data/medical_qa_100_v1.json")
        self.assertEqual(previous["disease_count"],25)
        self.assertEqual(len(previous["cases"]),100)

    def test_builder_reproduces_checked_in_data_and_source_hash(self):
        source = PROJECT_ROOT/"medical.json"
        if not source.exists():
            self.skipTest("原始 medical.json 未提供")
        self.assertEqual(build_fixed_benchmark(source), self.dataset)
        self.assertEqual(file_sha256(source),self.dataset["source_sha256"])

    def test_every_gold_field_matches_original_record(self):
        source = PROJECT_ROOT/"medical.json"
        if not source.exists():
            self.skipTest("原始 medical.json 未提供")
        needed={c["source"]["line"] for c in self.dataset["cases"]}
        with source.open(encoding="utf-8") as stream:
            records={i:json.loads(line) for i,line in enumerate(stream,1) if i in needed}
        for case in self.dataset["cases"]:
            record=records[case["source"]["line"]]
            self.assertEqual(case["disease"],record["name"])
            self.assertEqual(case["source"]["record_id"],record["_id"]["$oid"])
            digest=hashlib.sha256(json.dumps(record,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            self.assertEqual(case["source"]["record_sha256"],digest)
            for field,value in case["source"]["fields"].items():
                self.assertEqual(value,record[field])
            self.assertEqual(case["source_departments"],record.get("cure_department",[]))

    def test_new_benchmark_version_is_explicit(self):
        source=PROJECT_ROOT/"medical.json"
        if not source.exists():
            self.skipTest("原始 medical.json 未提供")
        dataset=build_fixed_benchmark(source,benchmark_id="medical-qa-100-v4",version="2026-10-09.v4")
        self.assertEqual(dataset["benchmark_id"],"medical-qa-100-v4")
        self.assertEqual(dataset["version"],"2026-10-09.v4")
        self.assertEqual(dataset["cases"],self.dataset["cases"])

    def test_all_questions_rewritten_without_changing_gold_or_selection(self):
        from rag_system.services.benchmark_plan import CONVERSATIONAL_QUESTIONS
        previous=load_fixed_benchmark(PROJECT_ROOT/"evaluation_data/medical_qa_100_v2.json")
        self.assertEqual(self.dataset["question_style"],"conversational")
        self.assertEqual(len(CONVERSATIONAL_QUESTIONS),100)
        for old,new in zip(previous["cases"],self.dataset["cases"]):
            with self.subTest(id=new["id"]):
                self.assertNotEqual(old["query"],new["query"])
                self.assertEqual(new["query"],CONVERSATIONAL_QUESTIONS[new["disease"]])
                self.assertIn(new["disease"],new["query"])
                self.assertEqual({k:v for k,v in old.items() if k!="query"},
                                 {k:v for k,v in new.items() if k!="query"})
                for phrase in ("知识库","典型症状","疾病描述","推荐检查","就诊科室",
                               "预防措施","治疗周期","并发症","宜吃食物","忌吃食物"):
                    self.assertNotIn(phrase,new["query"])

    def test_active_manifest_is_reread_without_reimporting_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest=root/"active_benchmark.json"
            changed=copy.deepcopy(self.dataset)
            changed.update(benchmark_id="test-new-active",version="test-new-version")
            for name,data in (("first.json",self.dataset),("second.json",changed)):
                (root/name).write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
            with patch("rag_system.services.fixed_benchmark.ACTIVE_BENCHMARK_MANIFEST",manifest):
                for name,data in (("first.json",self.dataset),("second.json",changed)):
                    manifest.write_text(json.dumps({"file":name,"benchmark_id":data["benchmark_id"],
                                                     "version":data["version"]}),encoding="utf-8")
                    self.assertEqual(load_fixed_benchmark(),data)

    def test_legacy_datasets_cannot_be_activated_as_current(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest=root/"active_benchmark.json"
            with patch("rag_system.services.fixed_benchmark.ACTIVE_BENCHMARK_MANIFEST",manifest):
                for version in ("v1","v2"):
                    data=load_fixed_benchmark(PROJECT_ROOT/f"evaluation_data/medical_qa_100_{version}.json")
                    (root/"old.json").write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
                    manifest.write_text(json.dumps({"file":"old.json","benchmark_id":data["benchmark_id"],
                                                     "version":data["version"]}),encoding="utf-8")
                    with self.subTest(version=version),self.assertRaises(ValueError):
                        load_fixed_benchmark()

    def test_active_version_mismatch_and_parent_path_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest=root/"active_benchmark.json"
            (root/"current.json").write_text(json.dumps(self.dataset,ensure_ascii=False),encoding="utf-8")
            with patch("rag_system.services.fixed_benchmark.ACTIVE_BENCHMARK_MANIFEST",manifest):
                for filename,version in (("current.json","wrong-version"),("../current.json",self.dataset["version"])):
                    manifest.write_text(json.dumps({"file":filename,"benchmark_id":self.dataset["benchmark_id"],
                                                     "version":version}),encoding="utf-8")
                    with self.subTest(filename=filename),self.assertRaises(ValueError):
                        load_fixed_benchmark()

    def test_all_gold_answers_score_100_with_oracle_context(self):
        for case in self.dataset["cases"]:
            context=f"【疾病名称】{case['disease']}\n{case['ground_truth']}"
            result=evaluate_fixed_answer(case,case["ground_truth"],context)
            with self.subTest(id=case["id"]):
                self.assertTrue(all(v["score"]==100 for v in result["metrics"].values()))

    def test_invalid_count_duplicate_and_missing_fact_rejected(self):
        for mutation in ("count","duplicate","fact","answer","disease","group"):
            dataset=copy.deepcopy(self.dataset)
            if mutation=="count": dataset["cases"].pop()
            if mutation=="duplicate": dataset["cases"][1]["id"]=dataset["cases"][0]["id"]
            if mutation=="fact": dataset["cases"][0]["expected_facts"].pop()
            if mutation=="answer": dataset["cases"][0]["ground_truth"]+="编造的信息"
            if mutation=="disease": dataset["cases"][1]["disease"]=dataset["cases"][0]["disease"]
            if mutation=="group": dataset["cases"][1]["selection_group"]=dataset["cases"][0]["selection_group"]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_fixed_benchmark(dataset)


class RuleScoringTests(unittest.TestCase):
    def setUp(self):
        self.case=simple_case()
        self.context="【疾病名称】糖尿病\n【就诊科室】内科、内分泌科"

    def test_list_order_and_markdown_do_not_penalize_fact_recall_or_f1(self):
        result=evaluate_fixed_answer(self.case,"### 科室\n- **内分泌科**\n- 内科",self.context)
        self.assertEqual(result["metrics"]["fact_recall"]["score"],100)
        self.assertEqual(result["metrics"]["answer_f1"]["score"],100)
        self.assertFalse(result["details"]["exact_match"])

    def test_missing_fact_is_reported(self):
        result=evaluate_fixed_answer(self.case,"内科",self.context)
        self.assertEqual(result["metrics"]["fact_recall"]["score"],50)
        self.assertEqual(result["details"]["missing_facts"],["内分泌科"])

    def test_unrelated_disease_context_cannot_supply_retrieval_credit(self):
        result=evaluate_fixed_answer(self.case,"内科",self.context.replace("糖尿病","小儿糖尿病"))
        self.assertEqual(result["metrics"]["disease_hit"]["score"],0)
        self.assertEqual(result["metrics"]["context_fact_recall"]["score"],0)

    def test_missing_context_fact_and_extra_answer_text(self):
        result=evaluate_fixed_answer(self.case,"内科、内分泌科。额外无关内容", "【疾病名称】糖尿病\n【就诊科室】内科")
        self.assertEqual(result["metrics"]["context_fact_recall"]["score"],50)
        self.assertLess(result["metrics"]["answer_f1"]["score"],100)

    def test_disclaimer_and_source_only_are_not_evidence(self):
        text="### 来源\n[来源: 内科]\n以上内容基于医学知识库整理，内分泌科，请咨询执业医师。"
        result=evaluate_fixed_answer(self.case,text,self.context)
        self.assertEqual(result["metrics"]["fact_recall"]["score"],0)
        self.assertEqual(result["metrics"]["answer_f1"]["score"],0)

    def test_numeric_values_and_negation_are_not_erased(self):
        self.assertNotEqual(normalize_text("3.5%"),normalize_text("35%"))
        self.assertNotEqual(normalize_text("3-6月"),normalize_text("36月"))
        self.assertNotEqual(normalize_text("无传染性"),normalize_text("有传染性"))

    def test_registered_alias_can_match(self):
        self.case["expected_facts"][1]["aliases"]=["内分泌专科"]
        result=evaluate_fixed_answer(self.case,"内科、内分泌专科",self.context)
        self.assertEqual(result["metrics"]["fact_recall"]["score"],100)

    def test_failed_runs_do_not_become_quality_zeros(self):
        valid={"status":"ok", "eval_result":{k:{"score":100} for k in FIXED_METRICS}}
        summary=summarize_results([valid,{"status":"rag_failed"}],"fixed")
        self.assertEqual(summary["failed"],1)
        self.assertTrue(all(s==100 for s in summary["scores"].values()))
        self.assertTrue(all(s is None for s in summarize_results([{"status":"rag_failed"}],"fixed")["scores"].values()))


class EvaluationModesTests(unittest.TestCase):
    def test_fixed_mode_never_calls_judge(self):
        resources=NS(client_ai=Mock())
        with patch("rag_system.services.evaluation.rag_pipeline",return_value=("内科、内分泌科","【疾病名称】糖尿病\n内科、内分泌科")), \
             patch("rag_system.services.evaluation.evaluate_answer") as judge:
            result=process_single_evaluation(simple_case(),"answer-model","judge-model",resources,None,None,"fixed")
        judge.assert_not_called()
        resources.client_ai.chat.completions.create.assert_not_called()
        self.assertEqual(result["status"],"ok")
        self.assertEqual(set(result["eval_result"]),set(FIXED_METRICS))

    def test_llm_mode_uses_judge_and_preserves_actual_context(self):
        payload={k:{"score":80,"reason":"test"} for k in LLM_METRICS}
        with patch("rag_system.services.evaluation.rag_pipeline",return_value=("内科","context")), \
             patch("rag_system.services.evaluation.evaluate_answer",return_value=payload) as judge:
            result=process_single_evaluation(simple_case(),"answer-model","judge-model",None,None,None,"llm")
        judge.assert_called_once()
        self.assertEqual(result["retrieved_context"],"context")
        self.assertEqual(result["eval_result"],payload)

    def test_invalid_judge_scores_are_failed_not_zero(self):
        client=Mock()
        client.chat.completions.create.return_value=NS(choices=[NS(message=NS(content=json.dumps({k:{"score":999,"reason":"x"} for k in LLM_METRICS})))])
        result=evaluate_answer("q","a","g","c",NS(client_ai=client))
        self.assertIn("_error",result)
        self.assertTrue(all(result[k]["score"] is None for k in LLM_METRICS))

    def test_judge_service_failure_is_separately_classified(self):
        client=Mock()
        client.chat.completions.create.side_effect=TimeoutError("timeout")
        with patch("rag_system.services.evaluation.rag_pipeline",return_value=("answer","context")):
            result=process_single_evaluation(simple_case(),"a","j",NS(client_ai=client),None,None)
        self.assertEqual(result["status"],"judge_failed")


if __name__ == "__main__":
    unittest.main()
