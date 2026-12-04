"""Exercise Streamlit evaluation controls without models or external requests."""
import unittest

from streamlit.testing.v1 import AppTest

SCRIPT = '''
import streamlit as st
from types import SimpleNamespace as NS
import rag_system.ui.evaluation_panel as panel
from rag_system.services.fixed_benchmark import FIXED_METRICS, LLM_METRICS, evaluate_fixed_answer

st.session_state.setdefault("knowledge_base", NS())
st.session_state.setdefault("chunks", [])
simulate_failure = st.checkbox("Simulate failure", key="simulate_failure")
panel._medical_collection = lambda: NS()
def process(case, rag_model, judge_model, resources, kb, collection, mode):
    if simulate_failure and case["id"] == "MED002":
        raise TimeoutError("simulated RAG timeout")
    context = "【疾病名称】" + case.get("disease", "测试疾病") + "\\n" + case["ground_truth"]
    if mode == "fixed":
        fixed = evaluate_fixed_answer(case, case["ground_truth"], context)
        scores, details = fixed["metrics"], fixed["details"]
    else:
        scores, details = {k:{"score":88,"reason":"mock judge"} for k in LLM_METRICS}, {}
    return {"case_id":case["id"],"query":case["query"],"ground_truth":case["ground_truth"],
            "rag_ans":case["ground_truth"],"eval_result":scores,"details":details,
            "status":"ok","error":None,"retrieved_context":context,"elapsed_seconds":0.01}
panel.process_single_evaluation = process
panel.generate_evaluation_dataset = lambda *a, **kw: [
    {"query":"生成题","ground_truth":"参考答案","disease":"测试疾病","dimension":"测试"},
    {"query":"生成题","ground_truth":"重复答案"}]
panel.render_evaluation_tab(NS(), "answer-model", "generator-model", "judge-model")
'''


class EvaluationUiTests(unittest.TestCase):
    def app(self):
        return AppTest.from_string(SCRIPT, default_timeout=30).run()

    def assert_no_exceptions(self, app):
        self.assertEqual(len(app.exception),0, str(app.exception))

    def test_current_table_has_100_distinct_diseases_and_conversational_questions(self):
        app=self.app()
        self.assert_no_exceptions(app)
        table=app.dataframe[0].value
        self.assertEqual(len(table),100)
        self.assertEqual(table["疾病"].nunique(),100)
        self.assertEqual(table["选题分组"].isna().sum(),0)
        self.assertTrue(all("知识库" not in query for query in table["问题"]))
        self.assertTrue(any("medical-qa-100-v3" in item.value and "重复疾病 0" in item.value for item in app.success))

    def test_old_report_is_preserved_but_identified_as_history(self):
        app=self.app()
        app.slider[0].set_value((1,2)).run()
        app.button(key="run_evaluation_fixed").click().run()
        report=app.session_state["evaluation_report_fixed"]
        report["dataset"].update(benchmark_id="medical-qa-100-v1",version="2026-09-22.v1")
        app.session_state["evaluation_report_fixed"]=report
        app.run()
        self.assert_no_exceptions(app)
        self.assertTrue(any("历史结果" in item.value for item in app.warning))
        self.assertTrue(any("历史结果：medical-qa-100-v1" in item.label for item in app.expander))
        self.assertEqual(app.session_state["evaluation_report_fixed"]["summary"]["success"],2)

    def test_fixed_subset_and_result_persistence_across_modes(self):
        app=self.app()
        self.assert_no_exceptions(app)
        self.assertEqual(app.radio(key="evaluation_mode").value,"固定问答对评测")
        app.slider[0].set_value((1,2)).run()
        app.button(key="run_evaluation_fixed").click().run()
        self.assert_no_exceptions(app)
        fixed=app.session_state["evaluation_report_fixed"]
        self.assertEqual(fixed["case_ids"],["MED001","MED002"])
        self.assertEqual(fixed["summary"]["success"],2)
        self.assertIsNone(fixed["judge_model"])
        self.assertEqual(app.metric[0].value,"100.0%")
        app.radio(key="evaluation_mode").set_value("LLM as Judge").run()
        app.slider[0].set_value((1,2)).run()
        app.button(key="run_evaluation_llm").click().run()
        self.assert_no_exceptions(app)
        llm=app.session_state["evaluation_report_llm"]
        self.assertEqual(llm["case_ids"],fixed["case_ids"])
        self.assertEqual(llm["summary"]["scores"]["faithfulness"],88)
        self.assertEqual(llm["judge_model"],"judge-model")
        app.radio(key="evaluation_mode").set_value("固定问答对评测").run()
        self.assert_no_exceptions(app)
        self.assertEqual(app.metric[0].value,"100.0%")

    def test_rag_failure_separately_counted(self):
        app=self.app()
        app.checkbox(key="simulate_failure").check().run()
        app.slider[0].set_value((1,2)).run()
        app.button(key="run_evaluation_fixed").click().run()
        self.assert_no_exceptions(app)
        summary=app.session_state["evaluation_report_fixed"]["summary"]
        self.assertEqual(summary["total"],2)
        self.assertEqual(summary["failed"],1)
        self.assertEqual(summary["scores"]["fact_recall"],100)

    def test_llm_generated_source_is_available_and_deduplicated(self):
        app=self.app()
        app.radio(key="evaluation_mode").set_value("LLM as Judge").run()
        app.radio(key="llm_case_source").set_value("LLM 生成题目").run()
        app.button(key="generate_evaluation_cases").click().run()
        self.assert_no_exceptions(app)
        self.assertEqual(len(app.session_state["test_cases"]),1)
        app.button(key="run_evaluation_llm").click().run()
        self.assert_no_exceptions(app)
        self.assertEqual(app.session_state["evaluation_report_llm"]["summary"]["success"],1)


if __name__ == "__main__":
    unittest.main()
