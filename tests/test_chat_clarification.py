"""Verify turn handling with a stubbed model and retrieval backend."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag_system.services import rag_pipeline as pipeline


def model_reply(**payload):
    message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class ChatClarificationTests(unittest.TestCase):
    def setUp(self):
        self.completions = Mock()
        self.resources = SimpleNamespace(client_ai=SimpleNamespace(
            chat=SimpleNamespace(completions=self.completions),
        ))

    def chat(self, query, history=None):
        return pipeline.rag_pipeline_stream(query, self.resources, None, None, history, clarify=True)

    def test_asks_before_retrieving_and_resumes_with_both_turns(self):
        query = "我肚子痛，想了解该挂什么科。"
        supplement = "肚脐周围，已经两天了。"
        questions = ["主要是哪里疼？", "持续多久了？"]
        rewritten = "肚脐周围腹痛 两天 就诊科室"
        answer_chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="参考回答"))])
        self.completions.create.side_effect = [
            model_reply(clarification_questions=questions),
            model_reply(clarification_questions=[], rewritten_query=rewritten, intent_dimension="就诊科室"),
            iter([]),
            iter([answer_chunk]),
        ]
        with patch.object(pipeline, "retrieve_chunk_records", return_value={}) as retrieve:
            stream, context, sources = self.chat(query)
            question_text = "\n\n".join(questions)
            self.assertEqual(list(stream), [("content", question_text)])
            self.assertEqual((context, sources), ("", []))
            retrieve.assert_not_called()
            self.completions.create.assert_called_once()

            history = [
                {"role": "user", "content": query},
                {"role": "assistant", "content": question_text, "sources": []},
            ]
            stream, _, _ = self.chat(supplement, history)
            self.assertEqual(list(stream), [("content", "参考回答")])
            retrieve.assert_called_once_with(supplement, rewritten, self.resources, None, None)
            rewrite_prompt = self.completions.create.call_args_list[1].kwargs["messages"][0]["content"]
            self.assertIn(query, rewrite_prompt)
            self.assertIn(question_text, rewrite_prompt)
            self.assertIn(supplement, rewrite_prompt)
            answer_messages = self.completions.create.call_args.kwargs["messages"]
            self.assertEqual(answer_messages[1], history[0])
            self.assertEqual(answer_messages[2], {"role": "assistant", "content": question_text})
            self.assertIn(supplement, answer_messages[-1]["content"])

    def test_defined_knowledge_question_retrieves_in_the_same_turn(self):
        self.completions.create.return_value = model_reply(
            clarification_questions=[], rewritten_query="痛风 就诊科室", intent_dimension="就诊科室",
        )
        with patch.object(pipeline, "retrieve_chunk_records", return_value={}) as retrieve:
            self.chat("痛风要挂什么科？")
        retrieve.assert_called_once_with("痛风要挂什么科？", "痛风 就诊科室", self.resources, None, None)
        self.completions.create.assert_called_once()

    def test_invalid_clarification_does_not_enter_retrieval(self):
        self.completions.create.return_value = model_reply(
            clarification_questions=["哪里疼？", "多久了？", "还有别的吗？"],
        )
        with patch.object(pipeline, "retrieve_chunk_records") as retrieve:
            stream, _, _ = self.chat("我不太舒服。")
            self.assertIn("重新发送", next(stream)[1])
        retrieve.assert_not_called()

    def test_single_turn_evaluation_uses_original_rewrite_contract(self):
        self.completions.create.side_effect = [
            model_reply(rewritten_query="痛风 就诊科室", intent_dimension="就诊科室"),
            model_reply(),
        ]
        with patch.object(pipeline, "retrieve_chunk_records", return_value={}) as retrieve:
            pipeline.rag_pipeline("痛风要挂什么科？", self.resources, None, None)
        retrieve.assert_called_once()
        rewrite_prompt = self.completions.create.call_args_list[0].kwargs["messages"][0]["content"]
        self.assertNotIn("clarification_questions", rewrite_prompt)


if __name__ == "__main__":
    unittest.main()
