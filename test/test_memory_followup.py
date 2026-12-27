"""从临时会话存档到流式回答，验证长历史消歧及澄清后的连续追问。"""

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from core import config
from generation.observability import stream_with_trace
from generation.rag_service import RagService
from memory.history_store import get_history
from memory.session_context import estimate_tokens
from retrieval.query_resolution import HistoryQueryResolver, QUERY_RESOLVER_FACTORIES
from test.test_grounded_answers import FakeVectorService


def decision(action: str, query: str = "", clarification: str = "", anchor: tuple[int, str] | None = None):
    anchors = [{"message_index": anchor[0], "quote": anchor[1]}] if anchor else []
    return AIMessage(content=json.dumps({"action": action, "query": query, "clarification": clarification,
                                          "anchors": anchors}, ensure_ascii=False))


class MemoryFollowupTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("socket.socket.connect", side_effect=OSError("此测试禁止访问外部网络")))
        self.enterContext(patch.object(config, "chat_history_directory", directory))
        self.enterContext(patch.dict(os.environ, {"ZHIPU_API_KEY": "offline-test"}))
        self.summary = self.enterContext(patch("memory.history_store._build_light_model")).return_value
        self.resolver = Mock()
        self.enterContext(patch.dict(QUERY_RESOLVER_FACTORIES, {
            "glm_history": lambda: HistoryQueryResolver(lambda: self.resolver),
        }))
        docs = [Document(page_content=f"{name}验收日期为6月{n}日，经办人是{name[0]}工。",
                         metadata={"chunk_id": name, "document_id": name, "source": f"{name}.md"})
                for n, name in enumerate(("白鹭园", "青松谷", "丹枫桥", "紫竹林", "翠云湖"), 1)]
        self.store = FakeVectorService(docs)
        self.store.get_all_documents = Mock(wraps=self.store.get_all_documents)
        self.answer = Mock()
        self.service = RagService(vector_service=self.store, chat_model=RunnableLambda(lambda prompt: self.answer(prompt)))
        self.run_config = config.build_session_config("chat_followup")
        self.run_config["configurable"]["retrieval"] = {
            "retrieval_strategy": "bm25", "bm25_tokenizer": "mixed", "hybrid_final_k": 1,
            "query_resolution_strategy": "glm_history", "evidence_expansion": "none", "rerank_strategy": "none",
        }

    def ask(self, query: str):
        report = {}
        text = "".join(stream_with_trace(self.service, query, self.run_config, report))
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["original_query"], query)
        return text, report["prepared"]

    def resolver_history(self):
        messages = self.resolver.invoke.call_args.args[0]
        return json.loads(messages[1].content)["history"]

    def test_summary_only_anchor_resolves_after_32k_and_survives_reopen(self):
        history = get_history("chat_followup")
        original = [HumanMessage(content="原话标识：只查白鹭园。"), AIMessage(content="收到。")]
        original += [message for i in range(20) for message in (
            HumanMessage(content=f"附录{i}：" + "中文条件" * 1000), AIMessage(content="已记录。"))]
        self.assertGreater(estimate_tokens(original), config.memory_history_max_tokens)
        history.add_messages(original)
        self.summary.invoke.return_value = AIMessage(content="用户确认当前对象为白鹭园。")
        self.resolver.invoke.return_value = decision("rewrite", "白鹭园哪天验收？", anchor=(0, "白鹭园"))
        self.answer.return_value = "6月1日。[S1]"
        text, trace = self.ask("它哪天验收？")

        self.assertIn("原话标识", self.summary.invoke.call_args.args[0][0].content)
        payload = self.resolver_history()
        self.assertNotIn("原话标识", str(payload))
        self.assertTrue(payload[0]["content"].startswith(config.memory_summary_tag))
        self.assertNotIn("白鹭园", str(payload[1:]))
        self.assertTrue(trace["history"]["has_summary"])
        self.assertLessEqual(trace["history"]["estimated_tokens"], config.memory_history_max_tokens)
        self.assertEqual(trace["query_resolution"]["anchors"], [{"message_index": 0, "quote": "白鹭园"}])
        self.assertEqual(trace["evidence"][0]["chunk_id"], "白鹭园")
        self.assertIn("白鹭园.md", text)
        prompt = self.answer.call_args.args[0].to_messages()
        self.assertNotIn("白鹭园", prompt[0].content)
        self.assertEqual(prompt[1].type, "human")
        self.assertIn("白鹭园", prompt[1].content)
        reopened = get_history("chat_followup")
        self.assertEqual(reopened.messages[:-2], original)
        self.assertEqual(reopened.messages[-2].content, "它哪天验收？")
        self.assertEqual(reopened.messages[-1].content, text)
        self.assertEqual(reopened.context_state["status"], "ready")
        reopened.context_messages()
        self.summary.invoke.assert_called_once()

        # 同一个服务、同一句追问切换到空会话，不能携带上一会话的摘要。
        self.run_config["configurable"]["session_id"] = "chat_other"
        self.resolver.invoke.return_value = decision("clarify", clarification="请明确项目名称。")
        other, trace = self.ask("它哪天验收？")
        self.assertEqual(other, "请明确项目名称。")
        self.assertEqual(self.resolver_history(), [])
        self.assertFalse(trace["history"]["has_summary"])
        self.assertEqual(trace["evidence"], [])
        self.assertEqual(len(reopened.messages), len(original) + 2)
        self.answer.assert_called_once()

    def test_clarify_then_select_and_follow_up_uses_confirmed_user_anchor(self):
        history = get_history("chat_followup")
        history.add_messages([HumanMessage(content="请对比白鹭园和青松谷。"), AIMessage(content="好的。")])
        question, clarification = "它哪天验收？", "你指白鹭园还是青松谷？"
        self.resolver.invoke.side_effect = [
            decision("clarify", clarification=clarification),
            decision("rewrite", "青松谷哪天验收？", anchor=(2, question)),
            decision("rewrite", "青松谷的经办人是谁？", anchor=(4, "青松谷")),
        ]
        self.answer.side_effect = ["6月2日。[S1]", "青工。[S1]"]
        text, trace = self.ask(question)
        self.assertEqual(text, clarification)
        self.assertEqual([stage["stage"] for stage in trace["stages"]], ["history_query"])
        self.assertEqual(trace["evidence"], [])
        self.store.get_all_documents.assert_not_called()
        self.answer.assert_not_called()

        for query, expected, answer in (("青松谷。", "青松谷哪天验收？", "6月2日"),
                                        ("它的经办人呢？", "青松谷的经办人是谁？", "青工")):
            text, trace = self.ask(query)
            self.assertEqual(self.resolver_history()[3]["content"], clarification)
            lexical = next(stage for stage in trace["stages"] if stage["stage"] == "bm25")
            self.assertEqual(lexical["queries"], [expected])
            self.assertEqual(lexical["chunk_ids"], ["青松谷"])
            self.assertIn(answer, text)
            self.assertIn("青松谷.md", text)
            self.assertNotIn("白鹭园.md", text)
            self.assertEqual(history.messages[-2].content, query)
            self.assertEqual(history.messages[-1].content, text)
        self.assertEqual(self.resolver_history()[4]["role"], "human")
        self.assertEqual(self.resolver_history()[4]["content"], "青松谷。")
        self.assertEqual(len(history.messages), 8)
        self.assertEqual(self.answer.call_count, 2)
        self.summary.invoke.assert_not_called()

    def test_assistant_clarification_alone_cannot_confirm_object(self):
        self.resolver.invoke.side_effect = [
            decision("clarify", clarification="是否指白鹭园？"),
            decision("rewrite", "白鹭园哪天验收？", anchor=(1, "白鹭园")),
        ]
        self.ask("它哪天验收？")
        with self.assertRaisesRegex(RuntimeError, "锚点必须逐字来自用户历史或会话摘要"):
            self.ask("继续。")
        self.assertEqual(len(get_history("chat_followup").messages), 2)
        self.store.get_all_documents.assert_not_called()
        self.answer.assert_not_called()
