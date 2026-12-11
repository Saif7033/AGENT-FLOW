import importlib
import json
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_langchain_stubs():
    """Install lightweight stubs only for optional packages missing in this environment."""

    if "dotenv" not in sys.modules:
        try:
            importlib.import_module("dotenv")
        except ImportError:
            dotenv_mod = types.ModuleType("dotenv")
            dotenv_mod.load_dotenv = lambda *args, **kwargs: False
            sys.modules["dotenv"] = dotenv_mod

    try:
        importlib.import_module("langchain_core.messages")
    except ImportError:
        lc_core = types.ModuleType("langchain_core")
        lc_messages = types.ModuleType("langchain_core.messages")
        lc_runnables = types.ModuleType("langchain_core.runnables")
        lc_tools = types.ModuleType("langchain_core.tools")

        class BaseMessage:
            type = "base"

            def __init__(self, content="", **kwargs):
                self.content = content
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class SystemMessage(BaseMessage):
            type = "system"

        class HumanMessage(BaseMessage):
            type = "human"

        class AIMessage(BaseMessage):
            type = "ai"

        class AIMessageChunk(AIMessage):
            def __init__(self, content="", tool_call_chunks=None, tool_calls=None, **kwargs):
                super().__init__(content=content, **kwargs)
                self.tool_call_chunks = tool_call_chunks or []
                self.tool_calls = tool_calls or []

        class ToolMessage(BaseMessage):
            type = "tool"

        lc_messages.BaseMessage = BaseMessage
        lc_messages.SystemMessage = SystemMessage
        lc_messages.HumanMessage = HumanMessage
        lc_messages.AIMessage = AIMessage
        lc_messages.AIMessageChunk = AIMessageChunk
        lc_messages.ToolMessage = ToolMessage

        lc_runnables.RunnableConfig = dict

        def tool(fn):
            fn.invoke = lambda arg: fn(arg["query"] if isinstance(arg, dict) else arg)
            return fn

        lc_tools.tool = tool

        sys.modules["langchain_core"] = lc_core
        sys.modules["langchain_core.messages"] = lc_messages
        sys.modules["langchain_core.runnables"] = lc_runnables
        sys.modules["langchain_core.tools"] = lc_tools

    try:
        importlib.import_module("langchain_openai")
    except ImportError:
        lc_openai = types.ModuleType("langchain_openai")

        class ChatOpenAI:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                from langchain_core.messages import AIMessage
                return AIMessage(content="stub response")

        lc_openai.ChatOpenAI = ChatOpenAI
        sys.modules["langchain_openai"] = lc_openai

    try:
        importlib.import_module("langchain_huggingface")
    except ImportError:
        lc_hf = types.ModuleType("langchain_huggingface")

        class HuggingFaceEndpoint:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class ChatHuggingFace:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def invoke(self, prompt):
                from langchain_core.messages import AIMessage
                return AIMessage(content="Test Topic")

        class HuggingFaceEmbeddings:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        lc_hf.HuggingFaceEndpoint = HuggingFaceEndpoint
        lc_hf.ChatHuggingFace = ChatHuggingFace
        lc_hf.HuggingFaceEmbeddings = HuggingFaceEmbeddings
        sys.modules["langchain_huggingface"] = lc_hf

    try:
        importlib.import_module("langchain_community.document_loaders")
    except ImportError:
        lc_comm = types.ModuleType("langchain_community")
        lc_loaders = types.ModuleType("langchain_community.document_loaders")
        lc_vs = types.ModuleType("langchain_community.vectorstores")

        class PyPDFLoader:
            def __init__(self, path):
                self.path = path

            def load(self):
                return []

        class FAISS:
            @classmethod
            def from_documents(cls, chunks, embeddings):
                inst = cls()
                inst.chunks = chunks
                return inst

            def as_retriever(self, **kwargs):
                chunks = self.chunks

                class _Retriever:
                    def invoke(self, query):
                        return chunks[:3]

                return _Retriever()

        lc_loaders.PyPDFLoader = PyPDFLoader
        lc_vs.FAISS = FAISS
        sys.modules["langchain_community"] = lc_comm
        sys.modules["langchain_community.document_loaders"] = lc_loaders
        sys.modules["langchain_community.vectorstores"] = lc_vs

    try:
        importlib.import_module("langchain_text_splitters")
    except ImportError:
        lc_split = types.ModuleType("langchain_text_splitters")

        class RecursiveCharacterTextSplitter:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def split_documents(self, docs):
                return list(docs)

        lc_split.RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter
        sys.modules["langchain_text_splitters"] = lc_split

    try:
        importlib.import_module("langgraph.graph")
    except ImportError:
        lg = types.ModuleType("langgraph")
        lg_graph = types.ModuleType("langgraph.graph")
        lg_msg = types.ModuleType("langgraph.graph.message")
        lg_cp = types.ModuleType("langgraph.checkpoint")
        lg_sqlite = types.ModuleType("langgraph.checkpoint.sqlite")
        lg_prebuilt = types.ModuleType("langgraph.prebuilt")

        class StateGraph:
            def __init__(self, state_cls):
                self.nodes = {}

            def add_node(self, name, fn):
                self.nodes[name] = fn

            def add_edge(self, src, dst):
                pass

            def add_conditional_edges(self, src, cond):
                pass

            def compile(self, checkpointer=None):
                class _Compiled:
                    def stream(self, *args, **kwargs):
                        return iter([])

                    def get_state(self, config=None):
                        return types.SimpleNamespace(values={"messages": []})

                return _Compiled()

        class SqliteSaver:
            def __init__(self, conn):
                self.conn = conn
                self._checkpoints = []

            def list(self, _):
                return iter(self._checkpoints)

            def get_tuple(self, config):
                return None

        class ToolNode:
            def __init__(self, tools):
                self.tools = tools

        lg_graph.StateGraph = StateGraph
        lg_graph.START = "__start__"
        lg_msg.add_messages = lambda left, right: list(left) + list(right)
        lg_sqlite.SqliteSaver = SqliteSaver
        lg_prebuilt.ToolNode = ToolNode
        lg_prebuilt.tools_condition = lambda state: "__end__"

        sys.modules["langgraph"] = lg
        sys.modules["langgraph.graph"] = lg_graph
        sys.modules["langgraph.graph.message"] = lg_msg
        sys.modules["langgraph.checkpoint"] = lg_cp
        sys.modules["langgraph.checkpoint.sqlite"] = lg_sqlite
        sys.modules["langgraph.prebuilt"] = lg_prebuilt


_ensure_langchain_stubs()


class TestConversationNaming(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        from App import conversation_naming

        self.naming = conversation_naming
        self.naming.create_conversation_names_table(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_fallback_title_when_hf_token_missing(self):
        from langchain_core.messages import HumanMessage

        fake_cp = MagicMock()
        fake_cp.get_tuple.return_value = types.SimpleNamespace(
            checkpoint={
                "channel_values": {
                    "messages": [HumanMessage(content="Explain LangGraph checkpointing in simple terms")]
                }
            }
        )

        with patch.dict(os.environ, {}, clear=True):
            self.naming._TITLE_MODEL = None
            title = self.naming.generate_conversation_name("t-1", fake_cp, self.conn)

        self.assertEqual(title, "Explain LangGraph checkpointing in simple...")
        stored = self.naming.retrieve_conversation_names(self.conn)
        self.assertEqual(stored["t-1"], "Explain LangGraph checkpointing in simple...")

    def test_llm_title_generation_and_quote_stripping(self):
        from langchain_core.messages import HumanMessage

        fake_cp = MagicMock()
        fake_cp.get_tuple.return_value = types.SimpleNamespace(
            checkpoint={
                "channel_values": {
                    "messages": [HumanMessage(content="What is FAISS vector search?")]
                }
            }
        )

        fake_model = MagicMock()
        fake_model.invoke.return_value = types.SimpleNamespace(content='  "FAISS Vector Search Overview"  ')

        with patch.object(self.naming, "get_title_model", return_value=fake_model):
            title = self.naming.generate_conversation_name("t-2", fake_cp, self.conn)

        self.assertEqual(title, "FAISS Vector Search Overview")
        self.assertEqual(self.naming.retrieve_conversation_names(self.conn)["t-2"], "FAISS Vector Search Overview")


class TestBackendLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.temp_dir.name) / "test_chatbot.db"
        os.environ["AGENTFLOW_DB_PATH"] = str(cls.db_path)

        from App import backend

        cls.backend = backend

    @classmethod
    def tearDownClass(cls):
        cls.backend.conn.close()
        cls.temp_dir.cleanup()

    def setUp(self):
        self.backend._THREAD_RETRIEVERS.clear()
        self.backend._THREAD_METADATA.clear()

    def test_needs_web_search_word_boundaries(self):
        self.assertTrue(self.backend.needs_web_search("What is the latest AI news?"))
        self.assertTrue(self.backend.needs_web_search("Show Bitcoin price now"))
        self.assertTrue(self.backend.needs_web_search("Weather in Lahore today"))

        self.assertFalse(self.backend.needs_web_search("What is knowledge management?"))
        self.assertFalse(self.backend.needs_web_search("How do concurrent tasks work?"))
        self.assertFalse(self.backend.needs_web_search("Explain how to deliver value"))

    def test_missing_api_key_raises_clear_error(self):
        self.backend._SIMPLE_MODEL = None
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                self.backend.get_simple_model()
        self.assertIn("TOKENHARBOR_API_KEY", str(ctx.exception))

    def test_chat_node_routing_and_multiturn_tool_isolation(self):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        simple_mock = MagicMock()
        simple_mock.invoke.return_value = AIMessage(content="normal reply")

        tool_model_mock = MagicMock()
        tool_model_mock.invoke.return_value = AIMessage(content="tool call reply")

        config = {"configurable": {"thread_id": "thread-route"}}

        with patch.object(self.backend, "get_simple_model", return_value=simple_mock), patch.object(
            self.backend, "get_model_with_tools", return_value=tool_model_mock
        ):
            # Case 4: Normal question -> simple model
            res = self.backend.chat_node({"messages": [HumanMessage(content="Explain Python decorators")]}, config)
            self.assertEqual(res["messages"][0].content, "normal reply")
            self.assertEqual(simple_mock.invoke.call_count, 1)

            # Case 3: Web search question -> tool-enabled model
            res = self.backend.chat_node({"messages": [HumanMessage(content="What is the weather today?")]}, config)
            self.assertEqual(res["messages"][0].content, "tool call reply")
            self.assertEqual(tool_model_mock.invoke.call_count, 1)

            # Case 1: Tool executed in current turn -> simple model
            res = self.backend.chat_node(
                {
                    "messages": [
                        HumanMessage(content="What is the weather today?"),
                        AIMessage(content=""),
                        ToolMessage(content="Sunny, 24C", name="web_search"),
                    ]
                },
                config,
            )
            self.assertEqual(res["messages"][0].content, "normal reply")
            self.assertEqual(simple_mock.invoke.call_count, 2)

            # Regression test: Turn 2 after an earlier ToolMessage should NOT think a tool executed this turn
            res = self.backend.chat_node(
                {
                    "messages": [
                        HumanMessage(content="What is the weather today?"),
                        AIMessage(content=""),
                        ToolMessage(content="Sunny, 24C", name="web_search"),
                        AIMessage(content="It is sunny and 24C."),
                        HumanMessage(content="What is the latest stock news?"),
                    ]
                },
                config,
            )
            self.assertEqual(res["messages"][0].content, "tool call reply")
            self.assertEqual(tool_model_mock.invoke.call_count, 2)

    def test_chat_node_pdf_rag_context(self):
        from langchain_core.messages import AIMessage, HumanMessage

        fake_doc = types.SimpleNamespace(page_content="AgentFlow uses LangGraph and FAISS.")
        fake_retriever = MagicMock()
        fake_retriever.invoke.return_value = [fake_doc]

        self.backend._THREAD_RETRIEVERS["pdf-thread"] = fake_retriever
        self.backend._THREAD_METADATA["pdf-thread"] = {"filename": "guide.pdf", "documents": 1, "chunks": 1}

        simple_mock = MagicMock()
        simple_mock.invoke.return_value = AIMessage(content="From PDF: AgentFlow uses LangGraph.")

        with patch.object(self.backend, "get_simple_model", return_value=simple_mock):
            res = self.backend.chat_node(
                {"messages": [HumanMessage(content="What does AgentFlow use?")]},
                {"configurable": {"thread_id": "pdf-thread"}},
            )

        self.assertEqual(res["messages"][0].content, "From PDF: AgentFlow uses LangGraph.")
        sent_messages = simple_mock.invoke.call_args[0][0]
        self.assertIn("guide.pdf", sent_messages[0].content)
        self.assertIn("AgentFlow uses LangGraph and FAISS.", sent_messages[0].content)

    def test_ingest_pdf_validation_and_success(self):
        with self.assertRaises(ValueError):
            self.backend.ingest_pdf(b"", "t-empty", "empty.pdf")

        fake_doc = types.SimpleNamespace(page_content="Sample PDF paragraph about LangGraph.")
        with patch.object(self.backend, "PyPDFLoader") as loader_cls, patch.object(
            self.backend, "get_embeddings", return_value=MagicMock()
        ), patch.object(self.backend, "FAISS") as faiss_cls:
            loader_cls.return_value.load.return_value = [fake_doc]
            faiss_cls.from_documents.return_value.as_retriever.return_value = MagicMock()

            summary = self.backend.ingest_pdf(b"%PDF-1.4 fake bytes", "t-pdf", "sample.pdf")

        self.assertEqual(summary["filename"], "sample.pdf")
        self.assertEqual(summary["documents"], 1)
        self.assertEqual(summary["chunks"], 1)
        self.assertTrue(self.backend.thread_has_document("t-pdf"))
        self.assertEqual(self.backend.thread_document_metadata("t-pdf")["filename"], "sample.pdf")

    def test_web_search_handles_missing_key_and_results(self):
        with patch.dict(os.environ, {}, clear=True):
            result = self.backend.web_search.invoke({"query": "LangGraph"})
        self.assertIn("SERPER_API_KEY", result)

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps(
            {"organic": [{"title": "LangGraph Docs", "snippet": "Stateful AI workflows"}]}
        ).encode("utf-8")

        mock_conn = MagicMock()
        mock_conn.getresponse.return_value = mock_resp

        with patch.dict(os.environ, {"SERPER_API_KEY": "test-key"}), patch(
            "http.client.HTTPSConnection", return_value=mock_conn
        ):
            result = self.backend.web_search.invoke({"query": "LangGraph"})

        self.assertIn("LangGraph Docs: Stateful AI workflows", result)


class TestStreamlitFrontend(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        os.environ["AGENTFLOW_DB_PATH"] = str(Path(self.temp_dir.name) / "ui_test.db")
        from App import backend

        self.backend = backend

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_frontend_renders_and_handles_chat_and_new_chat(self):
        from langchain_core.messages import AIMessageChunk
        from streamlit.testing.v1 import AppTest

        def fake_stream(payload, config=None, stream_mode=None):
            yield (AIMessageChunk(content="Hello! "), {})
            yield (AIMessageChunk(content="I am AgentFlow."), {})

        with patch.object(self.backend, "retrieve_all_threads", return_value=[]), patch.object(
            self.backend, "retrieve_all_thread_names", return_value={}
        ), patch.object(self.backend, "generate_thread_name", return_value="Greeting Chat"), patch.object(
            self.backend.chatbot, "stream", side_effect=fake_stream
        ):
            at = AppTest.from_file(str(REPO_ROOT / "App" / "frontend.py")).run()
            self.assertFalse(at.exception)
            self.assertGreaterEqual(len(at.chat_input), 1)

            at.chat_input[0].set_value("Hello AgentFlow").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["message_history"]), 2)
            self.assertEqual(at.session_state["message_history"][0]["content"], "Hello AgentFlow")
            self.assertEqual(at.session_state["message_history"][1]["content"], "Hello! I am AgentFlow.")

            thread_id = at.session_state["thread_id"]
            self.assertEqual(at.session_state["thread_names"][thread_id], "Greeting Chat")

            # Click "New Chat" button in sidebar
            at.sidebar.button[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["message_history"], [])
            self.assertNotEqual(at.session_state["thread_id"], thread_id)

    def test_frontend_shows_error_gracefully_when_stream_fails(self):
        from streamlit.testing.v1 import AppTest

        with patch.object(self.backend, "retrieve_all_threads", return_value=[]), patch.object(
            self.backend, "retrieve_all_thread_names", return_value={}
        ), patch.object(
            self.backend.chatbot, "stream", side_effect=RuntimeError("TOKENHARBOR_API_KEY is not set")
        ):
            at = AppTest.from_file(str(REPO_ROOT / "App" / "frontend.py")).run()
            at.chat_input[0].set_value("Hi").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("TOKENHARBOR_API_KEY" in err.value for err in at.error))
            self.assertEqual(len(at.session_state["message_history"]), 1)

    def test_frontend_web_tool_stream_and_conversation_switch(self):
        from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
        from streamlit.testing.v1 import AppTest

        def fake_web_stream(payload, config=None, stream_mode=None):
            yield (AIMessageChunk(content="", tool_call_chunks=[{"name": "web_search"}]), {})
            yield (ToolMessage(content="Rainy 18C", name="web_search"), {})
            yield (AIMessageChunk(content="Today's weather is Rainy 18C."), {})

        saved_state = types.SimpleNamespace(
            values={
                "messages": [
                    HumanMessage(content="Old question"),
                    AIMessage(content="Old answer"),
                ]
            }
        )

        with patch.object(self.backend, "retrieve_all_threads", return_value=["prev-thread"]), patch.object(
            self.backend, "retrieve_all_thread_names", return_value={"prev-thread": "Previous Chat"}
        ), patch.object(self.backend, "generate_thread_name", return_value="Weather Check"), patch.object(
            self.backend.chatbot, "stream", side_effect=fake_web_stream
        ), patch.object(self.backend.chatbot, "get_state", return_value=saved_state):
            at = AppTest.from_file(str(REPO_ROOT / "App" / "frontend.py")).run()
            self.assertFalse(at.exception)

            at.chat_input[0].set_value("What is the weather today?").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["message_history"][1]["content"], "Today's weather is Rainy 18C.")

            # Click the saved conversation button ("Previous Chat") in sidebar
            prev_btn = [b for b in at.sidebar.button if b.label == "Previous Chat"][0]
            prev_btn.click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["thread_id"], "prev-thread")
            self.assertEqual(
                at.session_state["message_history"],
                [
                    {"role": "user", "content": "Old question"},
                    {"role": "assistant", "content": "Old answer"},
                ],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
