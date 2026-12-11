from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage
import os


load_dotenv()

_TITLE_MODEL = None


# ============================================================
# HF MODEL FOR CONVERSATION NAMING
# ============================================================

def get_title_model():
    """Lazily initialize the HuggingFace title-generation model."""

    global _TITLE_MODEL

    if _TITLE_MODEL is not None:
        return _TITLE_MODEL

    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        return None

    hf_llm = HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=token,
        max_new_tokens=20,
        temperature=0.2,
    )
    _TITLE_MODEL = ChatHuggingFace(llm=hf_llm)
    return _TITLE_MODEL


def _fallback_title(user_message: str) -> str:
    """Create a short fallback title from the first user message."""

    words = user_message.strip().split()
    if not words:
        return "New Conversation"
    snippet = " ".join(words[:5])
    return f"{snippet}..." if len(words) > 5 else snippet


# ============================================================
# CREATE TABLE
# ============================================================

def create_conversation_names_table(conn):

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversation_names (
            thread_id TEXT PRIMARY KEY,
            conversation_name TEXT
        )
    """)

    conn.commit()


# ============================================================
# GENERATE NAME
# ============================================================

def generate_conversation_name(thread_id, checkpointer, conn):

    config = {"configurable": {"thread_id": thread_id}}

    # Get latest checkpoint
    checkpoint_tuple = checkpointer.get_tuple(config)

    if checkpoint_tuple is None:
        return None

    messages = checkpoint_tuple.checkpoint["channel_values"].get("messages", [])

    if not messages:
        return None

    # First human message
    user_message = None

    for message in messages:

        if isinstance(message, HumanMessage):
            user_message = message.content
            break

    if not user_message:
        return None


    title_model = get_title_model()
    title = ""

    if title_model is not None:
        # Generate title
        prompt = f"""
Generate a short and meaningful title for this conversation.

User message:
{user_message}

Rules:
- Maximum 5 words
- Describe the main topic
- Keep it natural
- No quotation marks
- No explanation
- Return ONLY the title

Title:
"""
        try:
            response = title_model.invoke(prompt)
            title = (response.content or "").strip().strip('"').strip("'")
        except Exception:
            title = ""

    if not title:
        title = _fallback_title(str(user_message))

    # Save title
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR REPLACE INTO conversation_names
        (thread_id, conversation_name)
        VALUES (?, ?)
    """, (thread_id, title))

    conn.commit()

    return title


# ============================================================
# RETRIEVE ALL NAMES
# ============================================================

def retrieve_conversation_names(conn):

    cursor = conn.cursor()

    cursor.execute("""
        SELECT thread_id, conversation_name
        FROM conversation_names
    """)

    rows = cursor.fetchall()

    return {
        thread_id: conversation_name
        for thread_id, conversation_name in rows
    }