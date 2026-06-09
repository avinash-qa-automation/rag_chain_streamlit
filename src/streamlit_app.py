import time
import streamlit as st

from rag_engine import (
    load_and_split,
    get_vector_store
)
from langchain_openai import ChatOpenAI
from langchain_classic.chains import (
    create_history_aware_retriever,
)
from langchain_classic.chains.retrieval import (
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)
from langchain_community.callbacks.manager import (
    get_openai_callback,
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="Advanced RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)
st.title("🤖 Advanced RAG Chatbot")
# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
st.sidebar.header("⚙️ Settings")
MODEL_OPTIONS = [
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4.1",
]
selected_model = st.sidebar.selectbox(
    "Select Model",
    MODEL_OPTIONS,
    index=0,
)
temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.1,
)
retriever_k = st.sidebar.slider(
    "Retriever K",
    min_value=1,
    max_value=10,
    value=4,
)
show_sources = st.sidebar.checkbox(
    "Show Sources",
    value=True,
)
# ---------------------------------------------------
# CLEAR CHAT
# ---------------------------------------------------
if st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()

# ---------------------------------------------------
# SESSION STATE
# ---------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------------------
# CACHE VECTOR STORE
# ---------------------------------------------------

@st.cache_resource
def initialize_vector_store():
    chunks = load_and_split("./docs")
    vector_store = get_vector_store(chunks)
    return vector_store
vector_store = initialize_vector_store()

# ---------------------------------------------------
# BUILD DYNAMIC RAG CHAIN
# ---------------------------------------------------

def build_dynamic_rag_chain():
    llm = ChatOpenAI(
        model=selected_model,
        temperature=temperature,
    )
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": retriever_k,
            "fetch_k": 10,
        },
    )

    # --------------------------------------------
    # Contextualize Question
    # --------------------------------------------

    contextualize_q_system_prompt = (
        "Given a chat history and the latest user "
        "question which might reference context "
        "in the chat history, formulate a standalone "
        "question which can be understood without "
        "the chat history. "
        "Do NOT answer the question."
    )

    contextualize_q_prompt = (
        ChatPromptTemplate.from_messages([
            (
                "system",
                contextualize_q_system_prompt,
            ),
            MessagesPlaceholder(
                variable_name="chat_history"
            ),
            ("human", "{input}"),
        ])
    )

    history_aware_retriever = (
        create_history_aware_retriever(
            llm,
            retriever,
            contextualize_q_prompt,
        )
    )

    # --------------------------------------------
    # QA Prompt
    # --------------------------------------------

    qa_system_prompt = """
    You are a helpful AI assistant with access to company documents.

    Rules:

    1. If the user's question is about the documents,
    use the provided context to answer.

    2. If the answer exists in the context,
    prioritize the context.

    3. If the question is general conversation,
    greetings, or about your capabilities,
    answer normally as an AI assistant.

    4. If the question requires document-specific information
    but the answer is not found in the context,
    say:
    "I couldn't find that information in the documents."

    Keep answers concise, clear, and factual.

    Context:
    {context}
    """
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder(
            variable_name="chat_history"
        ),
        ("human", "{input}"),
    ])

    question_answer_chain = (
        create_stuff_documents_chain(
            llm,
            qa_prompt,
        )
    )

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain,
    )

    return rag_chain

# ---------------------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------------------

for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# ---------------------------------------------------
# CHAT INPUT
# ---------------------------------------------------

user_input = st.chat_input(
    "Ask something about your documents..."
)

if user_input:
    # --------------------------------------------
    # Store User Message
    # --------------------------------------------
    st.session_state.chat_history.append(
        HumanMessage(content=user_input)
    )
    # --------------------------------------------
    # Show User Message
    # --------------------------------------------
    with st.chat_message("user"):
        st.markdown(user_input)
    # --------------------------------------------
    # Build RAG Chain
    # --------------------------------------------
    rag_chain = build_dynamic_rag_chain()
    # --------------------------------------------
    # Assistant Response
    # --------------------------------------------
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start_time = time.time()
            with get_openai_callback() as cb:
                result = rag_chain.invoke({
                    "input": user_input,
                    "chat_history": st.session_state.chat_history,
                })
                answer = result["answer"]
                elapsed = time.time() - start_time
                total_tokens = cb.total_tokens
                prompt_tokens = cb.prompt_tokens
                completion_tokens = cb.completion_tokens
                total_cost = cb.total_cost
            st.markdown(answer)
            # ----------------------------------------
            # METRICS
            # ----------------------------------------
            st.caption(
                f"""
Model: {selected_model} | 
Temperature: {temperature} | 
Prompt Tokens: {prompt_tokens} | 
Completion Tokens: {completion_tokens} | 
Total Tokens: {total_tokens} | 
Cost: ${total_cost:.6f} | 
Response Time: {elapsed:.2f}s
"""
            )

    # --------------------------------------------
    # Save Assistant Message
    # --------------------------------------------
    st.session_state.chat_history.append(
        AIMessage(content=answer)
    )
    # --------------------------------------------
    # SOURCES
    # --------------------------------------------
    if show_sources:
        retrieved_docs = result.get(
            "context",
            []
        )
        if retrieved_docs:
            with st.expander("📚 Sources"):
                for i, doc in enumerate(
                    retrieved_docs,
                    start=1,
                ):
                    source = doc.metadata.get(
                        "source",
                        "unknown",
                    )
                    preview = (
                        doc.page_content[:300]
                        .replace("\n", " ")
                    )
                    st.markdown(
                        f"### Source {i}"
                    )
                    st.code(source)
                    st.write(preview)