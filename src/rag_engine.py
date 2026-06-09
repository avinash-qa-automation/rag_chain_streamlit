import os
from dotenv import load_dotenv

# ──────────────────────────────────────────
# LangChain Imports
# ──────────────────────────────────────────

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from langchain_openai import (
    OpenAIEmbeddings,
    ChatOpenAI,
)

from langchain_chroma import Chroma

# IMPORTANT:
# For LangChain >= 1.x use langchain_classic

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

# ──────────────────────────────────────────
# Load Environment Variables
# ──────────────────────────────────────────

load_dotenv()

# ──────────────────────────────────────────
# STEP 1: Load & Split Documents
# ──────────────────────────────────────────


def load_and_split(docs_path: str = "./docs") -> list:

    loader = DirectoryLoader(
        docs_path,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
        silent_errors=True,
    )

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    print(
        f"Loaded {len(documents)} files "
        f"→ {len(chunks)} chunks"
    )

    return chunks


# ──────────────────────────────────────────
# STEP 2: Build / Load Vector Store
# ──────────────────────────────────────────


def get_vector_store(
    chunks=None,
    persist_dir: str = "./chroma_db",
) -> Chroma:

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # Load Existing DB
    if os.path.exists(persist_dir) and os.listdir(persist_dir):

        print("Loading existing Chroma DB ...")

        return Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )

    # Create New DB
    print("Creating new Chroma DB ...")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )

    return vector_store


# ──────────────────────────────────────────
# STEP 3: Build Conversational RAG Chain
# ──────────────────────────────────────────


def build_rag_chain(vector_store: Chroma):

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
        },
    )

    # ------------------------------------------------
    # Contextualize Question
    # ------------------------------------------------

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

    # ------------------------------------------------
    # QA Prompt
    # ------------------------------------------------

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

    # ------------------------------------------------
    # Final RAG Chain
    # ------------------------------------------------

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain,
    )

    return rag_chain


# ──────────────────────────────────────────
# STEP 4: Ask Question
# ──────────────────────────────────────────


def ask(
    chain,
    question: str,
    chat_history: list,
):

    result = chain.invoke({
        "input": question,
        "chat_history": chat_history,
    })

    answer = result["answer"]

    # print("\n" + "=" * 60)

    print(f"Q: {question}")
    print(f"A: {answer}")

    retrieved_docs = result.get("context", [])

    print(
        f"\n--- Sources "
        f"({len(retrieved_docs)}) ---"
    )

    for doc in retrieved_docs:

        source = doc.metadata.get(
            "source",
            "unknown",
        )

        preview = (
            doc.page_content[:120]
            .replace("\n", " ")
        )

        # print(f"[{source}] {preview}...")

    # Attempt to extract token usage from the chain result
    tokens_info = None

    # Common locations where token/usage info may appear
    if isinstance(result, dict):
        # direct usage
        if "usage" in result and isinstance(result["usage"], dict):
            tokens_info = result["usage"]

        # some chains put LLM output under 'llm_output'
        if tokens_info is None and "llm_output" in result and isinstance(result["llm_output"], dict):
            lo = result["llm_output"]
            # typical shape: {'token_usage': {...}} or {'usage': {...}}
            if "token_usage" in lo and isinstance(lo["token_usage"], dict):
                tokens_info = lo["token_usage"]
            elif "usage" in lo and isinstance(lo["usage"], dict):
                tokens_info = lo["usage"]

        # some chains return a list under 'llm_outputs'
        if tokens_info is None and "llm_outputs" in result and isinstance(result["llm_outputs"], list):
            for item in result["llm_outputs"]:
                if isinstance(item, dict):
                    if "token_usage" in item and isinstance(item["token_usage"], dict):
                        tokens_info = item["token_usage"]
                        break
                    if "usage" in item and isinstance(item["usage"], dict):
                        tokens_info = item["usage"]
                        break

    # Print tokens information if found
    if tokens_info:
        # common OpenAI keys: prompt_tokens, completion_tokens, total_tokens
        pt = tokens_info.get("prompt_tokens") or tokens_info.get("input_tokens")
        ct = tokens_info.get("completion_tokens") or tokens_info.get("output_tokens")
        tt = tokens_info.get("total_tokens") or tokens_info.get("total")

        parts = []
        if pt is not None:
            parts.append(f"prompt={pt}")
        if ct is not None:
            parts.append(f"completion={ct}")
        if tt is not None:
            parts.append(f"total={tt}")

        if parts:
            print(f"\n--- Token usage: {' | '.join(parts)} ---")
        else:
            # fallback: print the raw dict
            print(f"\n--- Token usage: {tokens_info} ---")
    else:
        # Helpful debug output when token usage isn't found
        try:
            keys = list(result.keys()) if isinstance(result, dict) else []
        except Exception:
            keys = []

        def _short(x, n=400):
            try:
                s = repr(x)
            except Exception:
                s = str(type(x))
            return s if len(s) <= n else s[:n] + "..."

        print("\n--- Token usage: not available in chain result ---")
        if keys:
            print(f"Result top-level keys: {keys}")

            if "llm_output" in result and isinstance(result["llm_output"], dict):
                print("llm_output keys:", list(result["llm_output"].keys()))
                print("llm_output (short):", _short(result["llm_output"]))

            if "llm_outputs" in result and isinstance(result["llm_outputs"], list):
                print(f"llm_outputs length: {len(result['llm_outputs'])}")
                if len(result["llm_outputs"]) > 0 and isinstance(result["llm_outputs"][0], dict):
                    print("llm_outputs[0] keys:", list(result["llm_outputs"][0].keys()))
                    print("llm_outputs[0] (short):", _short(result["llm_outputs"][0]))

            # Also show any direct 'usage' value short form
            if "usage" in result:
                print("usage (short):", _short(result["usage"]))

        else:
            print("Result has no top-level keys or is not a dict. Full repr:", _short(result, 1000))

    # Update Chat History
    chat_history.append(
        HumanMessage(content=question)
    )

    chat_history.append(
        AIMessage(content=answer)
    )

    return answer


# ──────────────────────────────────────────
# STEP 5: Interactive Chat Loop
# ──────────────────────────────────────────


def chat_loop(chain):

    print(
        "\nRAG Chatbot ready. "
        "Type 'quit' to exit.\n"
    )

    chat_history = []

    while True:

        question = input("You: ").strip()

        if not question:
            continue

        if question.lower() in [
            "quit",
            "exit",
            "q",
        ]:
            break

        ask(
            chain,
            question,
            chat_history,
        )


# # ──────────────────────────────────────────
# # MAIN
# # ──────────────────────────────────────────

# if __name__ == "__main__":

#     # Load & Split Docs
#     chunks = load_and_split("./docs")

#     # Build / Load Chroma
#     vector_store = get_vector_store(chunks)

#     # Build RAG Chain
#     rag_chain = build_rag_chain(
#         vector_store
#     )

#     # Chat History
#     # chat_history = []

#     # ask(
#     #     rag_chain,
#     #     "How many sick days do employees get?",
#     #     chat_history,
#     # )

#     # Start Interactive Chatpy
#     chat_loop(rag_chain)