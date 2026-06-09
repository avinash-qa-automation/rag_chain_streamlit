import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv  

# 1. Set your API Key
load_dotenv()

# 2. Load and split your documents
loader = DirectoryLoader(
    "./docs",
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},  # prevents silent hangs on encoding issues
    show_progress=True
)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", " ", ""])
docs = text_splitter.split_documents(documents)

# print(f"Number of documents after splitting: {len(docs)}")
# print(f"Sample document content:\n{docs[0].page_content[:500]}")  # Print the first 500 characters of the first document

# 3. Initialize the embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# # 4. Create and persist the Chroma database
# # This saves the data locally into the "./chroma_db" directory
vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# # 5. Query the database (Similarity Search)
query = "What is the leave policy?"
matching_docs = vector_store.similarity_search(query, k=3)

# # Print the top match
#print(matching_docs[0].page_content)
#print(matching_docs[1].page_content)
#print(matching_docs[2].page_content)