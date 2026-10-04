from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

DOCUMENT_PATH = "data/knowledge.txt"

CHUNK_SIZE = 40
CHUNK_OVERLAP = 10
TOP_K = 2

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"


# --------------------------------------------------
# 3. Load document
# --------------------------------------------------

loader = TextLoader(
    DOCUMENT_PATH,
    encoding="utf-8"
)

documents = loader.load()


# --------------------------------------------------
# 4. Split document into chunks
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    separators=[" ", ""],
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=lambda text: len(text.split()),
    keep_separator=False,
)

chunks = text_splitter.split_documents(documents)


# Add chunk IDs for easier debugging / source display
for index, chunk in enumerate(chunks, start=1):
    chunk.metadata["chunk_id"] = index


# --------------------------------------------------
# 5. Create embedding model
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# --------------------------------------------------
# 6. Create vector store
# --------------------------------------------------

vector_store = InMemoryVectorStore(
    embedding=embeddings
)

vector_store.add_documents(chunks)


# --------------------------------------------------
# 7. Create LLM
# --------------------------------------------------

llm = ChatGroq(
    model=LLM_MODEL,
    temperature=0
)


# --------------------------------------------------
# 8. Create prompt
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
You are a question-answering assistant.

Answer the question using only the provided context.

If the answer cannot be found in the context,
say: "I don't know based on the provided document."

Context:
{context}

Question:
{question}

Answer:
"""
)


# --------------------------------------------------
# 9. Create LangChain pipeline
# --------------------------------------------------

chain = prompt | llm


# --------------------------------------------------
# 10. Get user question
# --------------------------------------------------

question = input("\nAsk a question: ")


# --------------------------------------------------
# 11. Retrieve relevant chunks
# --------------------------------------------------

retrieved_documents = vector_store.similarity_search(
    question,
    k=TOP_K
)


# --------------------------------------------------
# 12. Display retrieved chunks
# --------------------------------------------------

print("\n--- Retrieved Chunks ---")

for document in retrieved_documents:

    chunk_id = document.metadata.get(
        "chunk_id",
        "unknown"
    )

    print(f"\nChunk {chunk_id}")
    print(document.page_content)


# --------------------------------------------------
# 13. Build context
# --------------------------------------------------

context = "\n\n".join(
    document.page_content
    for document in retrieved_documents
)


# --------------------------------------------------
# 14. Ask the LLM
# --------------------------------------------------

response = chain.invoke(
    {
        "context": context,
        "question": question,
    }
)


# --------------------------------------------------
# 15. Display final answer
# --------------------------------------------------

print("\n--- Answer ---")
print(response.content)