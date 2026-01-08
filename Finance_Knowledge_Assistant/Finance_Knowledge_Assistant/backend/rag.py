from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document



def load_knowledge():
    files = [
        "data/trading.txt",
        "data/overview.txt",
        "data/loans.txt",
        "data/brokerage.txt",
        "data/insurance.txt"
    ]

    docs = []
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            docs.append(Document(page_content=f.read()))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    split_docs = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(split_docs, embeddings)
    return vectorstore
