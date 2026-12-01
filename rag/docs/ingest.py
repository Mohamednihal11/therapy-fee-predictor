from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma

loader = DirectoryLoader("rag/docs", glob="*.txt", loader_cls=TextLoader)
docs = loader.load()
print("Files loaded:", len(docs))

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_documents(docs)
print("Chunks created:", len(chunks))

embeddings = FastEmbedEmbeddings()
Chroma.from_documents(chunks, embeddings, persist_directory="rag/chroma_db")
print("Saved to ChromaDB")