from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma

embeddings = FastEmbedEmbeddings()
db = Chroma(persist_directory="rag/chroma_db", embedding_function=embeddings)

question = "How long is one session?"
results = db.similarity_search(question, k=2)

for r in results:
    print(r.page_content)
    print("---")