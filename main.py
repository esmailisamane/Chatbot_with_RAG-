import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    groq_api_key=GROQ_API_KEY
)


filepath = "pdf.pdf"
loader = PyPDFLoader(filepath)
documents = loader.load()


splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100)
docs = splitter.split_documents(documents)

embedding = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

vectordb = FAISS.from_documents(docs, embedding)

retriever = vectordb.as_retriever()


template = """
Answer the question based on the context below.
If you can't answer the question, reply "I don't know".

Context: {context}

Question: {question}
"""
prompt = PromptTemplate.from_template(template)
output_parser = StrOutputParser()

# RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=model,
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt}
)


while True:
    question = input("User: ")
    if question.lower() in ["exit", "quit"]:
        break
    answer = qa_chain.run(question)
    print("Assistant:", answer)
