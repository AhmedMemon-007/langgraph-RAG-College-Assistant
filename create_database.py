from langchain_huggingface import HuggingFaceEmbeddings,ChatHuggingFace,HuggingFaceEndpoint
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
import os
from dotenv import load_dotenv
load_dotenv()

llm=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llmr = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",
    task="text-generation",
    temperature=0.3
)
model = ChatHuggingFace(llm=llmr)

def database(path : str):

    folder = f"{path}_retriever"
        
    if os.path.exists(folder):
        vectorstore= Chroma(persist_directory=folder, embedding_function=llm)
    else:
        loader=PyPDFLoader(path)
        data=loader.load()

        splitter=RecursiveCharacterTextSplitter(
            chunk_size=1000,chunk_overlap=200
        )
        chunks=splitter.split_documents(data)

        vectorstore= Chroma.from_documents(
            documents=chunks,embedding=llm,persist_directory=folder
        )

    retriever=vectorstore.as_retriever(
        search_type='mmr',
        search_kwargs={
            'k':2,
            'fetch_k':10,
            'lambda_mult':0.5
        }
    )
    return MultiQueryRetriever.from_llm(
        retriever=retriever,
        llm=model
    )



