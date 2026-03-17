from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from datasets import load_dataset
from langchain.chains import RetrievalQA
import warnings
warnings.filterwarnings("ignore")
from langchain.prompts import PromptTemplate
# import torch
# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# from langchain.chains.retrieval_qa.base import RetrievalQA
# from langchain_community.chains import RetrievalQA


dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train[:2000]")
# loader = TextLoader(dataset)
# documents = loader.load()

documents = []
for item in dataset:
    text = item['text']
    documents.append(Document(page_content=text))
text_splitter=CharacterTextSplitter(chunk_size=200, chunk_overlap=50    )
docs = text_splitter.split_documents(documents)

embedding =  HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(docs,embedding)
retriever = db.as_retriever(search_kwargs={'k':2})

pipe = pipeline('text2text-generation',model="google/flan-t5-large",max_new_tokens=100,do_sample=True,temperature=1.7)
# print(pipe("Define physics in one single senetence."))
llm  = HuggingFacePipeline(pipeline=pipe)  


prompt=PromptTemplate(
    input_variables=['context',"question"],
    template='''
        You are an intelligent AI assistant.

        If the context is useful, use it.
        If the context is not helpful, answer from your own knowledge.
        please build your own sentence based on input and augmented data,every time
        dont generate deterministic answer, try to be creative and give a unique answer every time, even if the question is the same.
        Context:
        {context}

        Question:
        {question}

        Give a clear and complete answer:
    '''
)
qa_chain = RetrievalQA.from_chain_type(llm=llm,retriever=retriever, chain_type='stuff',chain_type_kwargs={'prompt':prompt})
while True:
    query = input("You: ")
    if query == "exit":
        break

    response = qa_chain.invoke({'query':query})
    print("Bot:", response['result'])
    
# docs = retriever.get_relevant_documents("what is newton's first law of motion")

# for i, doc in enumerate(docs):
#     print(f"\n--- Doc {i} ---\n")
#     print(doc.page_content[:300])