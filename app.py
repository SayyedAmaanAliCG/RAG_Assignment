import streamlit as st
from langchain_community.document_loaders import CSVLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Aurora Skies Bot",
    layout="centered"
)

st.title("Aurora Skies Bot")
st.write("Ask any queries")

if "messages" not in st.session_state:
    st.session_state.messages = []

@st.cache_resource
def load_and_process_data():
    loader = CSVLoader('airline_faq.csv')
    documents = loader.load()
    
    print("Loaded documents from CSV.")

    text_splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    splits = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = FAISS.from_documents(splits, embeddings)
    
    retriever = vectorstore.as_retriever(search_kwargs={'k': 5})
    
    print("Created vector store and retriever.")

    return retriever

@st.cache_resource
def create_chain():
    llm = GoogleGenerativeAI(model="gemini-2.5-pro", 
                            google_api_key=os.getenv('GOOGLE_API_KEY'),
                            temperature=0.2)
    
    print("Initializing the RAG chain with Gemini LLM...")

    prompt = ChatPromptTemplate.from_template("""
                Answer the question based on the context only:
 
                Context: {context}
 
                Question: {question}""")


    chain = (
        {"context": load_and_process_data(), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

def main():
    try:
        print("Starting the Aurora Skies Bot application...")
        chain = create_chain()
        
        print("Chain created successfully.")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        if prompt := st.chat_input("Ask your question here..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = chain.invoke(prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()