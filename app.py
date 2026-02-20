import streamlit as st
from Augmentor import Augmentor
from Generator import Generator


st.title("Simple RAG System")

if "augmentor" not in st.session_state:
    st.session_state.augmentor = Augmentor()

augmentor = st.session_state.augmentor

user_query = st.text_input("Enter your question:")

if user_query:
    try:
        relevant_chunks = augmentor.retrieve_relevant_chunks(user_query)
        answer = Generator().generate_answer(user_query, relevant_chunks)
        st.write("Answer:", answer)
        st.write("Relevant Chunks:")
        for i, chunk in enumerate(relevant_chunks, 1):
            st.write(f"{i}. {chunk}")

    except Exception as e:
        st.error(f"An error occurred: {e}")