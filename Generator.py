from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv()

class Generator:
    def __init__(self):
        pass

    def generate_answer(self, query, relevant_chunks):
        context = "\n".join(relevant_chunks)
        prompt = PromptTemplate(
            input_variables=["context", "query"],
            template="""
            answer the question based on the provided context. If the answer is not found in the context, say "I don't know".\n\n
            Context: {context}\n\nQuestion: {query}\n\nAnswer:
            """
        )
        
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key = os.getenv("GOOGLE_API_KEY"))
        parser = StrOutputParser()
        rag_chain = prompt | llm | parser
        answer = rag_chain.invoke({"context": context, "query": query})

        return answer.strip()