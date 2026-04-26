import os
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from prompts import question_generation_prompt, evaluation_prompt

# Ensure GROQ_API_KEY is available in the environment before this is called
def get_llm():
    return ChatGroq(
        model_name="llama-3.1-8b-instant", 
        temperature=0.7,
        api_key=os.environ.get("GROQ_API_KEY")
    )

def generate_question(role: str, level: str, context: str = "") -> str:
    """
    Generates a single interview question based on role, level, and optional context.
    Uses exactly ONE LLM call.
    """
    llm = get_llm()
    chain = question_generation_prompt | llm | StrOutputParser()
    response = chain.invoke({"role": role, "level": level, "context": context})
    return response.strip()

def evaluate_answer(question: str, answer: str) -> str:
    """
    Evaluates the candidate's answer against the asked question.
    Returns structured feedback format using exactly ONE LLM call.
    """
    llm = get_llm()
    chain = evaluation_prompt | llm | StrOutputParser()
    response = chain.invoke({"question": question, "answer": answer})
    return response.strip()
