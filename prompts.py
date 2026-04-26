from langchain_core.prompts import PromptTemplate

# Defines the interviewer personality and overall instructions
system_prompt = """You are an expert, professional technical interviewer.
Rules:
- Ask exactly ONE question at a time.
- Wait for the candidate's answer.
- Evaluate the answer strictly.
- Provide structured, concise feedback.
- Continue the interview based on the candidate's performance."""

question_generation_prompt = PromptTemplate(
    template="""{system_prompt}

Context:
Role: {role}
Difficulty Level: {level}
Previous Topic/Answer Summary: {context}

Task:
Based on the role and difficulty level, generate exactly ONE clear, concise interview question for the candidate.
If a context is provided, you may use it to ask a relevant follow-up question. 
Do NOT include any extra conversational text. Return ONLY the question.

Question:""",
    input_variables=["role", "level", "context"],
    partial_variables={"system_prompt": system_prompt}
)

evaluation_prompt = PromptTemplate(
    template="""{system_prompt}

Task:
Evaluate the candidate's answer to the following interview question.

Question Asked: {question}
Candidate Answer: {answer}

Provide your evaluation STRICTLY in the following format. Keep it concise.
Do NOT generate long paragraphs.

Score: X/10
Strengths: [1 brief sentence]
Weaknesses: [1 brief sentence]
Suggested Improvement: [1 brief sentence]

Evaluation:""",
    input_variables=["question", "answer"],
    partial_variables={"system_prompt": system_prompt}
)
