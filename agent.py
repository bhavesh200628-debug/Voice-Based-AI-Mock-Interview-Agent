from tools import generate_question, evaluate_answer

class InterviewAgent:
    def __init__(self, role: str, level: str):
        self.role = role
        self.level = level
        self.last_question = None
        self.last_answer = None
        self.history = [] # Lightweight memory

    def start_interview(self) -> str:
        """Starts the interview by generating the first question."""
        question = generate_question(role=self.role, level=self.level)
        self.last_question = question
        return question

    def process_turn(self, answer: str) -> tuple[str, str]:
        """
        Processes a user's answer, evaluates it, and generates the next question.
        Returns: (evaluation, next_question)
        """
        self.last_answer = answer
        
        # 1. Evaluate the answer (LLM Call 1)
        evaluation = evaluate_answer(question=self.last_question, answer=self.last_answer)
        
        # Keep lightweight context (e.g. what was just discussed) to avoid token explosion
        context = f"Last topic was based on: {self.last_question}. Evaluation score context: {evaluation.split(chr(10))[0]}"
        
        # 2. Generate next question (LLM Call 2)
        next_question = generate_question(role=self.role, level=self.level, context=context)
        
        # Update memory
        self.history.append({"question": self.last_question, "answer": self.last_answer, "evaluation": evaluation})
        self.last_question = next_question
        
        return evaluation, next_question
