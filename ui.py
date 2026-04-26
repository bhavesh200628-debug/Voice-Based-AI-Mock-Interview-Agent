import gradio as gr
from agent import InterviewAgent
from voice import speech_to_text, text_to_speech

# Detect Gradio version to handle API differences
GRADIO_VERSION = int(gr.__version__.split(".")[0])


def build_ui():
    with gr.Blocks(title="AI Mock Interview Agent") as demo:
        gr.Markdown("# 🎤 Voice-Based AI Mock Interview Agent")
        gr.Markdown("Click **Start Interview** to begin. Record your answer and click **Submit Answer**.")

        # --- State ---
        agent_state = gr.State(None)
        chat_history = gr.State([])

        # --- Layout ---
        with gr.Row():
            with gr.Column(scale=1):
                role_dropdown = gr.Dropdown(
                    choices=["Software Engineer", "Product Manager", "Data Scientist", "Designer"],
                    value="Software Engineer",
                    label="Target Role"
                )
                level_dropdown = gr.Dropdown(
                    choices=["Beginner", "Intermediate", "Advanced"],
                    value="Beginner",
                    label="Difficulty Level"
                )
                start_btn = gr.Button("🚀 Start Interview", variant="primary")

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label="Interview Transcript", height=400)
                audio_output = gr.Audio(label="AI Voice", autoplay=True, interactive=False)

                with gr.Row():
                    # Gradio 4+ uses sources=[...], Gradio 3 uses source=
                    if GRADIO_VERSION >= 4:
                        audio_input = gr.Audio(sources=["microphone"], type="filepath", label="🎙 Record Your Answer")
                    else:
                        audio_input = gr.Audio(source="microphone", type="filepath", label="🎙 Record Your Answer")
                    submit_btn = gr.Button("Submit Answer")

        # --- Handlers ---
        def start_interview(role, level):
            try:
                agent = InterviewAgent(role=role, level=level)
                initial_question = agent.start_interview()

                state_dict = {
                    "role": agent.role,
                    "level": agent.level,
                    "last_question": agent.last_question,
                    "last_answer": agent.last_answer,
                    "history": agent.history
                }

                history = [("System", f"Interview started for **{role}** ({level}).")]
                history.append((None, initial_question))

                audio_path = text_to_speech(initial_question)
                return state_dict, history, history, audio_path, None

            except Exception as e:
                err = f"❌ Failed to start interview: {str(e)}"
                return None, [(None, err)], [(None, err)], None, None

        def process_user_turn(audio_path, state_dict, history):
            history = history or []

            if not state_dict:
                history.append((None, "⚠️ Please click 'Start Interview' first."))
                return state_dict, history, history, None, None

            if not audio_path:
                return state_dict, history, history, None, None

            # 1. STT
            user_text = speech_to_text(audio_path)
            history.append((user_text, None))

            fallback_phrases = ["I couldn't hear", "I'm sorry, I couldn't"]
            if any(p in user_text for p in fallback_phrases):
                audio_err = text_to_speech(user_text)
                history.append((None, user_text))
                return state_dict, history, history, audio_err, None

            # 2. Agent
            try:
                agent = InterviewAgent(role=state_dict["role"], level=state_dict["level"])
                agent.last_question = state_dict["last_question"]
                agent.last_answer = state_dict["last_answer"]
                agent.history = state_dict["history"]

                evaluation, next_question = agent.process_turn(user_text)

                state_dict["last_question"] = agent.last_question
                state_dict["last_answer"] = agent.last_answer
                state_dict["history"] = agent.history

                full_response = f"**[Evaluation]**\n{evaluation}\n\n**[Next Question]**\n{next_question}"
                history.append((None, full_response))

                audio_out = text_to_speech(next_question)
                return state_dict, history, history, audio_out, None

            except Exception as e:
                err_msg = f"❌ Agent error: {str(e)}"
                history.append((None, err_msg))
                return state_dict, history, history, None, None

        # --- Event Wiring ---
        start_btn.click(
            start_interview,
            inputs=[role_dropdown, level_dropdown],
            outputs=[agent_state, chat_history, chatbot, audio_output, audio_input]
        )

        submit_btn.click(
            process_user_turn,
            inputs=[audio_input, agent_state, chat_history],
            outputs=[agent_state, chat_history, chatbot, audio_output, audio_input]
        )

    return demo
