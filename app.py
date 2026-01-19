import streamlit as st
from trained_chatbot import hybrid_answer

st.set_page_config(page_title="University Chatbot", page_icon="🎓")
st.title("🎓 University Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["text"])

user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.messages.append({"role": "user", "text": user_input})

    intent, answer, score = hybrid_answer(user_input)

    st.session_state.messages.append({"role": "assistant", "text": answer})
    st.rerun()
