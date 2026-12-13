import streamlit as st
from RAG import app, llm
from judge import judgeLLM

st.title("🎓 College Assistant")

programme = st.sidebar.selectbox("Programme", ("BCA", "BBA", "B.Com (H)"))
use_judge = st.sidebar.toggle("Check answers with AI")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about academics or fees")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    conversation = [
        ("human" if m["role"] == "user" else "ai", m["content"])
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = app.invoke({"programme": programme, "messages": conversation})
        answer = result["messages"][-1].content
        context = result["retrieved_context"]
        st.markdown(answer)

        if use_judge and context != "NO_RETRIEVAL_NEEDED":
            verdict = judgeLLM(llm, context, answer)
            if "ALL SUPPORTED" in verdict:
                st.success("✅ All facts are supported by the documents.")
            else:
                st.warning(verdict)

    st.session_state.messages.append({"role": "assistant", "content": answer})