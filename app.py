import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_chunks


st.title("Airtel Care Desk")


@st.cache_resource
def chunk_store(strategy):
    return build_chunks(strategy)


if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
asked = st.button("Ask", key="ask")

if asked:
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "Blocked: " + decision
    else:
        with open("outputs/rag_choice.json", encoding="utf-8") as handle:
            choice = json.load(handle)
        chunks = chunk_store(choice["strategy"])
        answer = answer_question(question, chunks, choice["k"], choice["threshold"])
        if answer in (FALLBACK, REFUSAL):
            st.error(answer)
        else:
            st.success(answer)
        outcome = answer
    st.session_state.history.append({"question": question, "outcome": outcome})

for entry in st.session_state.history:
    st.sidebar.markdown(entry["question"] + ": " + entry["outcome"])
    st.sidebar.divider()