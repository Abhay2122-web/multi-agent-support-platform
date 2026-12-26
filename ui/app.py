import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import streamlit as st
from agents.pipeline import run_pipeline
from db.database import init_db, get_analytics, save_feedback

st.set_page_config(page_title="Multi-Agent Support Intelligence Platform", page_icon="🤖", layout="wide")
init_db()

st.title("🤖 Multi-Agent Customer Support Intelligence Platform")
st.caption("GUVI | HCL Capstone — Intake → Classification → RAG Retrieval → Response → Escalation → Learning")

tab_chat, tab_analytics = st.tabs(["💬 Support Chat & Agent Logs", "📊 Analytics & Feedback"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Quick Test Tickets")
        samples = [
            "My order ORD1021 is delayed by 4 days, where is my package?",
            "I was charged twice on my card for ORD2045! Fix this now!",
            "When will I get my refund for returned item ORD3312?",
            "I received a broken item in ORD9910, terrible experience!",
        ]
        for s in samples:
            if st.button(s[:48] + "...", use_container_width=True):
                st.session_state.pending_query = s

    query = st.chat_input("Enter a customer support ticket...")
    if "pending_query" in st.session_state:
        query = st.session_state.pop("pending_query")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("result"):
                r = m["result"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Category", r["category"])
                c2.metric("Priority", r["priority"])
                c3.metric("Confidence", f"{r['confidence']:.2f}")
                c4.metric("Escalated", "YES" if r["escalated"] else "NO")
                with st.expander("🔍 Agent Logs (Step-by-Step)"):
                    for step in r["history"]:
                        st.write(f"**{step['agent']}**: {step['message']}")
                with st.expander("📚 Retrieved RAG Sources"):
                    if r["retrieved_docs"]:
                        for d in r["retrieved_docs"]:
                            st.info(f"[{d['source']}] (score={d['score']}) **{d['title']}**\n\n{d['content']}")
                    else:
                        st.write("No matching knowledge base entries found.")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        result = run_pipeline(query)
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "result": result,
        })
        st.rerun()

with tab_analytics:
    stats = get_analytics()
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Total Tickets", stats["total_tickets"])
    a2.metric("Escalated", stats["escalated_tickets"])
    a3.metric("Automation Rate", f"{stats['automation_rate']}%")
    a4.metric("Avg Confidence", stats["avg_confidence"])

    if stats["by_category"]:
        st.subheader("Tickets by Category")
        st.bar_chart(stats["by_category"])

    st.subheader("Submit Feedback (Learning Loop)")
    with st.form("fb_form"):
        tid = st.number_input("Ticket ID", min_value=1, step=1)
        is_ok = st.selectbox("Was the response accurate?", ["Yes", "No"], index=0, key="fb_accurate")
        corr = st.text_area("Corrected response (optional)")
        notes = st.text_input("Notes (optional)")
        if st.form_submit_button("Save Feedback"):
            save_feedback(int(tid), is_ok == "Yes", corr, notes)
            st.success("Feedback saved to SQLite learning loop!")
