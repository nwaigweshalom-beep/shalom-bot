import streamlit as st
from graph import app as bot_app

st.set_page_config(page_title="Shalom Savory Spots", page_icon="🍲")
st.title("🍲 Shalom Savory Spots")
st.write("Welcome! What can I offer you today?")

if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.total = 0
    st.session_state.order_history = ""
    st.session_state.order_type = ""
    st.session_state.delivery_loc = ""
    st.session_state.payment_method = ""
    st.session_state.payment_shown = False

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.write(msg)

q = st.chat_input("Type your order here...")
if q:
    st.session_state.history.append(("user", q))
    with st.chat_message("user"):
        st.write(q)

    result = bot_app.invoke({
        "messages": st.session_state.history,
        "total": st.session_state.total,
        "order_history": st.session_state.order_history,
        "order_type": st.session_state.order_type,
        "delivery_location": st.session_state.delivery_loc,
        "payment_method": st.session_state.payment_method,
        "payment_shown": st.session_state.payment_shown,
    })
    st.session_state.total = result.get("total", st.session_state.total)
    st.session_state.order_history = result.get("order_history", "")
    st.session_state.order_type = result.get("order_type", "")
    st.session_state.delivery_loc = result.get("delivery_location", "")
    st.session_state.payment_method = result.get("payment_method", "")
    st.session_state.payment_shown = result.get("payment_shown", False)

    answer = result["messages"][-1].content
    st.session_state.history.append(("assistant", answer))
    with st.chat_message("assistant"):
        st.write(answer)
        st.caption(f"Total: N{st.session_state.total} | Order: {st.session_state.order_history}")