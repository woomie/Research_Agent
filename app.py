import streamlit as st

from agent import iter_agent_events

st.set_page_config(page_title="Research ReAct Agent", layout="centered")
st.title("Research ReAct Agent")

if "api_messages" not in st.session_state:
    st.session_state.api_messages = []
if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []


def render_ui_messages(messages: list):
    for msg in messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        elif msg["role"] == "assistant":
            with st.chat_message("assistant"):
                st.markdown(msg["content"])
        elif msg["role"] == "observation":
            with st.chat_message("assistant"):
                st.markdown("**Observation**")
                st.text(
                    msg["content"]
                    if len(msg["content"]) <= 12000
                    else msg["content"][:12000] + "\n… (truncated)"
                )
        elif msg["role"] == "tool":
            # legacy session rows: show observation only when a result exists
            if msg.get("result"):
                with st.chat_message("assistant"):
                    st.markdown("**Observation**")
                    st.text(
                        msg["result"]
                        if len(msg["result"]) <= 12000
                        else msg["result"][:12000] + "\n… (truncated)"
                    )


with st.sidebar:
    st.header("Session")
    if st.button("Clear conversation"):
        st.session_state.api_messages = []
        st.session_state.ui_messages = []
        st.rerun()
    st.caption(
        "Conversation is kept in this browser session. "
        "Clear resets both the visible chat and the agent API history."
    )

if prompt := st.chat_input("Ask a research question…"):
    st.session_state.ui_messages.append({"role": "user", "content": prompt})

    status = st.status("Working…", expanded=True)
    gathering_line_shown = False

    try:
        for event in iter_agent_events(prompt, st.session_state.api_messages):
            if event["type"] == "assistant_text":
                # Model may still emit brief text; keep it out of the user-visible chat.
                pass

            elif event["type"] == "tool_call":
                if not gathering_line_shown:
                    status.write("_Gathering information…_")
                    gathering_line_shown = True

            elif event["type"] == "tool_result":
                preview = event["result"]
                status.markdown("**Observation**")
                status.text(preview[:1500] + ("…" if len(preview) > 1500 else ""))
                st.session_state.ui_messages.append(
                    {"role": "observation", "content": event["result"]}
                )

            elif event["type"] == "done":
                status.update(label="Done", state="complete", expanded=False)
                if event.get("text"):
                    st.session_state.ui_messages.append(
                        {"role": "assistant", "content": event["text"]}
                    )

            elif event["type"] == "error":
                status.update(label="Error", state="error", expanded=True)
                err = event.get("message", "Unknown error")
                status.error(err)
                st.session_state.ui_messages.append(
                    {"role": "assistant", "content": f"**Error:** {err}"}
                )
    except Exception as e:
        status.update(label="Error", state="error", expanded=True)
        status.exception(e)
        st.session_state.ui_messages.append(
            {"role": "assistant", "content": f"**Error:** {e}"}
        )

render_ui_messages(st.session_state.ui_messages)
