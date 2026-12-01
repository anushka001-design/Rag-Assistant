# app.py
import streamlit as st
import requests

# Page configuration
st.set_page_config(page_title="Internal Knowledge Assistant", page_icon="🏦")
st.title("🏦 Banking & ERP Knowledge Assistant")
st.caption("Ask questions about loan workflows, insurance claims, and more!")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # If it's an AI message, show the sources below it
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📚 View Sources"):
                for source in message["sources"]:
                    st.write(f"- {source}")

# Chat input box at the bottom
if prompt := st.chat_input("Ask a question about our products..."):
    # Add user message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepare the chat history in the format LangChain expects (alternating human/AI)
    langchain_history = []
    for msg in st.session_state.messages[:-1]: # Exclude the current prompt
        role = "human" if msg["role"] == "user" else "ai"
        langchain_history.append({"role": role, "content": msg["content"]})

    # Call the FastAPI backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking and searching documents..."):
            try:
                # Send request to FastAPI
                response = requests.post(
                    "http://localhost:8000/chat",
                    json={"question": prompt, "chat_history": langchain_history}
                )
                data = response.json()
                
                answer = data["answer"]
                sources = data["sources"]
                
                # Display the answer
                st.markdown(answer)
                
                # Display sources in an expandable box
                with st.expander("📚 View Sources"):
                    for source in sources:
                        st.write(f"- {source}")
                        
                # Save assistant message to history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "sources": sources
                })
                
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")
                st.info("Make sure FastAPI is running on port 8000!")