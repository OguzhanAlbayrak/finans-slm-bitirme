import streamlit as st
import requests
import json
import sseclient
import time
from datetime import datetime

# API endpoint URL - change if hosted elsewhere
API_URL = "http://localhost:8000"

st.set_page_config(page_title="DeepSeek Reasoner Chat", layout="wide")

# Initialize session state
if "selected_conversation_id" not in st.session_state:
    st.session_state.selected_conversation_id = None
if "conversations" not in st.session_state:
    st.session_state.conversations = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_reasoning" not in st.session_state:
    st.session_state.current_reasoning = ""

# Fetch conversations from API
def fetch_conversations():
    try:
        response = requests.get(f"{API_URL}/conversations")
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Failed to fetch conversations: {response.text}")
            return []
    except Exception as e:
        st.error(f"Error connecting to API: {str(e)}")
        return []

# Fetch messages for a conversation
def fetch_messages(conversation_id):
    try:
        response = requests.get(f"{API_URL}/conversations/{conversation_id}")
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Failed to fetch messages: {response.text}")
            return []
    except Exception as e:
        st.error(f"Error connecting to API: {str(e)}")
        return []

# Delete conversation
def delete_conversation(conversation_id):
    try:
        response = requests.delete(f"{API_URL}/conversations/{conversation_id}")
        if response.status_code == 200:
            st.success("Conversation deleted successfully")
            return True
        else:
            st.error(f"Failed to delete conversation: {response.text}")
            return False
    except Exception as e:
        st.error(f"Error connecting to API: {str(e)}")
        return False

# Send chat message and handle streaming response
def send_message(message, conversation_id=None):
    messages = [{"role": "user", "content": message}]
    
    data = {
        "messages": messages,
        "model": "deepseek-reasoner",
        "stream": True
    }
    
    if conversation_id:
        data["conversation_id"] = conversation_id
    
    try:
        with requests.post(f"{API_URL}/chat", json=data, stream=True) as response:
            client = sseclient.SSEClient(response)
            
            # Create placeholder for streaming content
            reasoning_placeholder = st.empty()
            content_placeholder = st.empty()
            
            reasoning_content = ""
            content = ""
            
            for event in client.events():
                if event.data:
                    data = json.loads(event.data)
                    
                    if data.get("type") == "reasoning":
                        reasoning_content += data.get("content", "")
                        reasoning_placeholder.markdown(f"**Reasoning:**\n{reasoning_content}")
                        st.session_state.current_reasoning = reasoning_content
                    
                    elif data.get("type") == "content":
                        content += data.get("content", "")
                        content_placeholder.markdown(f"**Response:**\n{content}")
                    
                    elif data.get("type") == "complete":
                        # Complete message received
                        st.session_state.current_reasoning = data.get("reasoning_content", "")
                        return {
                            "conversation_id": data.get("conversation_id"),
                            "content": data.get("content", ""),
                            "reasoning_content": data.get("reasoning_content", "")
                        }
            
            return None
                    
    except Exception as e:
        st.error(f"Error sending message: {str(e)}")
        return None

# Format date for display
def format_date(date_string):
    date_obj = datetime.fromisoformat(date_string.replace('Z', '+00:00'))
    return date_obj.strftime("%Y-%m-%d %H:%M")

# UI Layout
st.title("DeepSeek Reasoner Chat")

# Sidebar for conversations
with st.sidebar:
    st.header("Conversations")
    
    # Refresh conversations button
    if st.button("🔄 Refresh"):
        st.session_state.conversations = fetch_conversations()
    
    # New conversation button
    if st.button("➕ New Conversation"):
        st.session_state.selected_conversation_id = None
        st.session_state.messages = []
        st.session_state.current_reasoning = ""
    
    # Initial fetch of conversations if empty
    if not st.session_state.conversations:
        st.session_state.conversations = fetch_conversations()
    
    # Display conversations
    for conv in st.session_state.conversations:
        col1, col2 = st.columns([4, 1])
        with col1:
            if st.button(f"{conv['title']} ({format_date(conv['created_at'])})", key=f"conv_{conv['id']}"):
                st.session_state.selected_conversation_id = conv['id']
                st.session_state.messages = fetch_messages(conv['id'])
                st.session_state.current_reasoning = ""
        with col2:
            if st.button("🗑️", key=f"del_{conv['id']}"):
                if delete_conversation(conv['id']):
                    st.session_state.conversations = fetch_conversations()
                    if st.session_state.selected_conversation_id == conv['id']:
                        st.session_state.selected_conversation_id = None
                        st.session_state.messages = []
                        st.session_state.current_reasoning = ""
                st.rerun()

# Main chat area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Chat")
    
    # Display messages
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.info(msg["content"])
        else:
            st.success(msg["content"])
    
    # Message input
    with st.form("message_form", clear_on_submit=True):
        user_input = st.text_area("Your message:", height=100)
        submitted = st.form_submit_button("Send")
        
        if submitted and user_input:
            # Display user message
            st.info(user_input)
            
            # Send to API and get response
            response = send_message(user_input, st.session_state.selected_conversation_id)
            
            if response:
                st.session_state.selected_conversation_id = response["conversation_id"]
                # Refresh messages and conversations
                st.session_state.messages = fetch_messages(response["conversation_id"])
                st.session_state.conversations = fetch_conversations()
                st.rerun()

with col2:
    st.header("Reasoning")
    
    # Display current reasoning if available
    if st.session_state.current_reasoning:
        st.markdown(st.session_state.current_reasoning)
    
    # Show reasoning from selected message
    if st.session_state.messages:
        reasoning_messages = [m for m in st.session_state.messages if m["role"] == "assistant" and m.get("reasoning_content")]
        
        if reasoning_messages:
            selected_index = st.selectbox(
                "View reasoning for message:", 
                range(len(reasoning_messages)), 
                format_func=lambda i: f"Message {i+1}"
            )
            
            if selected_index is not None:
                st.markdown(reasoning_messages[selected_index]["reasoning_content"])

# Run with: streamlit run interface.py