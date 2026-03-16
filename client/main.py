import streamlit as st
from dotenv import load_dotenv
import requests
from requests.auth import HTTPBasicAuth
import os

# Load environment variables
load_dotenv()
API_URL = os.getenv("API_URL")

st.set_page_config(
    page_title="Healthcare RBAC RAG Chatbot",
    layout="centered"
)

# ------------------ Helper Functions ------------------

def get_error_message(res, default="Request failed"):
    """
    Safely extract error message from backend response
    (prevents JSONDecodeError)
    """
    try:
        return res.json().get("detail", default)
    except Exception:
        return res.text or default


def get_auth():
    return HTTPBasicAuth(
        st.session_state.username,
        st.session_state.password
    )

# ------------------ Session State ------------------

if "username" not in st.session_state:
    st.session_state.username = ""
    st.session_state.password = ""
    st.session_state.role = ""
    st.session_state.logged_in = False

# ------------------ Auth UI ------------------

def auth_ui():
    st.title("Healthcare RBAC RAG")
    st.subheader("Login or Signup")

    tab1, tab2 = st.tabs(["Login", "Signup"])

    # -------- Login --------
    with tab1:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")

        if st.button("Login"):
            res = requests.get(
                f"{API_URL}/login",
                auth=HTTPBasicAuth(username, password)
            )

            if res.status_code == 200:
                user_data = res.json()
                st.session_state.username = username
                st.session_state.password = password
                st.session_state.role = user_data["role"]
                st.session_state.logged_in = True
                st.success(f"Welcome {username}")
                st.rerun()
            else:
                st.error(get_error_message(res, "Login failed"))

    # -------- Signup --------
    with tab2:
        new_user = st.text_input("New Username", key="signup_user")
        new_pass = st.text_input("New Password", type="password", key="signup_pass")
        new_role = st.selectbox(
            "Choose Role",
            ["admin", "doctor", "nurse", "patient", "other"]
        )

        if st.button("Signup"):
            payload = {
                "username": new_user,
                "password": new_pass,
                "role": new_role
            }

            res = requests.post(
                f"{API_URL}/signup",
                json=payload
            )

            if res.status_code == 200:
                st.success("Signup successful! You can login.")
            else:
                st.error(get_error_message(res, "Signup failed"))

# ------------------ Upload Docs (Admin) ------------------

def upload_docs():
    st.subheader("Upload PDF for specific Role")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    role_for_doc = st.selectbox(
        "Target Role for docs",
        ["doctor", "nurse", "patient", "other"]
    )

    if st.button("Upload Document"):
        if not uploaded_file:
            st.warning("Please upload a file")
            return

        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "application/pdf"
            )
        }
        data = {"role": role_for_doc}

        res = requests.post(
            f"{API_URL}/upload_docs",
            files=files,
            data=data,
            auth=get_auth()
        )

        if res.status_code == 200:
            doc_info = res.json()
            st.success(f"Uploaded: {uploaded_file.name}")
            st.info(
                f"Doc ID: {doc_info['doc_id']} | "
                f"Access: {doc_info['accessible_to']}"
            )
        else:
            st.error(get_error_message(res, "Upload failed"))

# ------------------ Chat Interface ------------------

def chat_interface():
    st.subheader("Ask a healthcare question")
    msg = st.text_input("Your query")

    if st.button("Send"):
        if not msg.strip():
            st.warning("Please enter a query")
            return

        res = requests.post(
            f"{API_URL}/chat",
            data={"message": msg},
            auth=get_auth()
        )

        if res.status_code == 200:
            reply = res.json()
            st.markdown("### Answer")
            st.success(reply["answer"])

            if reply.get("sources"):
                st.markdown("**Sources:**")
                for src in reply["sources"]:
                    st.write(f"- {src}")
        else:
            st.error(get_error_message(res, "Something went wrong"))

# ------------------ Main Flow ------------------

if not st.session_state.logged_in:
    auth_ui()
else:
    st.title(f"Welcome, {st.session_state.username}")
    st.markdown(f"**Role:** `{st.session_state.role}`")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.session_state.password = ""
        st.session_state.role = ""
        st.rerun()

    if st.session_state.role == "admin":
        upload_docs()
        st.divider()
        chat_interface()
    else:
        chat_interface()
