
import streamlit as st
import joblib
import re
import numpy as np
from pathlib import Path
import base64


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CyberGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. LOAD TRAINED MODEL AND TF-IDF VECTORIZER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models" / "intent_classifier.pkl"
)

vectorizer = joblib.load(
    BASE_DIR / "models" / "tfidf_vectorizer.pkl"
)


# ============================================================
# 3. TEXT PREPROCESSING
# ============================================================

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# 4. RESPONSE DATABASE
# ============================================================

responses = {
    "greeting":
        "Hello! 👋 Welcome to CyberGuard AI. "
        "How can I help you stay safe online?",

    "goodbye":
        "Goodbye! 👋 Stay safe and secure online.",

    "thanks":
        "You're welcome! I'm happy to help with your cybersecurity questions.",

    "password_security":
        "🔐 **Password Security**\n\n"
        "• Use a long, unique password for every important account.\n"
        "• Avoid personal information and common words.\n"
        "• Consider using a trusted password manager.\n"
        "• Enable two-factor authentication wherever possible.",

    "two_factor_authentication":
        "🛡️ **Two-Factor Authentication (2FA)**\n\n"
        "2FA adds another verification step besides your password. "
        "For example, you may approve a login using an authenticator app "
        "or a security key. Enable it in your account's security settings.",

    "phishing":
        "🎣 **Phishing**\n\n"
        "Phishing is a cyberattack in which attackers trick users into "
        "revealing sensitive information through fake emails, messages, "
        "websites, or links.\n\n"
        "Check the sender and destination URL carefully. Avoid unexpected "
        "links, attachments, and requests for passwords or OTPs.",

    "malware":
        "Malware is malicious software designed to damage systems, steal "
        "information, disrupt operations, or gain unauthorized access. "
        "Keep software updated and avoid untrusted downloads.",

    "account_security":
        "Protect your accounts with unique passwords, two-factor "
        "authentication, secure recovery information, and regular "
        "reviews of recent login activity.",

    "suspicious_activity":
        "If you notice suspicious activity, use the service's official "
        "website or app to secure your account, change your password, "
        "review active sessions, and enable two-factor authentication.",

    "email_security":
        "For better email security, verify the sender, avoid suspicious "
        "links and attachments, use a strong password, and enable "
        "two-factor authentication.",

    "safe_browsing":
        "For safer browsing, check website addresses, use trusted websites, "
        "avoid suspicious downloads, and keep your browser updated.",

    "network_security":
        "Network security protects devices and networks from unauthorized "
        "access. Use strong Wi-Fi passwords, modern router security settings, "
        "and updated network devices.",

    "mobile_security":
        "Keep your smartphone updated, use a screen lock, install apps from "
        "trusted sources, and review app permissions regularly.",

    "device_protection":
        "Protect your devices by installing updates, using a screen lock, "
        "enabling appropriate security protections, and avoiding untrusted files.",

    "payment_security":
        "For safer online payments, use trusted websites and apps, enable "
        "transaction alerts, and never share your PIN, password, or OTP.",

    "security_incident":
        "If you suspect a security incident, secure the affected account or "
        "device, change relevant passwords from a trusted device, preserve "
        "useful evidence, and contact the relevant service or support team.",

    "privacy_security":
        "Protect your privacy by limiting personal information shared online, "
        "reviewing app permissions, and using available privacy settings.",

    "unknown":
        "I'm designed to help with cybersecurity-related questions. "
        "Try asking about passwords, phishing, malware, account security, "
        "privacy, or online safety."
}


# ============================================================
# 5. INTENT PREDICTION
# ============================================================

def predict_intent(query):
    clean_query = preprocess_text(query)
    query_tfidf = vectorizer.transform([clean_query])

    probabilities = model.predict_proba(query_tfidf)[0]
    predicted_index = np.argmax(probabilities)

    predicted_intent = model.classes_[predicted_index]
    confidence = float(probabilities[predicted_index])

    return predicted_intent, confidence


# ============================================================
# 6. GENERATE RESPONSE
# ============================================================

CONFIDENCE_THRESHOLD = 0.20


def get_response(query):
    clean_query = preprocess_text(query)

    # Handle greetings and common conversational messages
    if clean_query in [
        "hi", "hello", "hey", "hii", "hiii",
        "good morning", "good afternoon", "good evening"
    ]:
        return responses["greeting"], "greeting", 1.0

    if clean_query in ["bye", "goodbye", "see you", "see you later"]:
        return responses["goodbye"], "goodbye", 1.0

    if clean_query in ["thanks", "thank you", "thank you so much"]:
        return responses["thanks"], "thanks", 1.0

    # Lightweight rules for common security questions.
    # These supplement, rather than replace, the trained ML model.

    two_factor_terms = [
        "two factor", "two-factor", "2fa",
        "multi factor", "multifactor",
        "authentication app", "verification code"
    ]

    if any(term in query.lower() for term in two_factor_terms):
        intent = "two_factor_authentication"
        return responses[intent], intent, 1.0

    if any(term in clean_query for term in ["password", "passphrase"]):
        intent = "password_security"
        return responses[intent], intent, 1.0

    # Use the trained model for other queries
    intent, confidence = predict_intent(query)

    if confidence < CONFIDENCE_THRESHOLD or intent == "unknown":
        return responses["unknown"], "unknown", confidence

    return responses.get(intent, responses["unknown"]), intent, confidence


# ============================================================
# 7. CUSTOM INTERFACE STYLING
# ============================================================


st.markdown("""
<style>
    /* Main page */
    .stApp {
        background-color: #F4F7FB;
        color: #172B3A;
    }

    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"] {
        color: #172B3A;
    }

    /* Make regular text readable */
    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown h1,
    .stMarkdown h2,
    .stMarkdown h3,
    .stMarkdown h4,
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        color: #172B3A;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #10243A;
    }

    [data-testid="stSidebar"] * {
        color: #F3F7FC;
    }

    /* Header banner */
    .hero {
        background: linear-gradient(120deg, #10243A, #174C65);
        padding: 28px;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: #FFFFFF !important;
        margin-bottom: 8px;
    }

    .hero p {
        color: #E4F1F8 !important;
        font-size: 16px;
    }

    /* Section headings */
    .section-title {
        color: #173B56 !important;
        font-size: 21px;
        font-weight: 700;
        margin-top: 12px;
        margin-bottom: 12px;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE5EE;
        border-radius: 14px;
        padding: 12px;
        margin-bottom: 10px;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] strong {
        color: #172B3A !important;
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        background-color: #FFFFFF;
        border-radius: 12px;
    }

    [data-testid="stChatInput"] textarea {
        color: #172B3A !important;
        -webkit-text-fill-color: #172B3A !important;
        background-color: #FFFFFF !important;
    }

    
    /* Phishing checker text area */
    [data-testid="stTextArea"] textarea {
        color: #172B3A !important;
        -webkit-text-fill-color: #172B3A !important;
        background-color: #FFFFFF !important;
        caret-color: #172B3A !important;
    }

    /* Phishing checker placeholder */
    [data-testid="stTextArea"] textarea::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1 !important;
    }


    /* Input placeholder */
    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1;
    }

    /* Prediction details */
    [data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE5EE;
        border-radius: 10px;
    }

    /* Buttons */
    .stButton button {
        border-radius: 10px;
    }

    /* Sidebar phishing checker input */
    [data-testid="stSidebar"] [data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important;
        color: #172B3A !important;
        -webkit-text-fill-color: #172B3A !important;
        caret-color: #172B3A !important;
    }

    [data-testid="stSidebar"] [data-testid="stTextArea"] textarea::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1 !important;
    }

    
    /* Reduce space above and below the sidebar title */
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 0rem !important;
    }

    [data-testid="stSidebar"] h1 {
        margin-top: 0rem !important;
        margin-bottom: 0.2rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.3rem;
    }

    [data-testid="stSidebarHeader"] {
        height: 2rem !important;
        min-height: 0rem !important;
        padding: 0rem !important;
    }


    /* ===== SIDEBAR TEXT VISIBILITY FIX ===== */
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li,
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #F3F7FC !important;
    }

    /* Headings */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {
        color: #FFFFFF !important;
    }

    /* Smaller descriptive text */
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #C5D7E8 !important;
    }

    /* Keep the phishing text area readable */
    [data-testid="stSidebar"] [data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important;
        color: #172B3A !important;
        -webkit-text-fill-color: #172B3A !important;
        caret-color: #172B3A !important;
    }

    [data-testid="stSidebar"] [data-testid="stTextArea"] textarea::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1 !important;
    }

    
    /* Phishing checker: make expanded indicators readable */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background-color: #173B56 !important;
        border: 1px solid #466077 !important;
        border-radius: 10px !important;
    }

    [data-testid="stSidebar"] [data-testid="stExpander"] details,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        background-color: #173B56 !important;
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stExpander"] p,
    [data-testid="stSidebar"] [data-testid="stExpander"] li,
    [data-testid="stSidebar"] [data-testid="stExpander"] strong,
    [data-testid="stSidebar"] [data-testid="stExpander"] span {
        color: #F3F7FC !important;
    }

    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stCaptionContainer"] p {
        color: #C5D7E8 !important;
    }

    
</style>
""", unsafe_allow_html=True)



# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("# 🛡️ CyberGuard AI")
    st.caption("Your personal cybersecurity assistant")

    st.markdown("---")

    st.markdown("### 🛡️ Security Center")
    st.write(
        "Get quick guidance on protecting your accounts, "
        "recognizing online threats, and keeping your "
        "personal information safe."
    )

    st.markdown("### 🔐 Essential Safety Tips")
    st.markdown(
        "- Use unique passwords for important accounts.\n"
        "- Enable two-factor authentication.\n"
        "- Never share your OTP, PIN, or password.\n"
        "- Verify links before opening them.\n"
        "- Keep your apps and devices updated."
    )

    st.markdown("---")

    # Phishing checker in the sidebar
    st.markdown("### 🎣 Phishing Message Checker")
    st.caption(
        "Paste a suspicious message to check for common "
        "phishing warning signs."
    )

    sidebar_message = st.text_area(
        "Suspicious message",
        placeholder="Paste an email or SMS here...",
        height=130,
        key="sidebar_phishing_message"
    )

    if st.button(
        "🔎 Check Message",
        use_container_width=True,
        key="sidebar_check_phishing"
    ):
        if not sidebar_message.strip():
            st.warning("Please paste a message first.")
        else:
            message = sidebar_message.lower()

            warning_signs = {
                "Urgent or threatening language": [
                    "immediately", "urgent", "account blocked",
                    "account suspended", "will be closed",
                    "act now", "within 24 hours"
                ],
                "Requests for sensitive information": [
                    "password", "otp", "pin", "bank details",
                    "credit card", "verify your account"
                ],
                "Suspicious links or actions": [
                    "click here", "open this link",
                    "claim your prize", "download attachment",
                    "confirm your details"
                ],
                "Unexpected rewards or prizes": [
                    "you won", "winner", "free prize",
                    "claim your reward", "lottery"
                ]
            }

            findings = []

            for category, keywords in warning_signs.items():
                matched = [
                    word for word in keywords
                    if word in message
                ]

                if matched:
                    findings.append((category, matched))

            
            if findings:
                st.warning("⚠️ Potential phishing warning")
                st.write("This message contains suspicious patterns.")

                with st.expander("View detected indicators"):
                    for category, matched in findings:
                        st.markdown(f"**{category}**")
                        st.caption("Matched keywords: " + ", ".join(matched))

                st.markdown("### 🛡️ Stay safe")
                st.info(
                    "Don't click suspicious links or share passwords, "
                    "PINs, or OTPs. Verify the message through the "
                    "organization's official website or app."
                )

                st.caption(
                    "This is a keyword-based check, not a definitive "
                    "phishing verdict. A message without detected "
                    "warning signs may still be malicious."
                )

            else:
                st.success("No common warning signs detected.")

                st.info(
                    "This does not guarantee the message is safe. "
                    "Check the sender and verify suspicious requests "
                    "through official channels."
                )


    st.markdown("---")

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True,
        key="clear_chat_button"
    ):
        st.session_state.messages = []
        st.session_state.pending_query = None
        st.rerun()

    st.caption("Educational cybersecurity guidance")


# ============================================================
# 9. MAIN HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <h1>🛡️ CyberGuard AI</h1>
    <p>
        Your intelligent cybersecurity companion.
        Ask questions, understand online threats, and learn safer
        digital habits.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 10. WELCOME SECTION AND EXAMPLE QUESTIONS
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

if not st.session_state.messages:
    st.markdown(
        '<div class="section-title">How can I help you today?</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🔐 Password protection")
        st.caption("Learn how to create stronger passwords.")

        st.markdown("#### 🎣 Phishing awareness")
        st.caption("Understand fake emails, messages, and links.")

    with col2:
        st.markdown("#### 🔑 Account protection")
        st.caption("Learn about two-factor authentication.")

        st.markdown("#### 📱 Device safety")
        st.caption("Discover safer mobile and browsing habits.")

    st.markdown("---")

# ============================================================
# 11. DISPLAY CHAT HISTORY
# ============================================================

# Show example questions only before the conversation starts
if not st.session_state.messages:
    st.markdown("### 💡 Try asking")

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "🔐 How can I make my password stronger?",
            use_container_width=True,
            key="example_password"
        ):
            st.session_state.pending_query = (
                "How can I make my password stronger?"
            )

        if st.button(
            "🎣 What is a phishing email?",
            use_container_width=True,
            key="example_phishing"
        ):
            st.session_state.pending_query = (
                "What is a phishing email?"
            )

    with col2:
        if st.button(
            "🔑 What is two-factor authentication?",
            use_container_width=True,
            key="example_2fa"
        ):
            st.session_state.pending_query = (
                "What is two-factor authentication?"
            )

        if st.button(
            "🦠 What is malware?",
            use_container_width=True,
            key="example_malware"
        ):
            st.session_state.pending_query = "What is malware?"


# Display existing chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Display prediction details for assistant responses
        if message["role"] == "assistant" and "intent" in message:
            with st.expander("View prediction details"):
                st.write("Predicted intent:", message["intent"])
                st.write(
                    "Model confidence:",
                    f'{message["confidence"]:.1%}'
                )


# ============================================================
# 12. CHAT INPUT AND PROCESSING
# ============================================================

typed_query = st.chat_input("Ask a cybersecurity question...")

user_query = typed_query

# Use the question selected from the example buttons
if st.session_state.pending_query is not None:
    user_query = st.session_state.pending_query
    st.session_state.pending_query = None

if user_query:
    # Save the user's message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    # Get response, predicted intent, and confidence separately
    response, intent, confidence = get_response(user_query)

    # Save the chatbot response and prediction details
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "intent": intent,
        "confidence": confidence
    })

    # Refresh the interface
    st.rerun()

BASE_DIR = Path(__file__).resolve().parent
HEADER_IMAGE = BASE_DIR / "assets" / "cyber_header.png"

if HEADER_IMAGE.exists():
    with open(HEADER_IMAGE, "rb") as image_file:
        image_data = base64.b64encode(
            image_file.read()
        ).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: #F2F6FC;
        }}

        .hero {{
            background-image:
                linear-gradient(
                    90deg,
                    rgba(10, 30, 55, 0.94),
                    rgba(10, 30, 55, 0.48)
                ),
                url("data:image/png;base64,{image_data}");
            background-size: cover;
            background-position: center;
            padding: 35px;
            border-radius: 18px;
            min-height: 190px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}

        .hero h1 {{
            color: white !important;
        }}

        .hero p {{
            color: #E5F4FF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
