
import os
import joblib
import streamlit as st

st.set_page_config(
    page_title="AI Customer Support Routing",
    page_icon="🎫",
    layout="wide"
)

PROJECT_DIR = "/content/drive/MyDrive/Customer_Support_Project_Final"
MODEL_DIR = os.path.join(PROJECT_DIR, "saved_models")

@st.cache_resource
def load_models():
    ticket_model = joblib.load(os.path.join(MODEL_DIR, "ticket_type_model.pkl"))
    ticket_vectorizer = joblib.load(os.path.join(MODEL_DIR, "ticket_type_vectorizer.pkl"))
    queue_model = joblib.load(os.path.join(MODEL_DIR, "queue_model.pkl"))
    queue_vectorizer = joblib.load(os.path.join(MODEL_DIR, "queue_vectorizer.pkl"))
    priority_model = joblib.load(os.path.join(MODEL_DIR, "priority_model.pkl"))
    priority_vectorizer = joblib.load(os.path.join(MODEL_DIR, "priority_vectorizer.pkl"))
    return (ticket_model, ticket_vectorizer, queue_model, queue_vectorizer,
            priority_model, priority_vectorizer)

(ticket_model, ticket_vectorizer, queue_model, queue_vectorizer,
 priority_model, priority_vectorizer) = load_models()

st.title("🎫 AI-Powered Customer Support Routing System")
st.subheader("Intelligent Ticket Classification and Routing")
st.write("Enter a customer complaint to predict its ticket type, support queue, and priority.")

st.divider()
subject = st.text_input("Ticket Subject")
description = st.text_area("Ticket Description", height=160)

if st.button("Predict Ticket Details", use_container_width=True):
    if not subject.strip() and not description.strip():
        st.warning("Please enter a subject or description.")
    else:
        combined_text = subject + " " + description

        ticket_prediction = ticket_model.predict(
            ticket_vectorizer.transform([combined_text])
        )[0]
        queue_prediction = queue_model.predict(
            queue_vectorizer.transform([combined_text])
        )[0]
        priority_prediction = priority_model.predict(
            priority_vectorizer.transform([combined_text])
        )[0]

        st.divider()
        st.subheader("📊 Prediction Results")
        col1, col2, col3 = st.columns(3)
        col1.metric("Ticket Type", str(ticket_prediction))
        col2.metric("Support Queue", str(queue_prediction))
        col3.metric("Priority", str(priority_prediction).upper())

        st.success("Predictions generated successfully!")
        st.caption("Predictions should be reviewed by support staff before taking action.")
