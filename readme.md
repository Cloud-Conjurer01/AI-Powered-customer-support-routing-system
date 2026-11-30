# AI-Powered Customer Support Routing System

An AI/ML-based system that automatically classifies customer support tickets, predicts their priority, and routes them to the appropriate support department using Machine Learning.

## Problem Statement

Customer support teams receive large volumes of tickets every day. Manually reading, classifying, prioritizing, and assigning these tickets takes time and may lead to incorrect routing and delayed responses.

## Solution

This project uses Machine Learning to analyze the subject and description of customer support tickets and predict three important outputs:

- **Ticket Type:** Incident, Problem, Request, or Change
- **Support Queue:** Appropriate department for handling the ticket
- **Priority:** High, Medium, or Low

A Streamlit web application provides an interface where users can enter ticket details and receive predictions.

## Tech Stack

- Python
- Scikit-learn
- Pandas and NumPy
- TF-IDF Vectorization
- Linear Support Vector Classifier (LinearSVC)
- Sentence-BERT
- Streamlit
- Matplotlib
- Joblib
- Google Colab

## Dataset

- **Source:** Hugging Face – Customer Support Tickets
- **Original Dataset:** 61,765 records
- **Final Selected Dataset:** 45,515 records
- **Input Features:** Ticket subject and body
- **Train-Test Split:** 80:20

## Model Development

### 1. Ticket Type Classification

TF-IDF with LinearSVC was used to classify tickets into Incident, Problem, Request, and Change.

- Accuracy: **90.11%**
- Macro F1-score: **0.9023**

### 2. Support Queue Prediction

A separate LinearSVC model predicts the appropriate support department among seven selected queues.

- Accuracy: **72.73%**
- Macro F1-score: **0.7303**

### 3. Priority Prediction

A separate LinearSVC model predicts ticket priority.

- Accuracy: **75.47%**
- Macro F1-score: **0.7388**

### 4. Model Comparison

TF-IDF with LinearSVC was compared with Sentence-BERT embeddings and LinearSVC for ticket classification. TF-IDF performed better in our experiment.

A bilingual versus English-only training comparison was also conducted for support queue prediction.

## Streamlit Application

The project includes a Streamlit web application that accepts ticket subject and description and displays:

- Predicted Ticket Type
- Recommended Support Queue
- Predicted Priority

Predictions should be reviewed by support staff before taking action.

## Project Structure

```text
AI-Powered-Customer-Support-Routing-System/
│
├── notebooks/
│   └── Customer_Support_Routing_Final.ipynb
│
├── app/
│   └── app.py
│
├── saved_models/
│   ├── ticket_type_model.pkl
│   ├── ticket_type_vectorizer.pkl
│   ├── queue_model.pkl
│   ├── queue_vectorizer.pkl
│   ├── priority_model.pkl
│   └── priority_vectorizer.pkl
│
├── evaluation_results/
│   ├── model_comparison.png
│   ├── Ticket_Type_confusion_matrix.png
│   ├── Support_Queue_confusion_matrix.png
│   └── Priority_confusion_matrix.png
│
├── final_model_results.csv
├── model_comparison.csv
├── requirements.txt
└── README.md
```

## Future Scope

- Sentiment analysis of customer tickets
- Duplicate ticket detection
- Improved classification of Incident and Problem tickets
- Model performance optimization
- Deployment on a cloud platform

## Author

**Abhinav Sharma**  
B.Tech CSE (AI & DS)  
GLA University, Greater Noida
