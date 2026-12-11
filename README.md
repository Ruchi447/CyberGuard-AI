# 🛡️ CyberGuard-AI

**An AI-powered Cybersecurity Chatbot**

## 📌 About the Project

CyberGuard-AI is a Python-based AI chatbot project designed to provide cybersecurity-related assistance through an intelligent intent classification system.

The project uses Natural Language Processing (NLP) techniques, TF-IDF vectorization, and a trained machine learning classifier to identify user intents and process chatbot queries.

The goal is to explore how Artificial Intelligence and Machine Learning can make cybersecurity information and assistance more accessible.

## ✨ Features

- AI-based chatbot functionality.
- Intent classification using Machine Learning.
- Text processing using TF-IDF vectorization.
- Pre-trained model for intent prediction.
- Security-related intent dataset.
- Interactive chatbot interface.

*Features should be adjusted if any of these are not implemented in the current application.*

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **NLP Technique:** TF-IDF Vectorization
- **Data Handling:** Pandas
- **Model Storage:** Pickle (.pkl)
- **Development Environment:** Jupyter Notebook

## 📂 Project Structure

```text
CyberGuard-AI/
│
├── assets/
│   └── cyber_header.png
│
├── data/
│   └── security_intents.csv
│
├── models/
│   ├── intent_classifier.pkl
│   └── tfidf_vectorizer.pkl
│
├── app.py
├── chatbot_development.ipynb
├── model_training.ipynb
├── requirements.txt
├── README.md
│
├── ss1.png
├── ss2.png
├── ss3.png
└── ss4.png
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Ruchi447/CyberGuard-AI.git
```

### 2. Navigate to the Project Directory

```bash
cd CyberGuard-AI
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

Follow the terminal instructions to access the chatbot.

## 🧠 Model Development

The project includes two Jupyter notebooks:

- **model_training.ipynb:** Used for developing and training the intent classification model.
- **chatbot_development.ipynb:** Used for chatbot development and experimentation.

The trained model and TF-IDF vectorizer are stored in the `models/` directory as pickle files.

## 📊 Dataset

The project uses `security_intents.csv`, which contains cybersecurity-related intent data used in the chatbot's intent classification workflow.

## 🖥️ Application Screenshots

Screenshots of the application:

![Screenshot 1](ss1.png)

![Screenshot 2](ss2.png)

![Screenshot 3](ss3.png)

![Screenshot 4](ss4.png)

## 🚀 Future Improvements

- Expand the cybersecurity knowledge base.
- Improve intent classification accuracy.
- Add more cybersecurity-related intents.
- Enhance chatbot response quality.
- Improve the user interface and user experience.

## 👩‍💻 Author

**Ruchi**

GitHub: [@Ruchi447](https://github.com/Ruchi447)

## 📄 License

This project is developed for educational and learning purposes.
