# 📧 MailGuard AI - Email Spam Classifier

## 1. Project Overview

MailGuard AI is a machine learning-based Email Spam Classifier designed to identify whether an email message is legitimate (Ham) or Spam.

The system uses Natural Language Processing (NLP) to preprocess email text, TF-IDF to convert text into numerical features, and machine learning algorithms to classify the messages.

Three machine learning models were trained and compared:

- Naive Bayes
- Logistic Regression
- Support Vector Machine (SVM)

The Support Vector Machine achieved the best overall performance and was selected as the final classification model.

---

## 2. Features

The system provides the following features:

- 📧 Email spam detection
- 🧠 Natural Language Processing
- 🔍 Text preprocessing
- 📊 TF-IDF feature extraction
- 🤖 Multiple machine learning models
- 🏆 Automatic model comparison
- ⚡ Real-time email classification
- 📈 Model performance visualization
- 🔲 Confusion matrix visualization
- 🔤 Spam-indicating keyword visualization
- 🌐 Interactive Streamlit web interface

---

## 3. Technologies Used

### Programming Language

- Python

### Data Processing

- Pandas
- NumPy

### Natural Language Processing

- NLTK

### Machine Learning

- Scikit-learn
- Naive Bayes
- Logistic Regression
- Support Vector Machine

### Feature Extraction

- TF-IDF Vectorization

### Visualization

- Matplotlib
- Seaborn

### Web Application

- Streamlit

### Model Storage

- Joblib

---

## 4. Dataset

The project uses a spam message dataset containing:

- 5,572 total messages
- 4,825 legitimate (Ham) messages
- 747 Spam messages

The dataset contains two main fields:

- `v1` - Message label
- `v2` - Message text

Labels are converted into numerical values:

```text
Ham  → 0
Spam → 1