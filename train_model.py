import pandas as pd

import joblib

from preprocess import preprocess

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB

from sklearn.linear_model import LogisticRegression

from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "dataset/spam.csv",
    encoding="latin-1"
)


# ==========================================
# 2. KEEP REQUIRED COLUMNS
# ==========================================

df = df[['v1', 'v2']]


# ==========================================
# 3. RENAME COLUMNS
# ==========================================

df.columns = ['label', 'message']


# ==========================================
# 4. CONVERT LABELS TO NUMBERS
# ==========================================

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})


# ==========================================
# 5. REMOVE MISSING VALUES
# ==========================================

df = df.dropna()


# ==========================================
# 6. NLP PREPROCESSING
# ==========================================

print("\nProcessing messages...")

df['processed_message'] = df['message'].apply(preprocess)


# ==========================================
# 7. SEPARATE FEATURES AND TARGET
# ==========================================

X_text = df['processed_message']

y = df['label']


# ==========================================
# 8. SPLIT DATA
# ==========================================

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 9. TF-IDF FEATURE EXTRACTION
# ==========================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer()

# Fit only on training data
X_train = vectorizer.fit_transform(X_train_text)

# Transform test data using the training vocabulary
X_test = vectorizer.transform(X_test_text)


# ==========================================
# 10. NAIVE BAYES
# ==========================================

print("\nTraining Naive Bayes...")

nb_model = MultinomialNB()

nb_model.fit(
    X_train,
    y_train
)


# ==========================================
# 11. LOGISTIC REGRESSION
# ==========================================

print("Training Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000
)

lr_model.fit(
    X_train,
    y_train
)


# ==========================================
# 12. SUPPORT VECTOR MACHINE
# ==========================================

print("Training Support Vector Machine...")

svm_model = LinearSVC()

svm_model.fit(
    X_train,
    y_train
)
# ==========================================
# SAVE FINAL MODEL
# ==========================================

joblib.dump(
    svm_model,
    "models/spam_svm_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

print("\nSVM model saved successfully.")
print("TF-IDF vectorizer saved successfully.")

# ==========================================
# 13. MAKE PREDICTIONS
# ==========================================

print("\nMaking predictions...")

nb_predictions = nb_model.predict(X_test)

lr_predictions = lr_model.predict(X_test)

svm_predictions = svm_model.predict(X_test)


# ==========================================
# 14. MODEL TRAINING INFORMATION
# ==========================================

print("\n================================")
print("MODEL TRAINING COMPLETED")
print("================================")

print("\nTraining messages:")
print(len(X_train_text))

print("\nTesting messages:")
print(len(X_test_text))

print("\nTF-IDF training shape:")
print(X_train.shape)

print("\nTF-IDF testing shape:")
print(X_test.shape)


# ==========================================
# 15. MODEL EVALUATION
# ==========================================

models = {
    "Naive Bayes": nb_predictions,
    "Logistic Regression": lr_predictions,
    "SVM": svm_predictions
}


print("\n================================")
print("MODEL EVALUATION")
print("================================")


for model_name, predictions in models.items():

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    print(f"\n{model_name}")

    print(f"Accuracy : {accuracy:.4f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall   : {recall:.4f}")

    print(f"F1 Score : {f1:.4f}")


# ==========================================
# 16. DETAILED CLASSIFICATION REPORTS
# ==========================================

print("\n================================")
print("DETAILED CLASSIFICATION REPORTS")
print("================================")


print("\nNaive Bayes:")
print(
    classification_report(
        y_test,
        nb_predictions,
        target_names=["Ham", "Spam"],
        zero_division=0
    )
)


print("\nLogistic Regression:")
print(
    classification_report(
        y_test,
        lr_predictions,
        target_names=["Ham", "Spam"],
        zero_division=0
    )
)


print("\nSupport Vector Machine:")
print(
    classification_report(
        y_test,
        svm_predictions,
        target_names=["Ham", "Spam"],
        zero_division=0
    )
)


# ==========================================
# 17. CONFUSION MATRICES
# ==========================================

print("\n================================")
print("CONFUSION MATRICES")
print("================================")


print("\nNaive Bayes:")
print(
    confusion_matrix(
        y_test,
        nb_predictions
    )
)


print("\nLogistic Regression:")
print(
    confusion_matrix(
        y_test,
        lr_predictions
    )
)


print("\nSupport Vector Machine:")
print(
    confusion_matrix(
        y_test,
        svm_predictions
    )
)