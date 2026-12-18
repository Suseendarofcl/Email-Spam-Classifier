import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import preprocess

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.svm import LinearSVC

from sklearn.metrics import confusion_matrix


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "dataset/spam.csv",
    encoding="latin-1"
)


# ==========================================
# 2. PREPARE DATA
# ==========================================

df = df[['v1', 'v2']]

df.columns = ['label', 'message']

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

df = df.dropna()


# ==========================================
# 3. NLP PREPROCESSING
# ==========================================

print("Processing messages...")

df['processed_message'] = df['message'].apply(
    preprocess
)


# ==========================================
# 4. TRAIN/TEST SPLIT
# ==========================================

X_text = df['processed_message']

y = df['label']


X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. TF-IDF
# ==========================================

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(
    X_train_text
)

X_test = vectorizer.transform(
    X_test_text
)


# ==========================================
# 6. TRAIN SVM
# ==========================================

print("Training SVM...")

svm_model = LinearSVC()

svm_model.fit(
    X_train,
    y_train
)


# ==========================================
# 7. PREDICTIONS
# ==========================================

predictions = svm_model.predict(
    X_test
)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions
)


print("\nSVM Confusion Matrix:")

print(cm)


# ==========================================
# 9. DRAW CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("SVM Confusion Matrix")

plt.savefig(
    "svm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 10. IMPORTANT SPAM WORDS
# ==========================================

feature_names = vectorizer.get_feature_names_out()

coefficients = svm_model.coef_[0]


# Get the 20 strongest spam features
top_indices = coefficients.argsort()[-20:][::-1]

top_words = feature_names[top_indices]

top_values = coefficients[top_indices]


# ==========================================
# 11. DRAW SPAM KEYWORD GRAPH
# ==========================================

plt.figure(figsize=(10, 7))

plt.barh(
    top_words[::-1],
    top_values[::-1]
)

plt.xlabel("SVM Importance")

plt.ylabel("Words")

plt.title("Top Spam-Indicating Words")

plt.tight_layout()

plt.savefig(
    "spam_keywords.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()