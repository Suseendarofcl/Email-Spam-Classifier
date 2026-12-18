import joblib

from preprocess import preprocess


# ==========================================
# 1. LOAD SAVED MODEL
# ==========================================

model = joblib.load(
    "models/spam_svm_model.pkl"
)

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)


# ==========================================
# 2. PREDICTION FUNCTION
# ==========================================

def predict_email(message):

    # NLP preprocessing
    processed_message = preprocess(message)

    # Convert text to TF-IDF
    message_vector = vectorizer.transform(
        [processed_message]
    )

    # Make prediction
    prediction = model.predict(
        message_vector
    )[0]

    # Return result
    if prediction == 1:
        return "SPAM"
    else:
        return "HAM"


# ==========================================
# 3. TEST PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print("EMAIL SPAM CLASSIFIER")
    print("================================")

    print("\nEnter an email message.")
    print("Type 'exit' to stop.\n")

    while True:

        message = input("Email: ")

        if message.lower() == "exit":
            print("\nProgram stopped.")
            break

        if message.strip() == "":
            print("Please enter a message.\n")
            continue

        result = predict_email(message)

        print("\nPrediction:", result)

        if result == "SPAM":
            print("🚨 This email is classified as SPAM.")
        else:
            print("✅ This email is classified as HAM / legitimate.")

        print()