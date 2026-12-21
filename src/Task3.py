
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from gensim import downloader as api
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


base_path = Path(__file__).resolve().parent.parent

data_path = base_path / "data"
results_path = base_path / "results"

data_path.mkdir(exist_ok=True)
results_path.mkdir(exist_ok=True)

dataset_path = data_path / "nlp_dataset.csv"

np.random.seed(42)


# 1. CREATE DATASET

messages = {
    "Billing": [
        "I was charged twice for my monthly payment",
        "My payment was deducted but the order failed",
        "I need a refund for an incorrect transaction",
        "The invoice amount is higher than expected",
        "Why was an extra fee added to my bill",
        "My credit card payment was declined",
        "I cannot download my payment receipt",
        "Please correct the amount on my invoice",
        "I received an unexpected billing charge",
        "My refund has not arrived in my bank account",
        "The transaction appears twice in my statement",
        "I need clarification about the service charges"
    ],

    "Account": [
        "I cannot log into my personal account",
        "Please help me reset my account password",
        "My user account has been locked",
        "I want to update my profile information",
        "I forgot my registered email address",
        "How can I change my login password",
        "My profile details are incorrect",
        "I cannot complete account verification",
        "Please help me delete my user account",
        "I want to change my registered phone number",
        "My login credentials are not working",
        "I need to recover access to my account"
    ],

    "Delivery": [
        "My order has not been delivered",
        "Where is my shipment currently located",
        "The package arrived damaged",
        "My delivery is delayed",
        "I received the wrong product",
        "Please update my shipping address",
        "The tracking information is not updating",
        "My package appears to be missing",
        "I want to reschedule my delivery",
        "The courier has not contacted me",
        "My parcel has not reached the destination",
        "The delivery status shows an incorrect location"
    ],

    "Technical": [
        "The application crashes when I open it",
        "The website is not loading properly",
        "I get an error while submitting the form",
        "The application is running very slowly",
        "I cannot upload my documents",
        "The search feature is not working",
        "I am unable to access the dashboard",
        "The page displays a blank screen",
        "The application keeps freezing",
        "I found a software bug on the website",
        "The mobile application stops responding",
        "The system displays an unexpected error"
    ],

    "Subscription": [
        "I want to cancel my subscription",
        "How can I upgrade my subscription plan",
        "My subscription expired unexpectedly",
        "I want to renew my membership",
        "Please explain the available subscription plans",
        "I cannot activate my subscription",
        "How do I pause my membership",
        "I want to downgrade my subscription",
        "My premium membership is not active",
        "Please help me change my subscription plan",
        "I need information about my membership renewal",
        "How can I switch to an annual subscription"
    ]
}


prefixes = [
    "",
    "Please help me. ",
    "Hello, ",
    "I need support because ",
    "Can you check this issue? ",
]

suffixes = [
    "",
    " Please help.",
    " This is urgent.",
    " Thank you.",
    " Please resolve this."
]

records = []

for category, category_messages in messages.items():

    for message_number, message in enumerate(category_messages):

        for variation_number in range(5):

            text = (
                prefixes[variation_number]
                + message
                + suffixes[variation_number]
            )

            group_id = f"{category}_{message_number}"

            records.append({
                "text": text,
                "category": category,
                "group": group_id
            })


df = pd.DataFrame(records)

df = df.drop_duplicates(subset=["text"])

df.to_csv(dataset_path, index=False)

print("\n========== DATASET ==========")
print("Dataset saved:", dataset_path)
print("Dataset shape:", df.shape)

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nSample records:")
print(df[["text", "category"]].head())


# 2. TEXT CLEANING AND TOKENIZATION

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text):

    return re.findall(r"\b[a-z]+\b", text)


df["clean_text"] = df["text"].apply(clean_text)

df["tokens"] = df["clean_text"].apply(tokenize)

print("\n========== TEXT PREPROCESSING ==========")
print("Original text:")
print(df["text"].iloc[0])

print("\nCleaned text:")
print(df["clean_text"].iloc[0])

print("\nTokens:")
print(df["tokens"].iloc[0])


# 3. TRAIN AND TEST SPLIT

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(
        df,
        df["category"],
        groups=df["group"]
    )
)

train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()

X_train = train_df["clean_text"]
X_test = test_df["clean_text"]

y_train = train_df["category"]
y_test = test_df["category"]

print("\n========== DATA SPLIT ==========")
print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))

print(
    "Overlapping groups:",
    len(set(train_df["group"]) & set(test_df["group"]))
)


# 4. TF-IDF + LOGISTIC REGRESSION

vectorizer = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

tfidf_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

start_time = time.perf_counter()

tfidf_model.fit(
    X_train_tfidf,
    y_train
)

tfidf_training_time = time.perf_counter() - start_time

start_time = time.perf_counter()

tfidf_predictions = tfidf_model.predict(X_test_tfidf)

tfidf_inference_time = (
    time.perf_counter() - start_time
) / len(X_test)

tfidf_accuracy = accuracy_score(
    y_test,
    tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)

print("\n========== TF-IDF RESULTS ==========")
print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1:", round(tfidf_f1, 4))
print("Training time:", round(tfidf_training_time, 4))
print("Inference time per sample:", round(tfidf_inference_time, 6))


# 5. CONFUSION MATRIX

labels = sorted(df["category"].unique())

cm = confusion_matrix(
    y_test,
    tfidf_predictions,
    labels=labels
)

print("\nTF-IDF Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    xticks_rotation=45,
    cmap="Blues"
)

plt.title("TF-IDF Confusion Matrix")
plt.tight_layout()

plt.savefig(
    results_path / "tfidf_confusion_matrix.png"
)

plt.close()


# 6. TOP 10 WORDS PER CLASS

feature_names = vectorizer.get_feature_names_out()

print("\n========== TOP 10 WORDS PER CLASS ==========")

top_words = {}

for class_index, category in enumerate(tfidf_model.classes_):

    coefficients = tfidf_model.coef_[class_index]

    top_indices = np.argsort(coefficients)[-10:][::-1]

    words = feature_names[top_indices]

    top_words[category] = words.tolist()

    print(f"\n{category}:")

    for word in words:
        print(word)


top_words_df = pd.DataFrame([
    {
        "category": category,
        "top_10_words": ", ".join(words)
    }
    for category, words in top_words.items()
])

top_words_df.to_csv(
    results_path / "top_10_words.csv",
    index=False
)


# 7. LOAD PRETRAINED GLOVE EMBEDDINGS

print("\n========== LOADING GLOVE ==========")

glove = api.load("glove-wiki-gigaword-50")

print("GloVe embeddings loaded")
print("Embedding dimensions:", glove.vector_size)


# 8. WORD SIMILARITY

print("\n========== WORD SIMILARITY ==========")

selected_words = ["computer", "payment"]

for word in selected_words:

    if word in glove:

        print(f"\nFive words similar to '{word}':")

        similar_words = glove.most_similar(
            word,
            topn=5
        )

        for similar_word, similarity in similar_words:

            print(
                similar_word,
                round(similarity, 4)
            )

    else:

        print(word, "not found in GloVe vocabulary")


# 9. WORD ANALOGY

print("\n========== WORD ANALOGY ==========")

analogy_words = ["king", "man", "woman"]

if all(word in glove for word in analogy_words):

    analogy_result = glove.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=5
    )

    print("king - man + woman:")

    for word, similarity in analogy_result:

        print(
            word,
            round(similarity, 4)
        )

else:

    print("One or more analogy words are missing")


# 10. CREATE AVERAGED SENTENCE EMBEDDINGS

def sentence_vector(text):

    words = tokenize(text)

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if len(vectors) == 0:

        return np.zeros(glove.vector_size)

    return np.mean(vectors, axis=0)


X_train_embeddings = np.vstack([
    sentence_vector(text)
    for text in X_train
])

X_test_embeddings = np.vstack([
    sentence_vector(text)
    for text in X_test
])

print("\n========== SENTENCE EMBEDDINGS ==========")
print("Training embedding shape:", X_train_embeddings.shape)
print("Testing embedding shape:", X_test_embeddings.shape)


# 11. LOGISTIC REGRESSION ON WORD EMBEDDINGS

embedding_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

start_time = time.perf_counter()

embedding_model.fit(
    X_train_embeddings,
    y_train
)

embedding_training_time = time.perf_counter() - start_time

start_time = time.perf_counter()

embedding_predictions = embedding_model.predict(
    X_test_embeddings
)

embedding_inference_time = (
    time.perf_counter() - start_time
) / len(X_test)

embedding_accuracy = accuracy_score(
    y_test,
    embedding_predictions
)

embedding_f1 = f1_score(
    y_test,
    embedding_predictions,
    average="macro"
)

print("\n========== GLOVE CLASSIFICATION RESULTS ==========")
print("Accuracy:", round(embedding_accuracy, 4))
print("Macro F1:", round(embedding_f1, 4))
print("Training time:", round(embedding_training_time, 4))
print("Inference time per sample:", round(embedding_inference_time, 6))


# 12. MODEL COMPARISON

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "GloVe Average + Logistic Regression"
    ],

    "Accuracy": [
        tfidf_accuracy,
        embedding_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        embedding_f1
    ],

    "Training Time (seconds)": [
        tfidf_training_time,
        embedding_training_time
    ],

    "Inference Time Per Sample (seconds)": [
        tfidf_inference_time,
        embedding_inference_time
    ]

})

comparison.to_csv(
    results_path / "nlp_model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))


# 13. SAVE CLASSIFICATION RESULTS

results_df = pd.DataFrame({

    "actual_category": y_test.to_numpy(),

    "tfidf_prediction": tfidf_predictions,

    "glove_prediction": embedding_predictions

})

results_df.to_csv(
    results_path / "nlp_predictions.csv",
    index=False
)


# 14. FINAL SUMMARY

print("\n========== TASK 3 COMPLETED ==========")

print("Dataset samples:", len(df))
print("Categories:", len(labels))
print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("GloVe Accuracy:", round(embedding_accuracy, 4))

print("\nSaved files:")

print(dataset_path)

print(results_path / "tfidf_confusion_matrix.png")

print(results_path / "top_10_words.csv")

print(results_path / "nlp_model_comparison.csv")

print(results_path / "nlp_predictions.csv")
