"""
Spam SMS Filter - ISAD Lab Project
Model: TF-IDF + Multinomial Naive Bayes
Dataset: SMS Spam Collection (put spam.csv OR SMSSpamCollection in the same folder)
Install: pip install pandas scikit-learn
Run:     python spam_sms_filter.py
"""
import os
import re
import sys
import tkinter as tk
from tkinter import messagebox

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


# ---------- 1. Load data ----------
def load_data():
    # Works with any version of the dataset (comma or tab separated)
    path = next(
        (p for p in ["spam.csv", "SMSSpamCollection", "SMSSpamCollection.txt"] if os.path.exists(p)),
        None,
    )
    if path is None:
        sys.exit("Dataset not found. Put spam.csv in the same folder as this script.")
    rows = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            m = re.match(r'^"?(ham|spam)"?\s*[,\t]\s*(.*)$', line.strip(), re.I)
            if m:
                rows.append((m.group(1).lower(), m.group(2).strip('," ')))
    df = pd.DataFrame(rows, columns=["label", "text"])
    if df.empty:
        sys.exit("Could not read any ham/spam rows from the dataset file.")
    df = df.dropna().drop_duplicates()
    df["y"] = (df["label"] == "spam").astype(int)
    return df


# ---------- 2. Preprocess ----------
def clean(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)  # links
    text = re.sub(r"\d+", " num ", text)             # numbers
    text = re.sub(r"[^a-z\s]", " ", text)            # symbols
    return re.sub(r"\s+", " ", text).strip()


# ---------- 3. Train ----------
df = load_data()
df["clean"] = df["text"].apply(clean)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["y"], test_size=0.2, random_state=42, stratify=df["y"]
)

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB(alpha=0.1)
model.fit(X_train_vec, y_train)

# ---------- 4. Evaluate ----------
pred = model.predict(X_test_vec)
ACC = accuracy_score(y_test, pred)
print(f"Accuracy: {ACC * 100:.2f}%")
print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=["Not Spam", "Spam"]))


# ---------- 5. Predict ----------
def predict_sms(sms):
    vec = vectorizer.transform([clean(sms)])
    label = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][label]
    return ("SPAM", prob) if label == 1 else ("NOT SPAM", prob)


# ---------- 6. GUI ----------
def on_check():
    sms = box.get("1.0", tk.END).strip()
    if not sms:
        messagebox.showwarning("Empty", "Please enter an SMS first.")
        return
    result, prob = predict_sms(sms)
    color = "red" if result == "SPAM" else "green"
    out.config(text=f"{result}  ({prob * 100:.1f}% confidence)", fg=color)


def on_clear():
    box.delete("1.0", tk.END)
    out.config(text="")


root = tk.Tk()
root.title("Spam SMS Filter")
root.geometry("480x340")

tk.Label(root, text="Spam SMS Filter", font=("Arial", 16, "bold")).pack(pady=8)
tk.Label(root, text="Paste an SMS below:").pack()
box = tk.Text(root, height=7, width=55, wrap="word")
box.pack(padx=10, pady=6)

frame = tk.Frame(root)
frame.pack()
tk.Button(frame, text="Check", width=12, command=on_check).grid(row=0, column=0, padx=5)
tk.Button(frame, text="Clear", width=12, command=on_clear).grid(row=0, column=1, padx=5)

out = tk.Label(root, text="", font=("Arial", 14, "bold"))
out.pack(pady=10)
tk.Label(root, text=f"Model accuracy: {ACC * 100:.2f}%", fg="gray").pack()

root.mainloop()
