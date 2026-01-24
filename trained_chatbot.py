import sys
import os
import pandas as pd
import numpy as np
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from sentence_transformers import SentenceTransformer
from spellchecker import SpellChecker

# ============================================================
# CONFIG
# ============================================================

# Option A (recommended): set env var so it works on any machine:
# export CHATBOT_CSV="/path/to/chatbot_university_dataset.csv"
CSV_FILE = os.getenv(
    "CHATBOT_CSV",
    "/Users/jeswinjohnson/Documents/AI_Project/chatbot_dataset_1000_clean.csv",
)

# Thresholds (tune later if needed)
BERT_GLOBAL_THRESHOLD = 0.60
INTENT_CONF_THRESHOLD = 0.40
INTENT_CLUSTER_THRESHOLD = 0.40

# ============================================================
# GLOBALS (loaded once)
# ============================================================
df = None
vectorizer = None
clf = None
model = None
bert_embeddings = None

# Cache per-intent embeddings (speed boost)
intent_cache = {}  # intent -> {"answers": [...], "embeddings": np.ndarray}

spell = SpellChecker()


# ============================================================
# TEXT CLEANING
# ============================================================
def clean_text_no_spell(text: str) -> str:
    """Clean dataset text (NO spell correction)."""
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def correct_spelling(sentence: str) -> str:
    """
    Safer spell correction for user input only:
    - Skip short tokens (<=3) like 'fee', 'mba'
    - Skip non-alpha tokens
    - Use dataset vocabulary to reduce bad corrections
    """
    words = sentence.split()
    misspelled = spell.unknown(words)

    corrected = []
    for w in words:
        if len(w) <= 3 or (not w.isalpha()):
            corrected.append(w)
            continue

        if w in misspelled:
            suggestion = spell.correction(w)
            corrected.append(suggestion if suggestion else w)
        else:
            corrected.append(w)

    return " ".join(corrected)


def clean_user_text(text: str, use_spell: bool = True) -> str:
    """Clean user text (optionally spell-correct)."""
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    if use_spell and len(text) > 1:
        text = correct_spelling(text)

    return text


# ============================================================
# LOAD + TRAIN EVERYTHING ONCE
# ============================================================
def load_models(print_metrics: bool = False):
    global df, vectorizer, clf, model, bert_embeddings, intent_cache

    if not os.path.exists(CSV_FILE):
        print(f"❌ CSV not found at: {CSV_FILE}")
        print("Set CHATBOT_CSV env var or update CSV_FILE in code.")
        sys.exit(1)

    df = pd.read_csv(CSV_FILE)

    required_cols = {"text", "intent", "answer"}
    if not required_cols.issubset(df.columns):
        print("❌ CSV MUST contain columns: text, intent, answer")
        sys.exit(1)

    # --- Teach spellchecker vocabulary from dataset (domain words) ---
    domain_words = set()
    for t in df["text"].astype(str).tolist():
        t = re.sub(r"[^\w\s]", " ", t.lower())
        domain_words.update(t.split())
    spell.word_frequency.load_words(domain_words)

    # --- Dataset cleaning WITHOUT spell correction ---
    df["cleaned_text"] = df["text"].apply(clean_text_no_spell)

    # --- TF-IDF + Logistic Regression (typo-robust with char ngrams) ---
    # Char ngrams handle typos much better than word TF-IDF
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    X = vectorizer.fit_transform(df["cleaned_text"])
    y = df["intent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)

    if print_metrics:
        y_pred = clf.predict(X_test)
        print("\n📌 INTENT CLASSIFIER PERFORMANCE")
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # --- Sentence-BERT embeddings (global semantic retrieval) ---
    model = SentenceTransformer("all-MiniLM-L6-v2")

    bert_questions = df["cleaned_text"].tolist()
    bert_embeddings_local = model.encode(bert_questions, normalize_embeddings=True)
    bert_embeddings = np.array(bert_embeddings_local)

    # --- Per-intent cache (encode once) ---
    intent_cache = {}
    for intent in df["intent"].unique():
        subset = df[df["intent"] == intent]
        questions = subset["cleaned_text"].tolist()
        answers = subset["answer"].tolist()
        emb = model.encode(questions, normalize_embeddings=True)
        intent_cache[intent] = {"answers": answers, "embeddings": np.array(emb)}


# Load once when imported (CLI + Streamlit both need it)
load_models(print_metrics=False)


# ============================================================
# CORE: HYBRID ANSWER FUNCTION
# ============================================================
def _hybrid_answer_once(user_input: str, use_spell: bool):
    cleaned = clean_user_text(user_input, use_spell=use_spell)

    # Quick greeting handling
    if cleaned in {"hi", "hello", "hey"}:
        return "greeting", "Hi! Ask me about admissions, fees, hostel, placements, exams, or scholarships.", 1.0

    if len(cleaned) < 2:
        return "unknown", "I didn't understand that. Could you type a complete question?", 0.0

    # TF-IDF intent prediction
    X_input = vectorizer.transform([cleaned])
    predicted_proba = clf.predict_proba(X_input)[0]
    predicted_intent = clf.classes_[predicted_proba.argmax()]
    max_intent_conf = float(predicted_proba.max())

    # BERT global semantic similarity
    user_emb = model.encode([cleaned], normalize_embeddings=True)[0]
    scores = np.dot(bert_embeddings, user_emb)
    best_idx = int(np.argmax(scores))
    bert_best_score = float(scores[best_idx])

    bert_best_answer = df.iloc[best_idx]["answer"]
    bert_best_intent = df.iloc[best_idx]["intent"]

    # Priority: strong global semantic match
    if bert_best_score > BERT_GLOBAL_THRESHOLD:
        return bert_best_intent, bert_best_answer, bert_best_score

    # Low confidence fallback
    if max_intent_conf < INTENT_CONF_THRESHOLD:
        return "unknown", "I’m not sure I understood. Could you rephrase your question?", max_intent_conf

    # Semantic match within predicted intent cluster (fast via cache)
    cache = intent_cache.get(predicted_intent)
    if not cache:
        return "unknown", "I’m not sure I understood. Could you rephrase your question?", max_intent_conf

    similarity_scores = np.dot(cache["embeddings"], user_emb)
    best_index = int(np.argmax(similarity_scores))
    best_score = float(similarity_scores[best_index])

    if best_score < INTENT_CLUSTER_THRESHOLD:
        return "unknown", "Can you please provide more details?", best_score

    return predicted_intent, cache["answers"][best_index], best_score


def hybrid_answer(user_input: str):
    """
    Two-pass strategy:
    1) Try WITHOUT spell correction first (avoid over-correction)
    2) If confidence is low/unknown, retry WITH spell correction
    """
    intent, ans, score = _hybrid_answer_once(user_input, use_spell=False)

    # If already confident, return
    if intent != "unknown":
        return intent, ans, score

    # Retry with spell correction
    intent2, ans2, score2 = _hybrid_answer_once(user_input, use_spell=True)

    # Pick the better outcome:
    # - If second pass is not unknown, use it
    # - Or if score improved significantly, use it
    if intent2 != "unknown":
        return intent2, ans2, score2

    if score2 > score:
        return intent2, ans2, score2

    return intent, ans, score


# ============================================================
# OPTIONAL: CLI TEST
# ============================================================
if __name__ == "__main__":
    print("\n🤖 UNIVERSITY AI CHATBOT (Hybrid + typo-robust TF-IDF + safer spell correction)")
    print("Type 'exit' to quit.\n")

    while True:
        user = input("You: ").strip()
        if user.lower() in {"exit", "quit"}:
            print("Bot: Goodbye! 👋")
            break

        intent, ans, score = hybrid_answer(user)
        print(f"Bot ({intent} | conf={score:.2f}): {ans}\n")
