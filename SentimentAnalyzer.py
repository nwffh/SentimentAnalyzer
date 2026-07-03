# =============================================================================
#  Customer Review Sentiment Analyzer
# =============================================================================

import pandas as pd
import numpy as np
import re
import string
import warnings
warnings.filterwarnings('ignore')

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# =============================================================================
# Download NLTK Resources
# =============================================================================

print("Downloading NLTK resources...")
for resource in ['punkt', 'stopwords', 'wordnet', 'punkt_tab']:
    nltk.download(resource, quiet=True)
print("✅ NLTK resources ready.\n")


# =============================================================================
# Load Dataset
# =============================================================================

import os
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reviews_dataset.csv")

print(f"Loading dataset from: {DATASET_PATH}")
df = pd.read_csv(DATASET_PATH)
print(f"✅ Loaded {len(df)} reviews.\n")

print("=" * 55)
print("  DATASET OVERVIEW")
print("=" * 55)
print(f"  Columns       : {list(df.columns)}")
print(f"  Missing values: {df.isnull().sum().sum()}")
print()
print("  Label Distribution:")
for label, count in df['label'].value_counts().items():
    pct = count / len(df) * 100
    bar = '█' * int(pct / 3)
    print(f"    {label:<12} {count:>4}  ({pct:5.1f}%)  {bar}")
print()
print(f"  Sources    : {df['source'].unique().tolist()}")
print(f"  Categories : {df['product_category'].unique().tolist()}")
print("=" * 55 + "\n")


# =============================================================================
# Visualize Label Distribution
# =============================================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
label_counts = df['label'].value_counts()
colors = ['#4CAF50', '#FF9800', '#F44336']

label_counts.plot(kind='bar', ax=axes[0], color=colors, edgecolor='white', width=0.6)
axes[0].set_title('Class Distribution', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Sentiment Label')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=0)
for p in axes[0].patches:
    axes[0].annotate(str(int(p.get_height())),
                     (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=11)

axes[1].pie(label_counts, labels=label_counts.index, colors=colors,
            autopct='%1.1f%%', startangle=140,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title('Label Proportions', fontsize=13, fontweight='bold')

plt.suptitle('reviews_dataset.csv — Label Overview', fontsize=14)
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("📊 Saved: class_distribution.png\n")


# =============================================================================
# Text Preprocessing
# =============================================================================

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

def preprocess_text(text):
    if pd.isnull(text):
        return ''
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)          # remove URLs
    text = re.sub(r'<.*?>', '', text)                       # remove HTML tags
    text = text.encode('ascii', 'ignore').decode('ascii')   # remove non-ASCII
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens
               if t not in stop_words and len(t) > 1]
    return ' '.join(tokens)

print("Preprocessing text...")
df['clean_text'] = df['review_text'].apply(preprocess_text)

print("PREPROCESSING EXAMPLE")
print("-" * 60)
print("BEFORE:", df['review_text'].iloc[0][:200])
print()
print("AFTER :", df['clean_text'].iloc[0][:200])
print("\n✅ Preprocessing complete!\n")


# =============================================================================
# Train / Test Split (Stratified 80/20)
# =============================================================================

X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train set : {len(X_train)} reviews")
print(f"Test set  : {len(X_test)} reviews")
print()
print("Train label distribution:")
print(y_train.value_counts().to_string())
print()
print("Test label distribution:")
print(y_test.value_counts().to_string())
print()


# =============================================================================
# Feature Extraction — TF-IDF
# =============================================================================

print("Building TF-IDF features (unigrams + bigrams)...")
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
print(f"✅ TF-IDF train shape: {X_train_tfidf.shape}")
print(f"✅ TF-IDF test shape : {X_test_tfidf.shape}\n")


# =============================================================================
# Feature Extraction — Word2Vec (Averaged Vectors)
# =============================================================================

print("Training Word2Vec model...")
all_sentences = [text.split() for text in df['clean_text']]
w2v_model = Word2Vec(
    sentences=all_sentences,
    vector_size=100, window=5, min_count=1,
    workers=4, epochs=20, seed=42
)

def get_w2v_vector(text, model, size=100):
    words = text.split()
    vecs  = [model.wv[w] for w in words if w in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(size)

X_train_w2v = np.array([get_w2v_vector(t, w2v_model) for t in X_train])
X_test_w2v  = np.array([get_w2v_vector(t, w2v_model) for t in X_test])
print(f"✅ Word2Vec train shape: {X_train_w2v.shape}")
print(f"✅ Word2Vec test shape : {X_test_w2v.shape}\n")


# =============================================================================
# Train & Evaluate All Classifiers
# =============================================================================

def evaluate_model(name, model, X_tr, X_te, y_tr, y_te, feat='TF-IDF'):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)
    print(f"\n{'─'*55}")
    print(f"  {name}  [{feat}]")
    print(f"  Accuracy : {acc:.4f}")
    print(classification_report(y_te, y_pred))
    return model, y_pred, acc

results = {}

print("\n🔵 TF-IDF Models")
lr_tfidf,  lr_pred_tfidf,  lr_acc_tfidf  = evaluate_model("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), X_train_tfidf, X_test_tfidf, y_train, y_test, "TF-IDF")
svm_tfidf, svm_pred_tfidf, svm_acc_tfidf = evaluate_model("Linear SVM",          LinearSVC(max_iter=2000, random_state=42),          X_train_tfidf, X_test_tfidf, y_train, y_test, "TF-IDF")
nb_tfidf,  nb_pred_tfidf,  nb_acc_tfidf  = evaluate_model("Naive Bayes",          MultinomialNB(),                                    X_train_tfidf, X_test_tfidf, y_train, y_test, "TF-IDF")
rf_tfidf,  rf_pred_tfidf,  rf_acc_tfidf  = evaluate_model("Random Forest",        RandomForestClassifier(n_estimators=200, random_state=42), X_train_tfidf, X_test_tfidf, y_train, y_test, "TF-IDF")

results['LR (TF-IDF)']  = lr_acc_tfidf
results['SVM (TF-IDF)'] = svm_acc_tfidf
results['NB (TF-IDF)']  = nb_acc_tfidf
results['RF (TF-IDF)']  = rf_acc_tfidf

print("\n🟢 Word2Vec Models")
lr_w2v,  lr_pred_w2v,  lr_acc_w2v  = evaluate_model("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42),        X_train_w2v, X_test_w2v, y_train, y_test, "Word2Vec")
svm_w2v, svm_pred_w2v, svm_acc_w2v = evaluate_model("Linear SVM",          LinearSVC(max_iter=2000, random_state=42),                 X_train_w2v, X_test_w2v, y_train, y_test, "Word2Vec")
rf_w2v,  rf_pred_w2v,  rf_acc_w2v  = evaluate_model("Random Forest",       RandomForestClassifier(n_estimators=200, random_state=42), X_train_w2v, X_test_w2v, y_train, y_test, "Word2Vec")

results['LR (W2V)']  = lr_acc_w2v
results['SVM (W2V)'] = svm_acc_w2v
results['RF (W2V)']  = rf_acc_w2v


# =============================================================================
# Hyperparameter Tuning (Grid Search on LR + TF-IDF)
# =============================================================================

print("\n⚙️  Running Grid Search on Logistic Regression + TF-IDF...")
param_grid = {
    'C': [0.01, 0.1, 1, 10],
    'solver': ['lbfgs', 'liblinear'],
    'max_iter': [1000]
}
grid_search = GridSearchCV(
    LogisticRegression(random_state=42),
    param_grid,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)
grid_search.fit(X_train_tfidf, y_train)

best_model  = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test_tfidf)
best_acc    = accuracy_score(y_test, y_pred_best)

print(f"\n✅ Best parameters : {grid_search.best_params_}")
print(f"   Best CV accuracy: {grid_search.best_score_:.4f}")
print(f"   Test accuracy   : {best_acc:.4f}\n")
print(classification_report(y_test, y_pred_best))
results['LR Tuned (TF-IDF)'] = best_acc


# =============================================================================
# Model Comparison Chart
# =============================================================================

fig, ax = plt.subplots(figsize=(13, 5))
models  = list(results.keys())
accs    = [results[m] for m in models]
palette = ['#2196F3' if 'TF-IDF' in m else '#4CAF50' for m in models]
palette[models.index('LR Tuned (TF-IDF)')] = '#FF5722'

bars = ax.bar(models, accs, color=palette, edgecolor='white', width=0.6)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Test Accuracy', fontsize=12)
ax.set_title('Model Comparison — All Classifiers & Feature Representations',
             fontsize=13, fontweight='bold')
ax.tick_params(axis='x', rotation=35)
ax.axhline(y=0.8, color='gray', linestyle='--', linewidth=1, alpha=0.5)

for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
            f'{acc:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

legend_patches = [
    mpatches.Patch(facecolor='#2196F3', label='TF-IDF'),
    mpatches.Patch(facecolor='#4CAF50', label='Word2Vec'),
    mpatches.Patch(facecolor='#FF5722', label='Tuned (Best)')
]
ax.legend(handles=legend_patches, loc='upper left')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("📊 Saved: model_comparison.png\n")


# =============================================================================
# Confusion Matrix
# =============================================================================

cm   = confusion_matrix(y_test, y_pred_best, labels=['positive', 'neutral', 'negative'])
fig, ax = plt.subplots(figsize=(7, 5))
disp = ConfusionMatrixDisplay(cm, display_labels=['positive', 'neutral', 'negative'])
disp.plot(ax=ax, colorbar=True, cmap='Blues')
ax.set_title('Confusion Matrix — Tuned LR (TF-IDF)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("📊 Saved: confusion_matrix.png\n")


# =============================================================================
# Top Features per Class (LR Coefficients)
# =============================================================================

feature_names = np.array(tfidf.get_feature_names_out())
classes       = best_model.classes_
n_top         = 15
color_map     = {'positive': '#4CAF50', 'neutral': '#FF9800', 'negative': '#F44336'}

fig, axes = plt.subplots(1, len(classes), figsize=(5 * len(classes), 6))
if len(classes) == 1:
    axes = [axes]

for ax, cls, coef in zip(axes, classes, best_model.coef_):
    top_idx      = np.argsort(coef)[-n_top:][::-1]
    top_features = feature_names[top_idx]
    top_coefs    = coef[top_idx]
    color        = color_map.get(cls, '#2196F3')
    ax.barh(range(n_top), top_coefs[::-1], color=color, alpha=0.8, edgecolor='white')
    ax.set_yticks(range(n_top))
    ax.set_yticklabels(top_features[::-1], fontsize=9)
    ax.set_title(f'Top features — "{cls}"', fontweight='bold')
    ax.set_xlabel('Coefficient weight')

plt.suptitle('Most Influential Words per Sentiment Class (LR Coefficients)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('top_features.png', dpi=150, bbox_inches='tight')
plt.show()
print("📊 Saved: top_features.png\n")


# =============================================================================
# Error Analysis (10 Misclassified Reviews)
# =============================================================================

orig_texts  = list(df.loc[y_test.index, 'review_text'])
y_test_list = list(y_test)
y_pred_list = list(y_pred_best)

misclassified = [
    {'original': orig, 'true': true, 'pred': pred}
    for orig, true, pred in zip(orig_texts, y_test_list, y_pred_list)
    if true != pred
]

print(f"Total misclassified : {len(misclassified)} / {len(y_test_list)}")
print(f"Error rate          : {len(misclassified)/len(y_test_list):.2%}")
print()

for i, item in enumerate(misclassified[:10], 1):
    print(f"{'─'*65}")
    print(f"[{i}] TRUE: {item['true']:<10}  →  PREDICTED: {item['pred']}")
    print(f"     TEXT: {item['original'][:200]}")

print(f"{'─'*65}")
print()
print("📝 Discussion:")
print("  - Neutral reviews are hardest to classify (very few training samples).")
print("  - Negation (e.g. 'not good') is a known TF-IDF weakness.")
print("  - Class imbalance (357 pos vs 32 neg) biases the model toward positive.")
print()


# =============================================================================
# Final Summary
# =============================================================================

print("=" * 60)
print("  FINAL RESULTS SUMMARY")
print("=" * 60)
print(f"  Dataset      : {len(df)} Amazon Fashion reviews")
print(f"  Labels       : positive / neutral / negative")
print(f"  Train/Test   : {len(X_train)} / {len(X_test)} (80/20, stratified)")
print()
print("  Model Accuracy Rankings:")
for rank, (model, acc) in enumerate(sorted(results.items(), key=lambda x: -x[1]), 1):
    marker = "  ← BEST" if rank == 1 else ""
    print(f"    {rank}. {model:<25} {acc:.4f}{marker}")
print()
best_name = max(results, key=results.get)
print(f"  Best model   : {best_name} ({results[best_name]:.4f})")
print(f"  Misclassified: {len(misclassified)} / {len(y_test)} reviews")
print("=" * 60)
print()
print("📦 Charts saved:")
print("   class_distribution.png")
print("   model_comparison.png")
print("   confusion_matrix.png")
print("   top_features.png")
print()
print("✅ Done!")


# =============================================================================
# Interactive Prediction GUI (tkinter)
# =============================================================================

import tkinter as tk
from tkinter import ttk, font as tkfont

# ── Theme colours ──────────────────────────────────────────────────────────────
BG          = "#1e1e2e"
CARD        = "#2a2a3d"
ACCENT      = "#7c6ff7"
TEXT_MAIN   = "#e0e0f0"
TEXT_SUB    = "#9090b0"
BTN_BG      = "#7c6ff7"
BTN_FG      = "#ffffff"
CLR = {
    'positive': ('#2d4a2d', '#4CAF50', '😊  POSITIVE'),
    'neutral':  ('#4a3d1a', '#FFC107', '😐  NEUTRAL'),
    'negative': ('#4a1a1a', '#F44336', '😠  NEGATIVE'),
}

def run_gui():
    root = tk.Tk()
    root.title("Sentiment Analyzer")
    root.configure(bg=BG)
    root.resizable(False, False)

    # ── Center window on screen ──────────────────────────────────────────────
    W, H = 620, 580
    root.geometry(f"{W}x{H}")
    root.update_idletasks()
    x = (root.winfo_screenwidth()  - W) // 2
    y = (root.winfo_screenheight() - H) // 2
    root.geometry(f"{W}x{H}+{x}+{y}")

    pad = dict(padx=24, pady=10)

    # ── Title ─────────────────────────────────────────────────────────────────
    tk.Label(root, text="🔍  Sentiment Analyzer",
             bg=BG, fg=TEXT_MAIN,
             font=("Segoe UI", 18, "bold")).pack(pady=(22, 2))
    tk.Label(root, text="Amazon Fashion Reviews · Tuned LR + TF-IDF",
             bg=BG, fg=TEXT_SUB,
             font=("Segoe UI", 10)).pack(pady=(0, 14))

    # ── Input card ────────────────────────────────────────────────────────────
    input_frame = tk.Frame(root, bg=CARD, bd=0, relief="flat")
    input_frame.pack(fill="x", **pad)

    tk.Label(input_frame, text="Enter a product review:",
             bg=CARD, fg=TEXT_SUB,
             font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(12, 4))

    text_box = tk.Text(input_frame, height=5, width=60,
                       bg="#16162a", fg=TEXT_MAIN,
                       insertbackground=TEXT_MAIN,
                       font=("Segoe UI", 11),
                       relief="flat", bd=0,
                       wrap="word",
                       highlightthickness=1,
                       highlightbackground=ACCENT,
                       highlightcolor=ACCENT)
    text_box.pack(padx=14, pady=(0, 14), fill="x")

    # ── Analyze button ────────────────────────────────────────────────────────
    def analyze():
        review = text_box.get("1.0", "end").strip()
        if not review:
            result_label.config(text="⚠️  Please enter a review first.",
                                fg="#FFC107", bg=CARD)
            conf_frame.pack_forget()
            return

        cleaned = preprocess_text(review)
        vec     = tfidf.transform([cleaned])
        pred    = best_model.predict(vec)[0]
        bg_col, accent_col, emoji_text = CLR[pred]

        # Update result card
        result_card.config(bg=bg_col)
        result_label.config(text=emoji_text, fg=accent_col, bg=bg_col,
                            font=("Segoe UI", 20, "bold"))
        result_sub.config(bg=bg_col,
                          text=f'Classified as  "{pred.upper()}"',
                          fg=accent_col)

        # Confidence bars
        conf_frame.pack(fill="x", **pad)
        for widget in conf_frame.winfo_children():
            widget.destroy()

        tk.Label(conf_frame, text="Confidence", bg=CARD, fg=TEXT_SUB,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(10, 6))

        if hasattr(best_model, 'predict_proba'):
            proba    = best_model.predict_proba(vec)[0]
            prob_dict = dict(zip(best_model.classes_, proba))
        else:
            # LinearSVC fallback — decision function softmax approximation
            scores = best_model.decision_function(vec)[0]
            exp_s  = np.exp(scores - np.max(scores))
            prob_dict = dict(zip(best_model.classes_, exp_s / exp_s.sum()))

        BAR_MAX = 420
        for cls in ['positive', 'neutral', 'negative']:
            p   = prob_dict.get(cls, 0)
            row = tk.Frame(conf_frame, bg=CARD)
            row.pack(fill="x", padx=14, pady=3)
            tk.Label(row, text=f"{cls:<10}", bg=CARD, fg=TEXT_MAIN,
                     font=("Segoe UI", 10), width=10, anchor="w").pack(side="left")
            track = tk.Frame(row, bg="#16162a", height=14,
                             width=BAR_MAX, relief="flat")
            track.pack(side="left", padx=(6, 0))
            track.pack_propagate(False)
            fill_w = max(4, int(p * BAR_MAX))
            _, bar_col, _ = CLR[cls]
            tk.Frame(track, bg=bar_col, width=fill_w, height=14).place(x=0, y=0)
            tk.Label(row, text=f"{p:.1%}", bg=CARD, fg=TEXT_MAIN,
                     font=("Segoe UI", 10), width=6).pack(side="left", padx=(8, 0))

        tk.Frame(conf_frame, bg=CARD, height=12).pack()   # bottom padding

    btn = tk.Button(root, text="Analyze Sentiment",
                    bg=BTN_BG, fg=BTN_FG,
                    font=("Segoe UI", 11, "bold"),
                    relief="flat", bd=0,
                    activebackground="#6558d4",
                    activeforeground="#ffffff",
                    cursor="hand2",
                    padx=24, pady=8,
                    command=analyze)
    btn.pack(pady=(4, 14))

    # ── Result card ───────────────────────────────────────────────────────────
    result_card = tk.Frame(root, bg=CARD, bd=0)
    result_card.pack(fill="x", **pad)

    result_label = tk.Label(result_card, text="Result will appear here",
                            bg=CARD, fg=TEXT_SUB,
                            font=("Segoe UI", 20, "bold"))
    result_label.pack(pady=(18, 2))

    result_sub = tk.Label(result_card, text="",
                          bg=CARD, fg=TEXT_SUB,
                          font=("Segoe UI", 10))
    result_sub.pack(pady=(0, 18))

    # ── Confidence bars card ──────────────────────────────────────────────────
    conf_frame = tk.Frame(root, bg=CARD, bd=0)
    # (packed on first analyze click)

    # ── Clear button ──────────────────────────────────────────────────────────
    def clear():
        text_box.delete("1.0", "end")
        result_label.config(text="Result will appear here",
                            fg=TEXT_SUB, bg=CARD,
                            font=("Segoe UI", 20, "bold"))
        result_sub.config(text="", bg=CARD)
        result_card.config(bg=CARD)
        conf_frame.pack_forget()

    tk.Button(root, text="Clear",
              bg=CARD, fg=TEXT_SUB,
              font=("Segoe UI", 9),
              relief="flat", bd=0,
              activebackground=BG,
              cursor="hand2",
              padx=12, pady=4,
              command=clear).pack(pady=(0, 16))

    # Bind Enter key (Ctrl+Enter to analyze)
    root.bind("<Control-Return>", lambda e: analyze())

    print("\n✅ GUI launched — close the window to exit.")
    root.mainloop()

run_gui()