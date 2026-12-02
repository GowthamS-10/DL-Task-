
import inspect
import importlib
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
    set_seed,
)

SEED = 42
MODEL_NAME = "distilbert-base-uncased"
OUT_DIR = "distilbert_tickets"
EPOCHS = 3
MAX_LEN = 64
TRAIN_BATCH = 16
N_INFER = 100          # texts used to time single-example inference
DEVICE_GPU = torch.cuda.is_available()

set_seed(SEED)

# Data

def clean(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def load_data() -> pd.DataFrame:
    if os.path.exists("tickets_dataset.csv"):
        return pd.read_csv("tickets_dataset.csv")
    make_dataset = importlib.import_module("nlp_baseline").make_dataset  # Task 3 generator
    df = make_dataset()
    df[["text", "label"]].to_csv("tickets_dataset.csv", index=False)
    return df


# A. Tokenizer demo

def demo_tokenizer():
    print("=" * 70)
    print("A. DistilBERT tokenizer output")
    print("=" * 70)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    sentences = [
        "My invoice was charged twice, please refund me.",
        "The app keeps crashing!",
    ]
    enc = tok(sentences, padding=True, truncation=True)   # padding shows the attention mask
    for i, s in enumerate(sentences):
        print(f"\nSentence {i + 1}: {s}")
        print("  tokens        :", tok.convert_ids_to_tokens(enc["input_ids"][i]))
        print("  input_ids     :", enc["input_ids"][i])
        print("  attention_mask:", enc["attention_mask"][i])
    print("\n(Sentence 2 is shorter, so it is padded with [PAD] and its mask has 0s.)")


# B. Pipelines

def demo_pipelines():
    device = 0 if DEVICE_GPU else -1
    print("\n" + "=" * 70)
    print("B. Pipelines")
    print("=" * 70)

    sent_texts = [
        "I love how fast the support team solved my problem.",
        "This is the worst update ever, the app is unusable.",
        "The package arrived on Tuesday.",
    ]
    sa = pipeline("sentiment-analysis", device=device)   # default: distilbert-sst2
    print("\nsentiment-analysis:")
    for t, r in zip(sent_texts, sa(sent_texts)):
        print(f"  {r['label']:<8} {r['score']:.3f}  | {t}")

    ner_texts = [
        "Sundar Pichai announced new Google offices in London and Mumbai.",
        "Apple shipped my order from California to Chennai last week.",
        "Barack Obama visited Microsoft headquarters in Seattle.",
    ]
    ner = pipeline("ner", model="dslim/bert-base-NER",
                   aggregation_strategy="simple", device=device)
    print("\nner:")
    for t in ner_texts:
        ents = [(e["word"], e["entity_group"], round(float(e["score"]), 2)) for e in ner(t)]
        print(f"  {t}\n    -> {ents}")



# C. Fine-tuning

class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok(list(texts), truncation=True, max_length=MAX_LEN)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def finetune(train_df, test_df, label2id, id2label):
    print("\n" + "=" * 70)
    print(f"C. Fine-tuning {MODEL_NAME}  (GPU: {DEVICE_GPU})")
    print("=" * 70)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label2id), id2label=id2label, label2id=label2id)

    train_ds = TextDataset(train_df.text, train_df.label.map(label2id), tok)
    test_ds = TextDataset(test_df.text, test_df.label.map(label2id), tok)

    args = dict(
        output_dir="trainer_out",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH,
        per_device_eval_batch_size=32,
        learning_rate=5e-5,
        weight_decay=0.01,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=10,
        seed=SEED,
        report_to="none",
        fp16=DEVICE_GPU,
    )
    # argument was renamed in recent transformers versions
    key = "eval_strategy" if "eval_strategy" in inspect.signature(
        TrainingArguments.__init__).parameters else "evaluation_strategy"
    args[key] = "epoch"

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**args),
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - t0

    metrics = trainer.evaluate()
    print("\nFinal eval:", {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})

    trainer.save_model(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"Saved model + tokenizer to ./{OUT_DIR}")

    # single-example inference time (batch size 1), after a short warm-up
    best = trainer.model.eval()
    dev = next(best.parameters()).device
    texts = list(test_df.text[:N_INFER])

    def one(t):
        enc = tok(t, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(dev)
        with torch.no_grad():
            best(**enc)

    for t in texts[:5]:
        one(t)
    if DEVICE_GPU:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in texts:
        one(t)
    if DEVICE_GPU:
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) / len(texts) * 1000

    return metrics["eval_accuracy"], metrics["eval_macro_f1"], train_time, infer_ms



# D. TF-IDF baseline (same split)

def tfidf_baseline(train_df, test_df):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, C=3.0)),
    ])
    X_tr = train_df.text.map(clean)
    X_te = test_df.text.map(clean)

    t0 = time.perf_counter()
    pipe.fit(X_tr, train_df.label)
    train_time = time.perf_counter() - t0

    pred = pipe.predict(X_te)
    acc = accuracy_score(test_df.label, pred)
    f1 = f1_score(test_df.label, pred, average="macro")

    texts = list(X_te[:N_INFER])
    t0 = time.perf_counter()
    for t in texts:
        pipe.predict([t])
    infer_ms = (time.perf_counter() - t0) / len(texts) * 1000
    return acc, f1, train_time, infer_ms



# Main

def main():
    demo_tokenizer()
    demo_pipelines()

    df = load_data()
    labels = sorted(df.label.unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    train_df, test_df = train_test_split(
        df, test_size=0.25, stratify=df.label, random_state=SEED)
    train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)
    print(f"\nDataset: {len(df)} texts | train {len(train_df)} | test {len(test_df)} | classes {labels}")

    b_acc, b_f1, b_train, b_infer = finetune(train_df, test_df, label2id, id2label)
    t_acc, t_f1, t_train, t_infer = tfidf_baseline(train_df, test_df)

    hw = "GPU" if DEVICE_GPU else "CPU"
    table = pd.DataFrame({
        "Model": ["TF-IDF + LogisticRegression", f"DistilBERT fine-tuned ({EPOCHS} epochs, {hw})"],
        "Accuracy": [round(t_acc, 3), round(b_acc, 3)],
        "Macro F1": [round(t_f1, 3), round(b_f1, 3)],
        "Training time (s)": [round(t_train, 2), round(b_train, 1)],
        "Inference (ms/text)": [round(t_infer, 2), round(b_infer, 1)],
    })
    print("\n" + "=" * 70)
    print("E. Comparison table")
    print("=" * 70)
    print(table.to_string(index=False))

    table.to_csv("comparison_table.csv", index=False)
    cols = list(table.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in table.iterrows():
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    with open("comparison_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\nSaved comparison_table.csv and comparison_table.md")


if __name__ == "__main__":
    main() 