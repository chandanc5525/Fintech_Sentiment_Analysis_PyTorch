![Fintech Sentiment Analysis](fintech_banner.png)

# Fintech_Sentiment_Analysis_PyTorch

> Real-time sentiment intelligence for fintech customer feedback — from
> ground-up NLP preprocessing to transformer-based fine-tuning.

## Problem Statement

Fintech platforms — UPI applications, mobile banking apps, credit/debit
card issuers, lending products, trading platforms, and digital wallets —
generate a continuous stream of unstructured textual feedback through
app-store reviews and live customer-support conversations. Embedded
within this stream are early, high-value signals of customer distress:
failed transactions, blocked cards, delayed refunds, rejected KYC
verifications, and unresolved disputes.

Left unmonitored, these signals surface only after a customer has
already escalated, churned, or posted publicly, by which point the
cost of remediation — financial, reputational, and regulatory — is
significantly higher than if the signal had been acted on at the
moment it was generated.

This project addresses that gap by building a sentiment-classification
pipeline capable of scoring incoming fintech feedback — reviews and
support-chat messages alike — into **negative**, **neutral**, or
**positive** sentiment in real time, enabling automatic triage and
escalation of at-risk interactions before they compound into customer
attrition.

The objective is threefold:

1. **Establish NLP fundamentals** — demonstrate manual text
   preprocessing and vectorization (tokenization, stopword removal,
   stemming/lemmatization, Bag-of-Words, TF-IDF, and embeddings) as the
   foundation for any downstream model.
2. **Build a sequence model from first principles** — design and train
   a PyTorch RNN/LSTM/GRU-based classifier to capture sequential
   dependencies in customer language.
3. **Leverage transfer learning** — fine-tune a pretrained transformer
   (e.g., DistilBERT/BERT) on the same task to establish a
   production-grade benchmark, enabling a direct, quantified comparison
   between a from-scratch sequence model and a fine-tuned pretrained
   model.

The resulting classifier is intended to sit behind a real-time
inference service, consuming a continuous stream of reviews and chat
messages and emitting sentiment scores that a monitoring dashboard or
alerting system can act on immediately.

## Dataset Overview

Realistic text dataset for **real-time fintech customer-sentiment
monitoring** — app-store reviews (UPI apps, mobile banking, cards, loans,
trading platforms, digital wallets) plus live support-chat messages.

## Real-time domain application

Incoming app reviews and support-chat messages are streamed
through this pipeline to score sentiment the instant a message arrives.
Negative/urgent messages — failed transactions, blocked cards, stuck refunds,
KYC rejections — get auto-flagged and routed to a human agent within seconds,
instead of waiting for the customer to escalate or churn. This is the kind of
model that sits behind a FastAPI inference endpoint, fed by a message queue
(Kafka/webhook) from the support/review ingestion system, with a live
dashboard (e.g. Streamlit) showing sentiment trend per product line.

## Files

| File | Rows | Purpose |
|---|---|---|
| `sentiment_raw_sample.csv` | 25 | Small, human-readable sample — use this first for manual preprocessing walkthroughs (regex cleanup, tokenization, stopword removal, stemming/lemmatization) before touching the full set. |
| `sentiment_train.csv` | ~930 | Training split |
| `sentiment_val.csv` | ~198 | Validation split (model selection / early stopping) |
| `sentiment_test.csv` | ~201 | Held-out test split (final evaluation only) |

## Columns

- `id` — row id
- `text` — the review or chat message (contains realistic noise: mixed casing, emojis, slang like "asap"/"tbh", exclamation runs, elongated words — intentional, so preprocessing steps have something real to clean)
- `label` — `negative` / `neutral` / `positive` (balanced ~33/33/33 per split)
- `source` — `app_review` or `support_chat` (two sub-domains of the same task; can be dropped or used as an auxiliary feature)

## Suggested pipeline (matches your 3 build stages)

**1. Preprocessing + vectorization (manual, from scratch)**
- Lowercasing, punctuation/emoji stripping, contraction expansion
- Tokenization (`nltk.word_tokenize` or a custom regex tokenizer)
- Stopword removal, stemming (Porter) vs. lemmatization (WordNet) — compare both
- Vectorization: Bag-of-Words, TF-IDF, then move to dense embeddings (train a small Word2Vec/GloVe-style embedding on `sentiment_train.csv`, or build a `vocab -> index` map for the `nn.Embedding` layer in stage 2)
- `sentiment_raw_sample.csv` is small enough to print token-by-token at each step for a book/tutorial walkthrough

**2. PyTorch RNN from scratch**
- Build vocabulary from `sentiment_train.csv`, pad/truncate sequences
- `nn.Embedding -> nn.RNN/LSTM/GRU -> nn.Linear(hidden_dim, 3)` for the 3 classes
- Train on `sentiment_train.csv`, tune on `sentiment_val.csv`, report final metrics on `sentiment_test.csv`
- Good place to contrast vanilla RNN vs. LSTM/GRU on vanishing-gradient behavior, since some support-chat messages are longer sequences

**3. Pretrained model fine-tuning**
- Fine-tune `distilbert-base-uncased` (or `bert-base-uncased`) via Hugging Face `transformers` on the same train/val/test split
- Same label space (`negative`/`neutral`/`positive`) so you can directly compare RNN-from-scratch vs. fine-tuned-transformer accuracy/F1 — a strong before/after narrative for the book
- `source` column lets you also show a quick domain-adaptation note (app_review vs. support_chat performance)

## Scaling up

If you need a larger corpus or more lexical variety later (more services,
support topics, or additional message templates), just let me know and I'll
prepare an expanded version — no code to run on your end.
