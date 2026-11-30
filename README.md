# Detecting SMS Scam Intent with a Rule-Based Intent Parser, Naive Bayes and k-NN

**Authors:** Lady Jean Geverola · Hermes Benjs Monta

A lightweight, explainable system that flags scam (spam) intent in short SMS messages. It is framed as a **warning label** shown to the reader, not a filter that deletes messages. It combines:

- a **rule-based intent parser** (5 slots, 3 combination rules), and
- **Multinomial Naive Bayes** and **k-NN** classifiers, both implemented **from scratch in NumPy** and verified against scikit-learn.

We compare Bag-of-Words (BoW) features with **hybrid** features (BoW + parser output) to measure what the NLP component adds.

**Headline result (held-out test set, 763 messages, 88 spam):** main hybrid Naive Bayes spam F1 = **0.923** (precision 0.894, recall 0.955); best hybrid k-NN (cosine) F1 = **0.919** (precision 0.940, recall 0.898). Keyword baseline: 0.556. Majority baseline: 0.000 (despite 88.5% accuracy).

---

## Repository Structure

```text
.
├── README.md
├── SMS_Spam_Detection_Final.ipynb      # all code, tests and outputs
├── data/
│   └── spam_clean.csv                  # cleaned dataset (5,135 rows before the in-notebook second dedup pass)
└── results/
    ├── splits.json                     # seed, train/test indices, 5 CV folds
    ├── parser_flag_frequency_train.csv
    ├── cv_all_folds.csv
    ├── cv_summary_all_configs.csv
    ├── cv_best_per_family.csv
    ├── test_results.csv
    ├── test_errors.csv
    ├── nb_top_spam_tokens.csv
    ├── edge_cases.csv
    └── figures/
        ├── fig1_parser_flags_by_class.png
        ├── fig2_cv_bow_vs_hybrid.png
        ├── fig3_tuning_curves.png
        ├── fig4_test_f1_all_models.png
        ├── fig5_confusion_matrices.png
        ├── fig6_nb_precision_recall.png
        └── fig7_nb_top_tokens.png
```

The `results/` folder and its figures are generated when you run the notebook.

---

## Methodology and Pipeline

### 1. Dataset audit and cleaning
Source: SMS Spam Collection (Almeida et al., 2011), Kaggle version (5,572 messages: 4,825 ham, 747 spam).

- **50 split rows fixed** (45 ham, 5 spam): commas inside messages pushed text into the "Unnamed" columns; fragments were rejoined.
- **Two-pass deduplication:** pass 1 on normalized text (403 exact duplicates; 437 after normalization) gives 5,135 messages (4,515 ham, 620 spam). Pass 2 (identical once digits, punctuation and spaces are removed) removes 50 more (35 spam, 15 ham), giving **5,085 unique messages (4,500 ham, 585 spam)**.
- No identical message has conflicting labels. Removing near-duplicate scam templates before splitting prevents the same template from appearing in both training and test sets.

### 2. Split and evaluation protocol
- Stratified **85/15** train/test split, `SEED = 42`: **4,322 train (497 spam)**, **763 test (88 spam)**.
- Tuning with **stratified 5-fold CV** on the training set (folds of 864–865 messages, 99–100 spam each). The vocabulary is rebuilt inside every fold to prevent data leakage. Selection metric: mean spam F1.
- The test set is used **once**, after retraining the chosen settings on all training data (enforced in code).

### 3. Rule-based intent parser (reads the raw message)

| Slot | Detects |
|---|---|
| `ACTION` | request to act: call, text, reply, click, claim, send, visit... |
| `CHANNEL` | URL, phone number (10+ digits), short code ("text WIN to 80086") |
| `REWARD` | prize, cash, free, voucher, or any currency amount |
| `URGENCY` | now, today, urgent, expires, "within 24 hrs"... |
| `THREAT` | account, suspended, verify, PIN, password... |

Combination rules: **R1** ACTION within 6 words of a CHANNEL · **R2** REWARD + CHANNEL · **R3** URGENCY + ACTION. The parser emits 12 flags (`ACTION, CHANNEL, URL, PHONE, SHORTCODE, CURRENCY, REWARD, URGENCY, THREAT, R1, R2, R3`) and pseudo-tokens such as `__r1__`. Word lists are fixed in advance and never learned from validation or test data.

### 4. Preprocessing
Lowercase → placeholder tokens (`urltoken`, `phonetoken`, `moneytoken`, `numtoken`) → remove apostrophes → keep `!` as a token → drop other punctuation → optional removal of a 34-word custom stopword list (spam-signal words like *you, your, now, free, call, txt* are kept). The vocabulary comes from training data only and drops words seen fewer than twice.

### 5. Models (NumPy only)
- **Multinomial Naive Bayes** with Laplace smoothing $\alpha$ and log-probabilities (McCallum & Nigam, 1998). Hybrid = parser pseudo-tokens appended to the tokens.
- **k-NN** with Euclidean or cosine distance and majority voting, $k \in \{1, 3, 5, 7, 9\}$. Hybrid = word counts + $w \times 12$ parser flags, $w \in \{1, 2, 3\}$.
- **Baselines:** majority (always ham), keyword ($\ge N$ of 25 keywords, $N \in \{1, 2, 3\}$), rules only (R1 or R2 or R3 fires).
- **Verification:** all **50/50 automated checks passed**. Our Naive Bayes gives predictions identical to scikit-learn's `MultinomialNB`, and our k-NN agrees with `KNeighborsClassifier` on 100% of validation messages (Euclidean and cosine).

---

## Results

### Dataset and split summary

| Stage | Messages | Ham | Spam |
|---|---|---|---|
| Raw file | 5,572 | 4,825 | 747 |
| After pass 1 | 5,135 | 4,515 | 620 |
| After pass 2 (final) | 5,085 | 4,500 | 585 (11.5%) |
| Train (85%) | 4,322 | 3,825 | 497 |
| Test (15%) | 763 | 675 | 88 |

### Parser flag firing rates (training set)

| Flag | % Ham | % Spam |
|---|---|---|
| ACTION | 9.9 | 84.9 |
| CHANNEL | 0.2 | 79.5 |
| URL | 0.2 | 18.9 |
| PHONE | 0.0 | 55.7 |
| SHORTCODE | 0.0 | 24.9 |
| CURRENCY | 0.2 | 53.1 |
| REWARD | 2.7 | 72.2 |
| URGENCY | 9.3 | 36.8 |
| THREAT | 0.7 | 1.8 |
| R1 | 0.1 | 68.4 |
| R2 | 0.1 | 60.6 |
| R3 | 1.5 | 33.6 |

![Parser Flag Firing Rates by Class](results/figures/fig1_parser_flags_by_class.png)

**Interpretation:** Contact channels (`PHONE`, `SHORTCODE`, `URL`) and combination rules (`R1`, `R2`) fire almost exclusively on spam ($\le 0.2\%$ in ham vs. $60.6\%\text{--}79.5\%$ in spam), providing high-precision structural signals. In contrast, `THREAT` rarely fires ($1.8\%$ in spam) because the 2011 corpus predates modern account-suspension phishing.

### 5-fold cross-validation (best setting per family; mean over 5 folds)

| Model | Features | Best setting | Precision | Recall | F1 ± std | Accuracy |
|---|---|---|---|---|---|---|
| Naive Bayes | Hybrid, stopwords kept | $\alpha = 0.1$ | 0.948 | 0.946 | 0.947 ± 0.014 | 0.988 |
| Naive Bayes | BoW, stopwords kept | $\alpha = 0.5$ | 0.950 | 0.944 | 0.946 ± 0.016 | 0.988 |
| Naive Bayes | BoW | $\alpha = 1.0$ | 0.935 | 0.946 | 0.940 ± 0.010 | 0.986 |
| Naive Bayes (main) | Hybrid | $\alpha = 0.1$ | 0.930 | 0.950 | 0.939 ± 0.008 | 0.986 |
| k-NN cosine | Hybrid | $k = 5, w = 2$ | 0.944 | 0.903 | 0.923 ± 0.009 | 0.983 |
| k-NN Euclidean | Hybrid | $k = 5, w = 3$ | 0.981 | 0.847 | 0.909 ± 0.024 | 0.981 |
| k-NN cosine | BoW | $k = 3$ | 0.804 | 0.883 | 0.841 ± 0.016 | 0.962 |
| Rules only | Parser | – | 0.865 | 0.773 | 0.816 ± 0.022 | 0.960 |
| k-NN Euclidean | BoW | $k = 1$ | 0.913 | 0.708 | 0.795 ± 0.027 | 0.958 |
| Keyword | – | $N = 2$ | 0.909 | 0.421 | 0.574 ± 0.050 | 0.929 |
| Majority | – | – | 0.000 | 0.000 | 0.000 | 0.885 |

![Cross-Validation BoW vs Hybrid Comparison](results/figures/fig2_cv_bow_vs_hybrid.png)

![Hyperparameter Tuning Curves](results/figures/fig3_tuning_curves.png)

**Does the parser help? (CV F1, BoW → Hybrid):** k-NN Euclidean $0.795 \rightarrow 0.909$ (**+0.114**) · k-NN cosine $0.841 \rightarrow 0.923$ (**+0.082**) · Naive Bayes $0.940 \rightarrow 0.939$ (**−0.001**).

**Tuning & integration behavior:** Adding weighted parser flags gives k-NN dense structural coordinates, substantially reducing false positives and lifting k-NN F1 by 8–11 points. Naive Bayes already captures channel and currency patterns via preprocessing placeholders (`urltoken`, `phonetoken`, `moneytoken`), so its CV F1 remains steady around 0.94 while favoring lighter smoothing ($\alpha = 0.1$) in hybrid mode. Keeping all words (no stopword removal) slightly improves Naive Bayes CV F1 by retaining subtle function-word cues.

### Held-out test set (763 messages, 88 spam)

| Model | Features | Precision | Recall | F1 | FP | FN | ms/message |
|---|---|---|---|---|---|---|---|
| Naive Bayes | Hybrid, stopwords kept | 0.913 | 0.955 | 0.933 | 8 | 4 | 0.004 |
| Naive Bayes (main) | Hybrid | 0.894 | 0.955 | 0.923 | 10 | 4 | 0.004 |
| k-NN cosine | Hybrid | 0.940 | 0.898 | 0.919 | 5 | 9 | 0.697 |
| Naive Bayes | BoW, stopwords kept | 0.892 | 0.943 | 0.917 | 10 | 5 | 0.004 |
| k-NN Euclidean | Hybrid | 0.962 | 0.864 | 0.910 | 3 | 12 | 0.826 |
| Naive Bayes | BoW | 0.844 | 0.920 | 0.880 | 15 | 7 | 0.004 |
| Rules only | Parser | 0.865 | 0.875 | 0.870 | 12 | 11 | 0.001 |
| k-NN cosine | BoW | 0.821 | 0.886 | 0.852 | 17 | 10 | 0.763 |
| k-NN Euclidean | BoW | 0.913 | 0.716 | 0.803 | 6 | 25 | 0.900 |
| Keyword | – | 0.822 | 0.420 | 0.556 | 8 | 51 | 0.004 |
| Majority | – | 0.000 | 0.000 | 0.000 | 0 | 88 | – |

FP = ham flagged as spam; FN = spam missed. Timings come from one free Colab CPU session and vary between runs.

![Held-Out Test F1 Across All Models](results/figures/fig4_test_f1_all_models.png)

![Test Set Confusion Matrices](results/figures/fig5_confusion_matrices.png)

![Naive Bayes Precision-Recall Trade-off](results/figures/fig6_nb_precision_recall.png)

**Test set analysis:** On unseen data, hybrid Naive Bayes improves over BoW-only Naive Bayes from 0.880 to **0.923** (+0.043 F1) by cutting false positives from 15 to 10 and false negatives from 7 to 4 (catching 84 of 88 test scams). Because the system operates as a user-facing warning label rather than an auto-delete filter, Naive Bayes's higher recall (0.955) and ~200× faster inference (~0.004 ms/msg) make it more suitable than k-NN's slightly higher precision.

### Model explainability & top spam tokens

![Top 20 Naive Bayes Spam Tokens by Log-Odds](results/figures/fig7_nb_top_tokens.png)

**Explainability insights:** Every verdict can be audited directly. Naive Bayes decisions are driven by transparent log-odds weights—led by normalized channel and currency tokens (`phonetoken`, `moneytoken`, `urltoken`) alongside classic scam terms (`claim`, `prize`, `won`, `awarded`)—while k-NN surfaces the nearest historical training messages and the parser lists the exact slots and rules (`R1`–`R3`) that triggered.

### Qualitative edge-case evaluation (13 hand-written probes)

| Approach | Correct |
|---|---|
| Rules only | **9 / 13** |
| Naive Bayes | 8 / 13 |
| k-NN | 8 / 13 |
| Keyword | 7 / 13 |

Probes use invented numbers and links and are **not** part of the test metrics. No approach handled legitimate messages that share a scam's structure (store promo with URL, genuine bank alert, friend's link). Cases 10 (e-wallet phishing) and 11 (Taglish) passed only through old English surface cues. Case 8 ("Hi mum" scam, no channel) was caught only by the rules (R3); case 9 (broken-up URL) was missed by every approach. Details are in `results/edge_cases.csv`.

---

## Setup and Reproducibility

**Dependencies:** `numpy`, `pandas`, `matplotlib`, `scikit-learn` (scikit-learn is used only to verify our implementations). The notebook also uses Python's standard library (`re`, `os`, `json`).

**Random seed:** `SEED = 42` (split, folds and sampling). Two complete runs produced identical results; only timings varied.

### Option A: Google Colab
1. Put `spam_clean.csv` in `My Drive/NLP Project/data/` (if the folder is shared, add a shortcut to My Drive).
2. Open `SMS_Spam_Detection_Final.ipynb` in Colab and choose **Runtime → Run all**.
3. If the Drive mount fails, the first cell falls back to an upload dialog for `spam_clean.csv`.
4. Download the `results/` folder before closing the tab if you used the upload fallback.

### Option B: Local
```bash
pip install numpy pandas matplotlib scikit-learn jupyter
export NLP_PROJECT_DIR=/path/to/project   # folder that contains data/spam_clean.csv
jupyter notebook SMS_Spam_Detection_Final.ipynb
```

Every phase ends with `PASS:` checks and the notebook stops if one fails. The final cells include an **interactive demo**: type an SMS message and see the Naive Bayes verdict, log-odds score, parser red flags, influential words, nearest training messages, and the rules-only and keyword results.

---

## Key Takeaways

- Simple, transparent models detect spam well: Naive Bayes reaches spam F1 of about 0.92–0.93 on the test set, and every prediction is explainable.
- The intent parser helps **k-NN** a lot (+0.08 to +0.11 CV F1) but **Naive Bayes** barely (−0.001), because the cleaner's placeholder tokens already carry the channel and money cues.
- The parser alone is a strong baseline (test F1 0.870), above both BoW-only k-NN models.
- Naive Bayes is about 200× faster than k-NN at prediction time (about 0.004 ms vs 0.7–0.9 ms per message).
- Under the warning-label framing, Naive Bayes's higher recall (0.955) is the better fit than k-NN's higher precision.
- Differences under about 0.01 F1 correspond to one or two test messages and should not be over-interpreted.

## Limitations

- English SMS from the **2011 UK-centric SMS Spam Collection**: no Philippine, Taglish or e-wallet scams, and no modern scam types (OTP lures, crypto).
- Only 88 spam messages in the test set; labels are binary and include some likely noise.
- Parser word lists were written for 2011-era spam. Main errors are scams with no channel and legitimate messages that mention money.
- Edge cases are qualitative and author-written.
- Suggested parser improvements: add "verify" to the ACTION list, match URLs written with spaces, and add patterns for social-engineering scams with no channel.

## AI-Use Statement

We used Claude (Anthropic) to help write the notebook code and to check the grammar and consistency of the results write-up from the outputs of our own Colab runs. All reported numbers come from those runs.

## References

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262.
- McCallum, A., & Nigam, K. (1998). A comparison of event models for naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*, 41–48.
- UCI Machine Learning. (2016). *SMS spam collection dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
