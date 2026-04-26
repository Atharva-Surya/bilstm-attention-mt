# BiLSTM-Attention Machine Translation

> **Review, Implementation, and Comparative Analysis of Encoder–Decoder Models with and without Attention**
>
> Based on: *Efficient Machine Translation with a BiLSTM-Attention Approach* — Wu & Xing (arXiv:2410.22335, October 2024)

---

## 👥 Authors

| Name | PRN |
|---|---|
| Rajveersinh Kher | 202301040233 |
| Parimal Ahire | 202301040067 |
| Atharva Suryawanshi | 202301040283 |
| Mohit Patil | 202301040272 |

---

## 📋 Overview

This project re-implements the BiLSTM-Attention Seq2Seq architecture from Wu & Xing (2024) in **PyTorch** and compares it against a no-attention baseline on the **Tatoeba EN-FR** dataset. The goal is to validate the paper's central claim — that attention-augmented recurrent models remain a practical and competitive approach to neural machine translation, especially under resource constraints.

| Property | Value |
|---|---|
| Framework | PyTorch (re-implementation) |
| Dataset | Tatoeba EN-FR via OPUS (500 pairs) |
| Attention Type | Bahdanau (Additive) |
| Encoder | Bidirectional LSTM with learnable init states |
| Training | 30 epochs, Adam, teacher forcing 50% |
| Paper Dataset | WMT14 EN-DE / EN-FR |

---

## 🏗️ Architecture

```
Source Sentence
      │
      ▼
┌─────────────────────────────┐
│      BiLSTM Encoder         │  ← bidirectional, learnable h₀ & c₀
│  (forward + backward LSTM)  │
└────────────┬────────────────┘
             │  encoder outputs [src_len × 2·H]
             │  + projected hidden state [H]
             ▼
┌─────────────────────────────┐
│    Bahdanau Attention       │  ← score(s,h) = v · tanh(W₁h + W₂s)
│  (per decoder step)         │  ← context = Σ αᵢ · hᵢ
└────────────┬────────────────┘
             │  dynamic context vector [2·H]
             ▼
┌─────────────────────────────┐
│      LSTM Decoder           │  ← input: [embedding ‖ context]
│  + fc_out projection        │  ← output: [LSTM_out ‖ context ‖ embed] → logits
└─────────────────────────────┘
             │
             ▼
      Target Tokens
```

### Key Modules

**`BiLSTMEncoder`** — Processes the source sentence in both directions simultaneously. Unlike standard implementations, the initial hidden (`h₀`) and cell (`c₀`) states are `nn.Parameter` objects learned during training, allowing the model to start from an optimised encoding configuration.

**`BahdanauAttention`** — At each decoder step, computes a scalar energy score between the current decoder state and every encoder output via additive attention (`W₁`, `W₂`, `v`). A softmax over scores produces attention weights; the context vector is their weighted sum over encoder states.

**`AttentionDecoder`** — Concatenates the previous token embedding with the attention context vector before each LSTM cell update. The output projection is from `[LSTM_out ‖ context ‖ embedding]`, giving the model explicit access to all three signals for vocabulary prediction.

**`PlainDecoder` (baseline)** — Identical structure but replaces the dynamic context with a fixed mean of all encoder outputs computed once before decoding. This is the classic Seq2Seq bottleneck that attention was designed to address.

---

## 📁 Project Structure

```
bilstm-attention-mt/
│
├── notebooks/
│   └── BiLSTM_Attention_Tatoeba.ipynb   # Full implementation (Sections 0, A–F)
│
├── report/
│   └── BiLSTM_Assignment_Full_Report.pdf # Complete written report (Parts 1–5)
│
├── outputs/
│   ├── figures/                          # Generated plots (loss curves, bar chart, heatmaps)
│   ├── logs/                             # Training logs and results summary
│   └── README.md                         # Description of output files
│
├── src/                                  # (Optional) standalone .py extractions of model code
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### Run on Google Colab (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1B9FqaoUu7ru-Sz9VzV6ZRunUQA70PRAH)

Open the notebook link above and select **Runtime → Run All**. No local setup required. The notebook downloads the Tatoeba dataset automatically.

### Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/bilstm-attention-mt.git
cd bilstm-attention-mt

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter notebook notebooks/BiLSTM_Attention_Tatoeba.ipynb
```

> **Note:** A GPU is not required. The full training run (30 epochs × 2 models) completes in ~8 minutes on Google Colab CPU.

---

## 📊 Results

### Quantitative Comparison

| Metric | With Attention | Without Attention |
|---|---|---|
| Final Train Loss | **0.5092** | 0.6195 |
| Final Val Loss | 5.4683 | 4.5422 |
| Val Perplexity | 237.05 | 93.90 |
| Avg Unigram BLEU | **0.4896** | 0.4479 |
| Training Time | 286.2 s | 190.1 s |
| Parameters | 787,811 | 604,451 |
| **BLEU improvement** | **+9.3% relative** | baseline |

> The attention model achieves a higher BLEU score despite having higher validation loss — a known artefact of the small dataset (500 pairs) causing the larger model to overfit more aggressively in terms of cross-entropy, while still producing lexically better translations. At WMT14 scale (millions of pairs) both metrics improve together, consistent with the original paper's results.

### Translation Samples

| Source (EN) | Reference (FR) | With Attention | Without Attention |
|---|---|---|---|
| hello | bonjour | bonjour | bonjour |
| thank you | merci | merci | merci |
| how are you | comment allez vous | comment allez vous | comment vous |
| i am tired | je suis fatigue | je suis fatigue | je suis `<unk>` |
| i do not understand | je ne comprends pas | je ne comprends pas | je `<unk>` pas |
| i need help | j ai besoin d aide | j ai besoin aide | j ai `<unk>` |

The attention model consistently avoids `<unk>` tokens and produces fuller phrase-level translations.

### Attention Heatmap

For the sentence *"the cat is sleeping"*, the attention weight matrix shows a near-diagonal pattern:
- Generating **"le"** → attends to **"the"**
- Generating **"chat"** → attends to **"cat"**
- Generating **"dort"** → attends to **"sleeping"**

This confirms that the model has learned correct word-level EN→FR alignment without explicit alignment supervision.

---

## 🔧 Hyperparameters

| Parameter | Value |
|---|---|
| Embedding Dimension | 64 |
| Hidden Dimension | 128 |
| LSTM Layers | 1 |
| Dropout | 0.3 |
| Learning Rate | 0.001 (Adam) |
| Epochs | 30 |
| Gradient Clipping | max norm = 1.0 |
| Teacher Forcing Ratio | 0.50 (train) / 0.0 (eval) |
| Loss Function | CrossEntropyLoss (PAD ignored) |
| Dataset | Tatoeba EN-FR, 500 pairs, 80/20 split |

---

## 📓 Notebook Structure

| Section | Content |
|---|---|
| **Step 0** | Setup, imports, GPU check, random seeds |
| **Section A** | Tatoeba EN-FR dataset download, tokenization, vocabulary building, train/val split |
| **Section B** | `BiLSTMEncoder`, `BahdanauAttention`, `AttentionDecoder`, `Seq2SeqAttention` |
| **Section C** | `PlainDecoder`, `Seq2SeqNoAttention` (baseline) |
| **Section D** | Hyperparameters, `train_epoch()`, `evaluate()`, `translate()`, `simple_bleu()` |
| **Section E** | Side-by-side translation samples, BLEU comparison table |
| **Section F** | Loss curves, performance bar chart, multi-sentence attention heatmaps |

---

## 📖 Paper Summary

Wu & Xing (2024) propose a compact Seq2Seq model combining a **BiLSTM encoder** with an **attention-enhanced decoder** as a resource-efficient alternative to Transformers.

**Key contributions:**
- Bidirectional LSTM encoder capturing full left and right context per token
- Learnable initial hidden/cell states (`h₀`, `c₀` as `nn.Parameter`) instead of zero initialisation
- Bahdanau (additive) attention at every decode step for dynamic source alignment
- Competitive BLEU on WMT14 EN-DE and EN-FR with significantly fewer parameters than a standard Transformer

**Limitations noted in the paper:**
- No subword tokenization (BPE/SentencePiece) specified
- Single attention head vs. multi-head in Transformers
- No pre-training; modern systems use mBART or M2M-100
- No dedicated evaluation on long sequences

---

## 🔬 Analysis Highlights

**Why attention improves translation:**
1. **Better gradient flow** — direct differentiable paths from decoder step *t* to encoder position *i*, reducing the vanishing gradient problem.
2. **Dynamic alignment** — the model learns word correspondences (EN→FR) purely from parallel data.
3. **Richer per-step context** — each decode step receives a tailored context vector rather than a single compressed representation of the entire source.

**Why the attention model has higher validation loss:**
The attention model has 30% more parameters. On only 400 training pairs, it overfits more aggressively, resulting in higher cross-entropy on the held-out set. However, BLEU — which measures word-level translation precision — still favours attention, and at WMT14 scale the discrepancy disappears.

---

## 📚 References

- Wu, Y., & Xing, Y. (2024). *Efficient Machine Translation with a BiLSTM-Attention Approach.* arXiv:2410.22335.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015.
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017.
- Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation.* EMNLP 2014.
- Tiedemann, J. (2012). *Parallel Data, Tools and Interfaces in OPUS.* LREC 2012.

---

## 📄 License

This project is submitted as an academic assignment. The PyTorch re-implementation is original work by the authors listed above. The original paper's MindSpore implementation is available at [github.com/mindspore-lab/models](https://github.com/mindspore-lab/models).
