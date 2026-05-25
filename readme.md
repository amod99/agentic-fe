# 🤖 Agentic Feature Engineering Loop

**GPT-4o as an evolutionary optimizer for tabular ML feature discovery**

Implements the [LLM-FE paper](https://arxiv.org/abs/2503.14434) (Abhyankar et al., Virginia Tech 2025) — an agentic loop where an LLM proposes Python feature transformation programs, a downstream model scores them on held-out AUC, and the best programs evolve into the next generation via mutation and crossover.

Demonstrated on the [Criteo Display Advertising](https://www.kaggle.com/c/criteo-display-ad-challenge) dataset (CTR prediction), with synthetic fallback if you don't have the CSV.

---

## How it works

```
┌─────────────────────────────────────────────────────┐
│                 EVOLUTIONARY LOOP                   │
│                                                     │
│   Island memory  ──►  GPT-4o  ──►  Python code     │
│        ▲           (mutation /        │             │
│        │            crossover /       ▼             │
│   store if AUC      fresh)       Sandboxed          │
│   improves  ◄──  XGBoost AUC ◄── executor          │
└─────────────────────────────────────────────────────┘
```

**Five components:**

| Component | Description |
|---|---|
| **Prompt builder** | Injects dataset context, top-K past programs with AUC gains, and operator instruction into each GPT-4o call |
| **Island memory** | 3 parallel evolutionary populations — prevents all iterations converging on the same pattern |
| **Operator schedule** | Fresh-heavy early (explore), mutation + crossover later (exploit). Temperature decays from 0.9 → 0.3 |
| **Sandbox executor** | LLM-generated code runs in a restricted namespace with import blocklist. Invalid programs are discarded without crashing the loop |
| **Evaluator** | 3-fold stratified CV with GBM. AUC *delta* (not absolute) feeds back into the next prompt |

---

## Notebooks

| Notebook | Description |
|---|---|
| [`agentic_fe_loop.ipynb`](agentic_fe_loop.ipynb) | Main agentic FE loop — GPT-4o + evolutionary search on Criteo data |
| [`ft_transformer_criteo.ipynb`](ft_transformer_criteo.ipynb) | FT-Transformer from scratch — feature-as-token architecture with attention map visualization |

---

## Quickstart

### Kaggle (recommended — free GPU, no setup)

1. Upload `agentic_fe_loop.ipynb` to Kaggle
2. Add your OpenAI API key via Kaggle Secrets → `OPENAI_API_KEY`
3. Optionally add the [Criteo dataset](https://www.kaggle.com/c/criteo-display-ad-challenge) and set `CRITEO_PATH`
4. Run all cells — ~10–15 min on CPU

### Google Colab

```python
# Cell 1: install
!pip install openai scikit-learn xgboost -q

# Cell 2: set key
import os
os.environ['OPENAI_API_KEY'] = 'sk-...'
```

Then upload and run the notebook.

### Local

```bash
pip install openai pandas numpy scikit-learn matplotlib seaborn
export OPENAI_API_KEY=sk-...
jupyter notebook agentic_fe_loop.ipynb
```

---

## Configuration

All tunables are in Cell 1:

```python
OPENAI_API_KEY    = 'sk-...'      # your key
LLM_MODEL         = 'gpt-4o'      # or 'gpt-4o-mini' for cheaper runs
SAMPLE_SIZE       = 2000           # rows of Criteo data
N_ITERATIONS      = 15             # evolutionary loop iterations
N_ISLANDS         = 3              # parallel populations
PROGRAMS_PER_ITER = 3              # features proposed per LLM call
CRITEO_PATH       = None           # set to CSV path, or None for synthetic
```

**Estimated API cost:**

| Model | 15 iterations | Notes |
|---|---|---|
| `gpt-4o-mini` | ~$0.05–0.10 | Good for experimenting |
| `gpt-4o` | ~$0.30–0.50 | Better feature quality |

---

## What the loop produces

### Accepted feature catalogue (Cell 10)
Every accepted feature printed with code, reasoning, AUC gain, iteration, and operator.

### AUC progress plot (Cell 9)
AUC over iterations with baseline marked and accepted features highlighted.

### Operator analysis (Cell 11)
Which of fresh / mutation / crossover was most productive at different stages.

### Feature correlation & redundancy (Cells 13–14)
Point-biserial correlation with click label + inter-feature correlation heatmap.

### `discovered_features.py` (Cell 16)
Auto-exported standalone module — all accepted features as clean Python functions plus a master `apply_all_features(df)` function. Drop into any project using the same schema.

```python
from discovered_features import apply_all_features

df_enriched = apply_all_features(df_raw)
```

---

## Features discovered — example output

Two real features found in a 15-iteration run and what they needed before going to production:

**`feat_device_user_interaction`** (+0.00313 AUC)
```python
# What the loop generated
device_freq = df['C15'].map(df['C15'].value_counts(normalize=True)).fillna(0)
return df['I4'].fillna(0) * device_freq
```
Frequency-weighted engagement: device type frequency × raw I4. Valid cross-feature signal. Production fix needed: `value_counts()` must run on the train set only — using test set frequencies is data leakage.

```python
# Production-safe version
def feat_device_user_interaction(df, freq_map=train_freq):
    device_freq = df['C15'].map(freq_map).fillna(0)
    return df['I4'].fillna(0) * device_freq
```

**`feat_saturation_i12_i13`** (+0.00313 AUC)
```python
# What the loop generated
return (df['I12'].fillna(0) + df['I13'].fillna(0)) / (df['I3'].fillna(0) + 1)
```
Rate normalisation: combined I12+I13 signal divided by an exposure proxy. The LLM labelled it "saturation" — wrong description, valid formula. Production fix needed: p99 clip to prevent ratio explosion when I3 ≈ 0.

```python
# Production-safe version
def feat_normalised_i12_i13_by_i3(df):
    raw = (df['I12'].fillna(0) + df['I13'].fillna(0)) / (df['I3'].fillna(0) + 1)
    return raw.clip(upper=raw.replace([float('inf'), float('-inf')], float('nan')).quantile(0.99)).fillna(0)
```

> **Key takeaway:** The loop is a fast hypothesis generator. The LLM's *reasoning* field cannot be trusted as documentation — the code and the explanation don't always match. Human review caught both production issues in under 5 minutes.

---

## Dataset schema

Criteo Display Advertising Challenge:

| Column | Type | Description |
|---|---|---|
| `label` | int | Click (1) or no click (0). ~26% positive rate |
| `I1`–`I13` | float | Numerical engagement metrics (counts, frequencies). Right-skewed, ~28% missing |
| `C1`–`C26` | str | Categorical user/ad/publisher attributes (hashed). ~15% missing |

If `CRITEO_PATH = None`, the notebook generates 2,000 synthetic rows matching this schema exactly (power-law category distributions, realistic missing rates, lognormal numerical distributions).

---

## Security

LLM-generated code runs in a restricted Python namespace:

- **Import blocklist:** `os`, `sys`, `subprocess`, `socket`, `requests`, `urllib`, `shutil`, `__import__`, `open`, `eval`, `exec`, `compile`, `globals`, `locals`, `getattr`, `__builtins__`, `breakpoint`
- **Allowed namespace:** only `pd`, `np`, and a copy of the dataframe
- **Output validation:** result must be a `pd.Series` of the correct length, < 90% NaN, non-constant, finite after inf-replacement

Invalid programs are logged and skipped — the loop continues without crashing.

---

## References

```bibtex
@article{abhyankar2025llmfe,
  title   = {LLM-FE: Automated Feature Engineering for Tabular Data with LLMs as Evolutionary Optimizers},
  author  = {Abhyankar, Nikhil and Shojaee, Parshin and Reddy, Chandan K.},
  journal = {arXiv preprint arXiv:2503.14434},
  year    = {2025}
}

@article{gorishniy2021revisiting,
  title   = {Revisiting Deep Learning Models for Tabular Data},
  author  = {Gorishniy, Yury and Rubachev, Ivan and Khrulkov, Valentin and Babenko, Artem},
  journal = {Advances in Neural Information Processing Systems},
  year    = {2021}
}
```

---

## Related work

- [LLM-FE official repo](https://github.com/nikhilsab/LLMFE) — original paper implementation
- [TabPFN v2](https://github.com/PriorLabs/TabPFN) — tabular foundation model; can replace GBM as the evaluator
- [OpenFE](https://github.com/IIIS-Li-Group/OpenFE) — classical automated FE baseline
- [Criteo dataset](https://www.kaggle.com/c/criteo-display-ad-challenge) — source data

---

## License

MIT
