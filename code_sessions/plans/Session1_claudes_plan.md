# Plan: Implement Session 1 Notebook (DS_Capstone_Summarization.ipynb)

## Context

The capstone project needs a Jupyter notebook implementing dialogue summarization using a BERT encoder-decoder model on the SAMSum dataset. The notebook (`DS_Capstone_Summarization.ipynb`) currently exists as an empty shell (0 cells, kernel metadata only). Session 1 covers everything through BERT evaluation; Session 2 (future) adds the ChatGPT approach.

The Session 1 prompt provides exact code for ~60% of cells and describes requirements for the rest. Several prompt code snippets need fixes for the installed environment (transformers 5.5.0, PyTorch 2.12.0, RTX 5090 Laptop GPU with 25.7 GB VRAM).

## Bugs to Fix in Prompt Code

1. **`total_mem` -> `total_memory`** (Cell 1): PyTorch attribute is `total_memory`, not `total_mem`
2. **`evaluation_strategy` -> `eval_strategy`** (Cell 28): Renamed in transformers 5.5.0
3. **`tokenizer=` -> `processing_class=`** (Cell 28): Deprecated in Seq2SeqTrainer; use `processing_class=tokenizer`

## Implementation Approach

Build a Python builder script (`_build_notebook.py`) that constructs all cells as a list of dicts and writes valid notebook JSON. This avoids shell quoting issues with multiline code strings. Delete the script after use.

Key design decisions:
- **Batch size 16** (prompt value) -- fits RTX 5090 with fp16; add comment for T4 users to reduce
- **Interpretation cells**: Write with structural scaffolding and `[X.XX]` placeholders -- user fills in after running
- **Fallback code**: Include as commented-out block in the model architecture cell, not as runtime conditional
- **`ensure_ascii=True`** in json.dump to guarantee ASCII-only output

## Cell Manifest (47 cells total: 20 code, 27 markdown)

### Title & Setup
| # | Type | Section | Source |
|---|------|---------|--------|
| 0 | md | Title, overview, CRISP-DM methodology | Exact from prompt |
| 1 | code | Imports, COLORS dict, GPU detection, makedirs | Exact (fix `total_memory`) |

### Phase 1: Data Understanding
| # | Type | Section | Source |
|---|------|---------|--------|
| 2 | md | Phase 1 header | Write |
| 3 | md | 1.1 header | Write |
| 4 | code | Load SAMSum, print structure, show example | Exact from prompt |
| 5 | md | 1.1 interpretation | Template |
| 6 | md | 1.2 header | Write |
| 7 | code | profile_dialogue(), compute stats, describe() | Exact from prompt |
| 8 | md | 1.2 interpretation | Template |
| 9 | md | 1.3 header | Write |
| 10 | code | 2x3 subplot distributions, save dataset_distributions.png | **Write from scratch** |
| 11 | md | 1.3 interpretation | Template |
| 12 | md | 1.4 header | Write |
| 13 | code | 3 sample dialogues (short/medium/long) | **Write from scratch** |
| 14 | md | 1.4 interpretation | Template |

### Phase 2: Data Preparation
| # | Type | Section | Source |
|---|------|---------|--------|
| 15 | md | Phase 2 header | Write |
| 16 | md | 2.1 header + explanation | Write |
| 17 | code | BERT tokenizer, token length stats | Exact from prompt |
| 18 | code | Token length distribution viz, save token_distributions.png | **Write from scratch** |
| 19 | md | 2.1 interpretation | Template |
| 20 | md | 2.2 header | Write |
| 21 | code | preprocess_function, dataset.map() | Exact from prompt |
| 22 | md | 2.2 interpretation | Template |

### Phase 3: Modeling
| # | Type | Section | Source |
|---|------|---------|--------|
| 23 | md | Phase 3 header | Write |
| 24 | md | 3.1 header + architecture explanation | Write |
| 25 | code | EncoderDecoderModel init, config, to(device) + commented fallback | Exact (+ fallback block) |
| 26 | md | 3.1 interpretation | Template |
| 27 | md | 3.2 header | Write |
| 28 | code | TrainingArgs, compute_metrics, Trainer | Exact (fix `eval_strategy`, `processing_class`) |
| 29 | md | 3.2 interpretation | Template |
| 30 | md | 3.3 header | Write |
| 31 | code | trainer.train(), save model | Exact from prompt |
| 32 | md | 3.3 interpretation | Template |
| 33 | md | 3.4 header | Write |
| 34 | code | Training history plot (loss + ROUGE-L), save training_history.png | **Write from scratch** |
| 35 | md | 3.4 interpretation | Template |

### Phase 4: Evaluation
| # | Type | Section | Source |
|---|------|---------|--------|
| 36 | md | Phase 4 header | Write |
| 37 | md | 4.1 header | Write |
| 38 | code | trainer.evaluate() on test set | Exact from prompt |
| 39 | md | 4.1 interpretation | Template |
| 40 | md | 4.2 header | Write |
| 41 | code | Generate 10 sample summaries, per-example ROUGE | Exact from prompt |
| 42 | md | 4.2 interpretation | Template |
| 43 | md | 4.3 header | Write |
| 44 | code | Error analysis -- categorize 10 samples | **Write from scratch** |
| 45 | md | 4.3 interpretation | Template |
| 46 | md | 4.4 BERT Model Summary checkpoint | Template with structure from prompt |

## Cells to Write from Scratch (5 code cells)

### Cell 10: Distribution Visualizations
- `fig, axes = plt.subplots(2, 3, figsize=(16, 10))`
- Histograms for dial_words, summ_words, n_utterances, compression
- Bar chart for n_speakers
- Scatter for dial_words vs summ_words
- Use COLORS dict, save to `./figures/dataset_distributions.png`

### Cell 13: Sample Dialogues
- Filter train_prof for short (<50 words), medium (100-200), long (>300)
- Print each with dialogue, summary, and profile stats

### Cell 18: Token Distribution Visualization
- `fig, axes = plt.subplots(1, 2, figsize=(14, 5))`
- Left: dial_tokens histogram with vertical lines at 512 and 95th percentile
- Right: summ_tokens histogram with vertical line at 128
- Save to `./figures/token_distributions.png`

### Cell 34: Training History
- Extract loss and eval metrics from `trainer.state.log_history`
- Left panel: training loss over steps
- Right panel: validation ROUGE-L over epochs
- Save to `./figures/training_history.png`

### Cell 44: Error Analysis
- Analyze `sample_results` from cell 41
- Heuristic classification: hallucination (novel entities), omission (low recall), redundancy (repeated ngrams), speaker confusion (misattributed names)
- Print summary table of error counts

## Execution Steps

1. **Write `_build_notebook.py`** -- Python script that constructs all 47 cells and writes notebook JSON
2. **Run the builder** -- `.venv/Scripts/python _build_notebook.py`
3. **Validate** -- Check JSON validity, cell count, ASCII-only, kernel metadata preserved
4. **Delete builder** -- `rm _build_notebook.py`
5. **Spot-check** -- Read a few cells from the notebook to verify content

## Verification

```bash
# JSON valid
python -c "import json; json.load(open('DS_Capstone_Summarization.ipynb'))"

# Cell count = 47
python -c "import json; nb=json.load(open('DS_Capstone_Summarization.ipynb')); print(len(nb['cells']))"

# ASCII only
python -c "d=open('DS_Capstone_Summarization.ipynb').read(); print(f'Non-ASCII: {sum(1 for c in d if ord(c)>127)}')"

# Kernel preserved
python -c "import json; nb=json.load(open('DS_Capstone_Summarization.ipynb')); print(nb['metadata']['kernelspec'])"
```

Then open in VS Code / Jupyter and visually inspect structure before running.

## Risk Notes

- **BERT2BERT quality**: Cross-attention is randomly initialized; may underperform. Commented fallback to t5-small included in cell 25.
- **Interpretation placeholders**: Must be filled in after running. Session 2 prompt or a follow-up session can handle this.
- **Training time**: ~15-30 min on RTX 5090 at batch_size=16, fp16, 3 epochs.
