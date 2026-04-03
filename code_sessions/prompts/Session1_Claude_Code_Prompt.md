# Session 1: Data Exploration, Preprocessing, and BERT Encoder-Decoder

Single session. Builds the notebook from scratch through the BERT model evaluation. Session 2 will add the ChatGPT approach and final comparison.

```
You are creating a Jupyter notebook for a dialogue summarization capstone project. The notebook is `DS_Capstone_Summarization.ipynb`. Create it from scratch.

Read CLAUDE.md before starting -- it has dataset details, technical decisions, and gotchas.

CRITICAL CONVENTIONS:
- Every code cell that produces a visualization MUST be followed by a dedicated markdown interpretation cell (2-4 sentences) that references ACTUAL results with specific numbers
- ASCII only -- no em dashes, curly quotes, or special Unicode. Use -- for dashes, straight quotes.
- Interpretation cells must describe what DID happen (past tense, with numbers), not what "should" or "is expected to" happen. Write interpretations AFTER examining the code output.
- Use clear section headers following CRISP-DM methodology
- Save all figures to ./figures/
- The notebook must be runnable end-to-end (Restart & Run All)

ENVIRONMENT SETUP:
- This notebook should work in Google Colab (free T4 GPU) or local with GPU
- Include a pip install cell at the top for all dependencies
- Include GPU detection and fallback messaging

---

Create the following sections:

## Title and Setup

Cell 0 (markdown):
```markdown
# Dialogue Summarization for Acme Communications

**Automated Group Chat Summarization Using Transformer Models**

This notebook implements two approaches to dialogue summarization:
1. **Encoder-Decoder (BERT-based):** Fine-tuned transformer model for on-device deployment
2. **Auto-Regressive (ChatGPT):** API-based approach for cloud deployment (Session 2)

**Dataset:** SAMSum Corpus -- 16,369 messenger-like conversations with human-written summaries
**Evaluation:** ROUGE-1, ROUGE-2, ROUGE-L
**Business Context:** Acme Communications wants to reduce information overload in group chats by auto-generating conversation summaries

**Methodology:** CRISP-DM (Cross-Industry Standard Process for Data Mining)
```

Cell 1 (code): Environment setup
```python
# Install dependencies (uncomment if running in Colab)
# !pip install transformers datasets evaluate rouge-score torch accelerate sentencepiece -q

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

COLORS = {
    'primary': '#1B2A4A', 'steel': '#4A7FB5', 'teal': '#2AA198',
    'orange': '#E67E22', 'red': '#E74C3C', 'green': '#2ECC71', 'gold': '#D4A017'
}

os.makedirs('./figures', exist_ok=True)
os.makedirs('./models', exist_ok=True)

# GPU detection
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'PyTorch version: {torch.__version__}')
print(f'Device: {device}')
if device.type == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
else:
    print('WARNING: No GPU detected. Training will be very slow.')
    print('Recommend using Google Colab with T4 GPU runtime.')

print('Environment ready.')
```

---

## Phase 1: Data Understanding (CRISP-DM)

### 1.1 Load SAMSum Dataset

Markdown header, then code cell:
```python
from datasets import load_dataset

dataset = load_dataset("samsum")

print("SAMSum Dataset Structure:")
print(f"  Train:      {len(dataset['train']):,} dialogues")
print(f"  Validation: {len(dataset['validation']):,} dialogues")
print(f"  Test:       {len(dataset['test']):,} dialogues")
print(f"  Total:      {sum(len(dataset[s]) for s in dataset):,} dialogues")
print(f"\nFeatures: {dataset['train'].features}")
print(f"\nExample dialogue:")
print(dataset['train'][0]['dialogue'][:300])
print(f"\nReference summary:")
print(dataset['train'][0]['summary'])
```

Markdown interpretation cell.

### 1.2 Dataset Profiling

Code cell that:
- Computes dialogue lengths (word count and character count)
- Computes summary lengths
- Computes number of speakers per dialogue (count unique "Name:" patterns)
- Computes number of utterances per dialogue (count newlines + 1)
- Computes compression ratio (summary length / dialogue length)
- Stores all in a DataFrame for analysis

```python
import re

def profile_dialogue(example):
    dialogue = example['dialogue']
    summary = example['summary']
    
    # Lengths
    dial_words = len(dialogue.split())
    dial_chars = len(dialogue)
    summ_words = len(summary.split())
    summ_chars = len(summary)
    
    # Speakers
    speakers = set(re.findall(r'^(\w+):', dialogue, re.MULTILINE))
    
    # Utterances
    utterances = len(dialogue.strip().split('\n'))
    
    # Compression ratio
    compression = summ_words / max(dial_words, 1)
    
    return {
        'dial_words': dial_words, 'dial_chars': dial_chars,
        'summ_words': summ_words, 'summ_chars': summ_chars,
        'n_speakers': len(speakers), 'n_utterances': utterances,
        'compression': compression,
    }

# Profile all splits
profiles = {}
for split in ['train', 'validation', 'test']:
    rows = [profile_dialogue(ex) for ex in dataset[split]]
    profiles[split] = pd.DataFrame(rows)

train_prof = profiles['train']

print("TRAINING SET PROFILE")
print("=" * 50)
print(train_prof.describe().round(2).to_string())
```

Markdown interpretation cell with actual statistics.

### 1.3 Distribution Visualizations

Code cell that creates a 2x3 subplot figure (figsize 16x10):
- Dialogue word count distribution (histogram)
- Summary word count distribution (histogram)
- Number of speakers distribution (bar chart)
- Number of utterances distribution (histogram)
- Compression ratio distribution (histogram)
- Dialogue length vs summary length scatter plot

Use COLORS dict. Save to ./figures/dataset_distributions.png

Markdown interpretation cell.

### 1.4 Sample Dialogues

Code cell that displays 3 example dialogues with their summaries:
- One short dialogue (< 50 words)
- One medium dialogue (100-200 words)
- One long dialogue (> 300 words)

Print each with clear formatting showing dialogue, summary, and profile stats.

Markdown interpretation cell discussing the range of complexity.

---

## Phase 2: Data Preparation (CRISP-DM)

### 2.1 Tokenization and Preprocessing

Markdown explaining the preprocessing approach, then code:

```python
from transformers import AutoTokenizer

# Use a tokenizer appropriate for the encoder-decoder model
# We'll use BERT tokenizer for the encoder side
MODEL_NAME = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Add decoder-specific tokens if needed
# For EncoderDecoderModel with BERT decoder, we need to configure special tokens
print(f"Tokenizer: {MODEL_NAME}")
print(f"Vocab size: {tokenizer.vocab_size:,}")
print(f"Max length: {tokenizer.model_max_length}")

# Analyze tokenized lengths to set appropriate max lengths
dial_tokens = [len(tokenizer.encode(ex['dialogue'], truncation=False)) for ex in dataset['train']]
summ_tokens = [len(tokenizer.encode(ex['summary'], truncation=False)) for ex in dataset['train']]

print(f"\nDialogue token lengths:")
print(f"  Mean: {np.mean(dial_tokens):.0f}, Median: {np.median(dial_tokens):.0f}")
print(f"  95th percentile: {np.percentile(dial_tokens, 95):.0f}")
print(f"  99th percentile: {np.percentile(dial_tokens, 99):.0f}")
print(f"  Max: {max(dial_tokens)}")
print(f"  % exceeding 512: {100*sum(1 for t in dial_tokens if t > 512)/len(dial_tokens):.1f}%")

print(f"\nSummary token lengths:")
print(f"  Mean: {np.mean(summ_tokens):.0f}, Median: {np.median(summ_tokens):.0f}")
print(f"  95th percentile: {np.percentile(summ_tokens, 95):.0f}")
print(f"  Max: {max(summ_tokens)}")
```

Create a visualization showing token length distributions. Save to ./figures/token_distributions.png

Markdown interpretation cell explaining the max length decisions.

### 2.2 Create Tokenized Dataset

```python
MAX_INPUT_LENGTH = 512   # BERT's max (covers 95%+ of dialogues)
MAX_TARGET_LENGTH = 128  # Covers virtually all summaries

def preprocess_function(examples):
    """Tokenize dialogues and summaries for the encoder-decoder model."""
    inputs = examples['dialogue']
    targets = examples['summary']
    
    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding='max_length',
    )
    
    # Tokenize targets
    labels = tokenizer(
        targets,
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding='max_length',
    )
    
    # Replace padding token id in labels with -100 so they're ignored in loss
    labels_ids = labels['input_ids']
    labels_ids = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in labels_ids
    ]
    
    model_inputs['labels'] = labels_ids
    return model_inputs

# Apply tokenization
tokenized_datasets = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset['train'].column_names,
    desc="Tokenizing"
)

print(f"Tokenized dataset:")
for split in tokenized_datasets:
    print(f"  {split}: {len(tokenized_datasets[split]):,} examples")
print(f"  Features: {list(tokenized_datasets['train'].features.keys())}")
```

Markdown interpretation cell.

---

## Phase 3: Modeling -- BERT Encoder-Decoder (CRISP-DM)

### 3.1 Model Architecture

Markdown cell explaining the encoder-decoder architecture choice, then code:

```python
from transformers import EncoderDecoderModel, BertConfig

# Initialize BERT encoder-decoder model
# Both encoder and decoder start from pre-trained BERT weights
model = EncoderDecoderModel.from_encoder_decoder_pretrained(
    MODEL_NAME, MODEL_NAME
)

# Configure the model for generation
model.config.decoder_start_token_id = tokenizer.cls_token_id
model.config.eos_token_id = tokenizer.sep_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size

# Generation parameters
model.config.max_length = MAX_TARGET_LENGTH
model.config.min_length = 10
model.config.no_repeat_ngram_size = 3
model.config.early_stopping = True
model.config.length_penalty = 2.0
model.config.num_beams = 4

model = model.to(device)

# Model summary
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: EncoderDecoderModel (BERT encoder + BERT decoder)")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Device: {device}")
```

IMPORTANT: If EncoderDecoderModel from BERT produces very poor results after training (ROUGE-1 < 0.20 after 2 epochs), add a fallback note and pivot to using a pre-trained seq2seq model. A good fallback is:
```python
# Fallback: Use a pre-trained summarization model as the encoder-decoder
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
MODEL_NAME = "t5-small"  # or "facebook/bart-base"
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
```
This is still an encoder-decoder architecture and satisfies the assignment. Document the pivot decision in a markdown cell.

Markdown interpretation cell about the architecture.

### 3.2 Training Configuration

```python
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq
import evaluate

# Load ROUGE metric
rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    """Compute ROUGE scores for evaluation."""
    predictions, labels = eval_pred
    
    # Decode predictions
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
    # Replace -100 in labels with pad token for decoding
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Compute ROUGE
    result = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True
    )
    
    return {k: round(v * 100, 2) for k, v in result.items()}

# Training arguments
# Adjust batch_size based on available GPU memory
# T4 (16GB): batch_size=4, gradient_accumulation=4 -> effective batch=16
# If OOM, reduce batch_size to 2 and increase gradient_accumulation
training_args = Seq2SeqTrainingArguments(
    output_dir="./models/bert2bert",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    gradient_accumulation_steps=1,
    num_train_epochs=3,
    weight_decay=0.01,
    warmup_steps=500,
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LENGTH,
    fp16=torch.cuda.is_available(),  # Mixed precision if GPU available
    logging_steps=100,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    greater_is_better=True,
    report_to="none",  # Disable wandb/tensorboard
)

# Data collator
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# Trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("Training configuration:")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Batch size: {training_args.per_device_train_batch_size}")
print(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  FP16: {training_args.fp16}")
print(f"  Best model metric: {training_args.metric_for_best_model}")
```

Markdown interpretation cell.

### 3.3 Training

Code cell:
```python
# Train the model
print("Starting BERT encoder-decoder training...")
print("This may take 30-90 minutes depending on GPU.")
print("=" * 50)

train_result = trainer.train()

# Print training summary
print("\n" + "=" * 50)
print("TRAINING COMPLETE")
print("=" * 50)
print(f"  Total steps: {train_result.global_step}")
print(f"  Training loss: {train_result.training_loss:.4f}")
print(f"  Training time: {train_result.metrics.get('train_runtime', 0)/60:.1f} minutes")

# Save the best model
trainer.save_model("./models/bert2bert_best")
tokenizer.save_pretrained("./models/bert2bert_best")
print(f"  Best model saved to ./models/bert2bert_best")
```

Markdown interpretation cell with actual training stats.

### 3.4 Training History Visualization

Code cell that:
- Extracts training loss and validation metrics from trainer.state.log_history
- Plots training loss curve over steps (left panel)
- Plots validation ROUGE-L over epochs (right panel)
- figsize 14x5, save to ./figures/training_history.png

Markdown interpretation cell.

---

## Phase 4: Evaluation -- BERT Encoder-Decoder (CRISP-DM)

### 4.1 Test Set Evaluation

```python
# Evaluate on test set
print("Evaluating on test set...")
test_results = trainer.evaluate(tokenized_datasets["test"])

print("\nBERT ENCODER-DECODER -- TEST SET RESULTS")
print("=" * 50)
for key, value in sorted(test_results.items()):
    if 'rouge' in key.lower():
        print(f"  {key}: {value:.2f}")
    elif 'loss' in key.lower():
        print(f"  {key}: {value:.4f}")
```

Markdown interpretation cell comparing to targets (ROUGE-1 > 40, ROUGE-L > 35).

### 4.2 Generate Sample Summaries

Code cell that:
- Selects 10 diverse test examples (mix of short/medium/long dialogues)
- Generates summaries using the trained model (with beam search)
- Prints each dialogue, reference summary, and generated summary side by side
- Computes per-example ROUGE scores

```python
# Generate summaries for sample test dialogues
n_samples = 10
sample_indices = np.linspace(0, len(dataset['test'])-1, n_samples, dtype=int)

print("SAMPLE SUMMARIES -- BERT ENCODER-DECODER")
print("=" * 70)

sample_results = []
for idx in sample_indices:
    example = dataset['test'][int(idx)]
    
    # Tokenize input
    inputs = tokenizer(
        example['dialogue'],
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        return_tensors="pt"
    ).to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=MAX_TARGET_LENGTH,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=2.0,
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    reference = example['summary']
    
    # Per-example ROUGE
    scores = rouge.compute(
        predictions=[generated],
        references=[reference],
        use_stemmer=True
    )
    
    sample_results.append({
        'idx': int(idx),
        'dialogue_words': len(example['dialogue'].split()),
        'reference': reference,
        'generated': generated,
        'rouge1': scores['rouge1'],
        'rouge2': scores['rouge2'],
        'rougeL': scores['rougeL'],
    })
    
    print(f"\n--- Example {int(idx)} ({len(example['dialogue'].split())} words) ---")
    print(f"DIALOGUE: {example['dialogue'][:200]}...")
    print(f"REFERENCE: {reference}")
    print(f"GENERATED: {generated}")
    print(f"ROUGE-1: {scores['rouge1']:.3f}  ROUGE-2: {scores['rouge2']:.3f}  ROUGE-L: {scores['rougeL']:.3f}")

# Summary statistics
sample_df = pd.DataFrame(sample_results)
print(f"\n{'='*70}")
print(f"Sample mean ROUGE-1: {sample_df['rouge1'].mean():.3f}")
print(f"Sample mean ROUGE-2: {sample_df['rouge2'].mean():.3f}")
print(f"Sample mean ROUGE-L: {sample_df['rougeL'].mean():.3f}")
```

Markdown interpretation cell discussing quality patterns.

### 4.3 Error Analysis

Code cell that:
- Categorizes the 10 sample outputs into error types:
  - Hallucination: generated summary contains facts not in the dialogue
  - Omission: generated summary misses key information from the dialogue
  - Speaker confusion: generated summary attributes actions to wrong speakers
  - Redundancy: generated summary repeats information
  - Good: summary is accurate and concise
- Prints a summary table of error categories

Markdown interpretation cell discussing patterns in errors.

### 4.4 BERT Model Summary

Markdown checkpoint cell:
```markdown
### BERT Encoder-Decoder Summary

**Architecture:** [model details from actual run]
**Test-Set ROUGE Scores:**
- ROUGE-1: X.XX (target: > 40)
- ROUGE-2: X.XX (target: > 18)
- ROUGE-L: X.XX (target: > 35)
- Target met: [YES/NO]

**Training Time:** X minutes on [GPU type]
**Key Observations:**
- [Fill based on actual results]
- [Fill based on actual results]

**Next: Session 2 adds the ChatGPT auto-regressive approach for comparison.**
```

Fill in with ACTUAL results from the training and evaluation outputs.

---

IMPORTANT NOTES:
- If using Google Colab, the notebook should detect the GPU automatically
- If EncoderDecoderModel produces ROUGE-1 < 0.15 after training, ADD A MARKDOWN CELL explaining the poor performance, then implement the fallback using t5-small or facebook/bart-base. Retrain with the same pipeline. Document the pivot.
- The tokenization approach differs between BERT-based and T5/BART models -- if you pivot, update the preprocess_function accordingly (T5 needs "summarize: " prefix, BART uses its own tokenizer)
- Print wall-clock times for training steps
- All interpretation cells must cite actual numbers from outputs
- The notebook must run end-to-end with Restart & Run All

When done, verify the notebook is valid JSON:
python3 -c "import json; json.load(open('DS_Capstone_Summarization.ipynb'))"
```
