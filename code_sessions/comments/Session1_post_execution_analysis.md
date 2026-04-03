# Session 1 Results – BERT2BERT Model Evaluation

## Execution Summary
- Notebook executed end-to-end successfully
- Total cells: 47  
  - Markdown: 32  
  - Code: 15  
- All 15 code cells produced outputs  
- All 3 figures rendered correctly  
- No non-ASCII issues detected  

## Implementation Notes
Three runtime issues were encountered and resolved:
1. Dataset path misconfiguration  
2. Generation config alignment issue  
3. Trainer state handling bug  

All fixes are documented in the error log.

---

## Model Performance

### Training Summary
- Training Time: **14.9 minutes**
- Total Steps: **2763**
- Final Training Loss: **3.1650**

### Validation Performance by Epoch

| Epoch | Train Loss | Val Loss | ROUGE-1 | ROUGE-L |
|------|-----------|----------|--------|--------|
| 1    | 3.31      | 3.12     | 27.78  | 21.88  |
| 2    | 2.74      | 2.79     | 33.01  | 25.66  |
| 3    | 2.25      | 2.72     | 34.86  | 27.29  |

---

## Test Set Results

- **ROUGE-1:** 35.01  
- **ROUGE-2:** 10.57  
- **ROUGE-L:** 27.45  

### Target Comparison
| Metric   | Result | Target | Status |
|----------|--------|--------|--------|
| ROUGE-1  | 35.01  | > 40   | ❌ Not Met |
| ROUGE-L  | 27.45  | > 35   | ❌ Not Met |

---

## Error Analysis

### Key Findings
- **Hallucination:** 10/10 samples  
- **Speaker Confusion:** 5/10 samples  

### Observed Failure Patterns
- Model generates **fluent but factually incorrect summaries**
- Repeated hallucinated content (e.g., *"going to the cinema"*) across unrelated inputs
- Weak grounding in source dialogue

### Root Cause
This behavior is expected for BERT2BERT due to:
- Randomly initialized **cross-attention layers**
- Model effectively learning **seq2seq from scratch**
- Limited dataset size (**~14K examples**)

Result:
> The decoder produces plausible language but fails to attend properly to the input.

---

## Interpretation

The results are **aligned with expectations** for a BERT2BERT architecture:
- Performance falls short of ROUGE targets
- Strong evidence of hallucination confirms architectural limitations
- Demonstrates why **purpose-built seq2seq models (BART, T5)** outperform naïve encoder-decoder setups

---

## Project Narrative Value

This outcome is actually **valuable for the overall project**:

- Establishes a **clear baseline**
- Provides **real, observable failure modes**
- Strengthens the justification for:
  - Using pretrained seq2seq architectures
  - Comparing against ChatGPT in Session 2

### Key Takeaway
> BERT2BERT produces *convincing but unreliable summaries*, making it an ideal contrast case for more advanced models.

---

## Next Step

Patch the 15 interpretation cells by replacing `[X.XX]` placeholders with the values and insights documented above.