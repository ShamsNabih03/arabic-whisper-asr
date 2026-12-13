# Arabic Dialect Speech Recognition — fine-tuning Whisper for MSA, Egyptian and Levantine

Phase 2 of the *Speech Recognition Systems* course project: an implementation of
**Özyilmaz, Coler & Valdenegro-Toro, “Overcoming data scarcity in multi-dialectal Arabic ASR via Whisper fine-tuning”, Interspeech 2025.**

**Team:** Nadine Mohamed · Shams Nabih · Samaa Osama · Noureldin Ahmed

| | Link |
|---|---|
| Live demo (Hugging Face Space) | https://huggingface.co/spaces/ShamsNabih/arabic-dialect-asr |
| Trained models (Hugging Face Hub) | [MSA](https://huggingface.co/ShamsNabih/whisper-small-arabic-msa) · [MSA→Egyptian](https://huggingface.co/ShamsNabih/whisper-small-arabic-msa-to-egyptian) · [MSA→Levantine](https://huggingface.co/ShamsNabih/whisper-small-arabic-msa-to-levantine) · [MSA→Pooled](https://huggingface.co/ShamsNabih/whisper-small-arabic-msa-to-pooled) |
| Demo video | [`media/demo-video.mp4`](media/demo-video.mp4) |

## What we built

* **Model:** OpenAI `whisper-small` (244M parameters), full fine-tuning — the paper's architecture.
* **Data:** the paper authors' own splits (`otozz/...` on Hugging Face): Common Voice 16.1 for MSA and MASC for
  Egyptian and Levantine — **94.4 hours** of speech.
* **Four models**, as in the paper's design: MSA first, then Egyptian, Levantine and a pooled Egyptian+Levantine model,
  each starting from the MSA model.
* **Training recipe from the paper:** AdamW (β 0.9/0.99), learning rate 1e-5 with 500 warm-up steps, batch 8,
  ≤ 6,000 steps, validation every 250 steps, early stopping after 3 checks, best checkpoint kept.
* **Our additions:** SpecAugment, Arabic orthographic normalization at scoring time (raw and normalized WER reported),
  a content-based train/validation split, fixed beam search, n-gram LM rescoring, full error analysis and a Gradio demo.

## Results (full test sets, 18,473 clips, greedy decoding, WER % raw)

| Model ↓ / test set → | MSA | Egyptian | Levantine |
|---|---|---|---|
| whisper-small, no fine-tuning | 61.85 | 102.17 | 113.86 |
| MSA | **46.30** | 95.15 | 94.05 |
| MSA → Egyptian | 58.85 | **68.54** | 84.19 |
| MSA → Levantine | 57.87 | 81.35 | **70.79** |
| MSA → Pooled (Egy+Lev) | 55.16 | 70.22 | 73.00 |

* **Reproduction:** MSA model 46.30 % vs **45.93 %** in the paper; zero-shot 61.85 % vs ≈ 62 %.
* Fine-tuning cuts dialect WER by about a third; hallucinated insertions fall from 29–44 % to 8–10 %.
* Dialect fine-tuning makes the model forget some MSA (46.3 → ~58 %), as the paper reports.
* The pooled model is only 1.7–2.2 points behind the dialect-specific models.
* Normalization lowers MSA WER to **22.1 %**: much of the raw error is spelling variation.
* Beam search (5 beams) is best **without length normalization** (MSA 47.3, Egyptian 63.4, Levantine 68.2 on subsets);
  word n-gram LM rescoring gave no further gain.

All numbers are in [`results/`](results/); the heatmap is `results/figures/wer_matrix.png`.

## Repository layout

```
notebooks/
  01_training.ipynb       Steps 1-5: setup, data, preprocessing, zero-shot baseline, training
  02_evaluation.ipynb     Steps 6-7: decoding (greedy / beam / LM) and evaluation, error analysis
  03_lm_rescoring.ipynb   Step 6.3 v2: 10-best + 4-gram Kneser-Ney LM rescoring
  04_demo.ipynb           Step 8: Gradio demo, upload of the models to the Hugging Face Hub
app/                      The Hugging Face Space (app.py, requirements.txt, packages.txt)
results/                  CSV results and figures
media/demo-video.mp4      Recorded demo
```

Every code cell in the notebooks has a markdown cell above it that explains what it does, why, its result,
and which Phase 2 requirement it covers; the first cell of notebook 01 maps every requirement to its cells.

## How to run

**Notebooks (Kaggle):** import a notebook, set *Accelerator → GPU T4* and *Internet → On*, then *Save & Run All*.
Notebook 01 downloads the data (~18 GB) and trains the four models (~8 h on one T4).
Notebooks 02–04 need the output of notebook 01 as an input (*Add Input*).

**Demo locally:**

```bash
cd app
pip install -r requirements.txt gradio      # plus ffmpeg for m4a / opus recordings
HF_USER=ShamsNabih python app.py
```

The app downloads the four models from the Hugging Face Hub and runs on a GPU or CPU.

## Limitations

One seed per experiment (the paper used three); two of the paper's five dialects; utterance-level splits from the
paper's data, so speaker overlap inside MASC cannot be excluded; no gender or age analysis (no reliable labels).

## References

1. Ö. T. Özyilmaz, M. Coler, M. Valdenegro-Toro, “Overcoming data scarcity in multi-dialectal Arabic ASR via Whisper fine-tuning,” *Interspeech*, 2025.
2. A. Radford et al., “Robust speech recognition via large-scale weak supervision,” *ICML*, 2023.
3. M. Al-Fetyani et al., “MASC: Massive Arabic Speech Corpus,” *IEEE SLT*, 2023.
4. R. Ardila et al., “Common Voice: A massively-multilingual speech corpus,” *LREC*, 2020.
5. D. S. Park et al., “SpecAugment: A simple data augmentation method for automatic speech recognition,” *Interspeech*, 2019.
