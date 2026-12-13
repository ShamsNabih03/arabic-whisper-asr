"""Arabic ASR demo - fine-tuned whisper-small for MSA, Egyptian and Levantine Arabic.

Runs unchanged in two places:
  * Kaggle notebook  -> loads the models from the notebook input, launches with a public share link
  * Hugging Face Space -> loads the models from the Hugging Face Hub
"""
import glob, os, subprocess, time
import numpy as np, pandas as pd, torch, librosa, gradio as gr
from transformers import WhisperProcessor, WhisperForConditionalGeneration

try:                                    # Hugging Face ZeroGPU: a GPU is attached only while @GPU functions run
    import spaces
    GPU = spaces.GPU(duration=60)
except ImportError:                     # Kaggle / local: no-op decorator
    GPU = lambda f: f

SR = 16_000
HF_USER = os.environ.get("HF_USER", "YOUR_HF_USERNAME")      # <- change to your Hugging Face username

LABELS = {                                  # dropdown label -> model key
    "MSA (fine-tuned)":       "msa",
    "Egyptian (fine-tuned)":  "msa_to_egyptian",
    "Levantine (fine-tuned)": "msa_to_levantine",
    "Pooled Egy+Lev (fine-tuned)": "msa_to_pooled",
    "whisper-small (no fine-tuning)": "whisper-small",
}

def model_sources():
    """Kaggle: local model folders from the training notebook. Elsewhere: Hugging Face Hub repos."""
    local = {os.path.basename(os.path.dirname(p)): os.path.dirname(p)
             for p in glob.glob("/kaggle/input/**/models/*/model.safetensors", recursive=True)}
    src = {"whisper-small": "openai/whisper-small"}
    for key in ("msa", "msa_to_egyptian", "msa_to_levantine", "msa_to_pooled"):
        src[key] = local.get(key, f"{HF_USER}/whisper-small-arabic-{key.replace('_', '-')}")
    return src

SOURCES = model_sources()
IN_KAGGLE = os.path.exists("/kaggle")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
if DEVICE == "cpu":
    torch.set_num_threads(os.cpu_count() or 2)
processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="arabic", task="transcribe")
_cache = {}

def get_model(key):
    """Load a model the first time it is chosen, then keep it in memory."""
    if key not in _cache:
        m = WhisperForConditionalGeneration.from_pretrained(SOURCES[key], dtype=DTYPE).to(DEVICE).eval()
        m.generation_config.language, m.generation_config.task = "arabic", "transcribe"
        m.generation_config.forced_decoder_ids = None
        m.config.use_cache = m.generation_config.use_cache = True
        _cache[key] = m
    return _cache[key]

# Best settings from our evaluation (Cell 6.2b): no length normalization + no repeated 3-grams
DECODING = {"Beam search (5 beams) - most accurate": dict(num_beams=5, length_penalty=0.0, no_repeat_ngram_size=3),
            "Greedy - fastest":                       dict(num_beams=1, no_repeat_ngram_size=3)}

def decode(path):
    """Any audio file -> 16 kHz mono float32. soundfile/librosa cannot read m4a, aac, opus or webm
    (phone and browser recordings), so those are decoded with ffmpeg (installed via packages.txt)."""
    try:
        wav, _ = librosa.load(path, sr=SR, mono=True)
        return wav
    except Exception:
        out = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
                              "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
        if out.returncode != 0 or not out.stdout:
            raise gr.Error("Could not read this audio file. Please upload WAV, MP3, M4A or OGG, or record again.")
        return np.frombuffer(out.stdout, dtype=np.float32).copy()

def load_audio(path):
    wav = decode(path)
    wav, _ = librosa.effects.trim(wav, top_db=30)                # remove leading/trailing silence
    return wav

def features(chunk):
    x = processor.feature_extractor(chunk, sampling_rate=SR, return_tensors="pt").input_features
    return x.to(DEVICE, DTYPE)

@torch.no_grad()
def alternatives(model, x, n=5):
    """n-best list for one 30 s chunk, scored by total log-probability (one teacher-forced pass)."""
    eos = processor.tokenizer.eos_token_id
    k = 3 * n                                   # several beams spell the same words -> generate more, keep n distinct
    seqs = model.generate(x, language="ar", task="transcribe", num_beams=k, num_return_sequences=k,
                          length_penalty=0.0, no_repeat_ngram_size=3, max_new_tokens=225)
    logits = model(input_features=x.repeat(k, 1, 1), decoder_input_ids=seqs[:, :-1]).logits.float()
    lp = torch.log_softmax(logits, -1).gather(-1, seqs[:, 1:, None]).squeeze(-1)
    is_eos = (seqs[:, 1:] == eos).int()
    score = (lp * ((is_eos.cumsum(1) - is_eos) == 0)).sum(1).cpu().numpy()
    texts = [t.strip() for t in processor.batch_decode(seqs, skip_special_tokens=True)]
    seen, rows = set(), []
    for t, s in sorted(zip(texts, score), key=lambda ts: -ts[1]):
        if t not in seen:
            seen.add(t); rows.append({"rank": len(rows) + 1, "hypothesis": t, "log-prob": round(float(s), 2)})
    return pd.DataFrame(rows[:n])

@GPU
@torch.no_grad()
def run(audio_path, model_label, decoding_label, show_alts):
    empty = pd.DataFrame(columns=["rank", "hypothesis", "log-prob"])
    if audio_path is None:
        return "", empty, "Upload a file or record from the microphone first."
    t0 = time.time()
    wav = load_audio(audio_path)
    if len(wav) < SR // 4:
        return "", empty, "The audio is almost silent - please try again."
    model = get_model(LABELS[model_label])
    chunks = [wav[i:i + 30 * SR] for i in range(0, len(wav), 30 * SR)]
    texts = []
    for c in chunks:
        ids = model.generate(features(c), language="ar", task="transcribe", max_new_tokens=225,
                             **DECODING[decoding_label])
        texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
    alts = empty
    if show_alts:
        alts = alternatives(model, features(chunks[0]))
    note = (f"{len(wav) / SR:.1f} s of audio · {time.time() - t0:.1f} s on {DEVICE.upper()} · model: {model_label}")
    if show_alts and len(chunks) > 1:
        note += " · alternatives are shown for the first 30 s only"
    return " ".join(texts), alts, note

with gr.Blocks(title="Arabic Dialect ASR") as demo:
    gr.Markdown("# Arabic speech recognition: MSA, Egyptian, Levantine\n"
                "whisper-small fine-tuned following Özyilmaz et al. (Interspeech 2025). "
                "Upload an audio file or record yourself, pick the model for your dialect, and transcribe.")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
            model_dd = gr.Dropdown(list(LABELS), value="Egyptian (fine-tuned)", label="Model")
            dec = gr.Radio(list(DECODING), value=list(DECODING)[0 if DEVICE == "cuda" else 1], label="Decoding")
            alts_cb = gr.Checkbox(value=DEVICE == "cuda", label="Show alternative hypotheses (5-best)")
            btn = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            out_text = gr.Textbox(label="Transcription", lines=4, rtl=True)
            out_alts = gr.Dataframe(label="Alternative hypotheses", wrap=True)
            out_info = gr.Markdown()
    if DEVICE == "cpu":
        gr.Markdown("*Running on CPU: greedy takes a few seconds per sentence; beam search and alternatives are slower. "
                    "The first use of each model also loads it (about 20-40 s).*")
    btn.click(run, [audio, model_dd, dec, alts_cb], [out_text, out_alts, out_info])
    gr.Markdown("Test WER (normalized): MSA model on MSA 22.1% · Egyptian model on Egyptian 60.7% · "
                "Levantine model on Levantine 63.2% · Pooled model 62.4% / 65.3%.")

# Load models before the first visitor arrives. On a GPU (incl. ZeroGPU, which needs models placed on
# "cuda" at start-up) load all of them; on CPU only the default one, the rest on first use.
for key in (LABELS.values() if DEVICE == "cuda" else [LABELS["Egyptian (fine-tuned)"]]):
    get_model(key)

# Kaggle: public *.gradio.live link while the notebook session is open. Space: served by Hugging Face.
demo.queue().launch(share=IN_KAGGLE)
