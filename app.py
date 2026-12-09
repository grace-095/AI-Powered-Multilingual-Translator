import streamlit as st
import torch
import whisper
import numpy as np
import soundfile as sf
import io
import re
import tempfile
import os
import asyncio
import edge_tts

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


st.set_page_config(
    page_title="AI-Powered Multilingual Translator",
    page_icon="🌐",
    layout="wide"
)


# Professional interface styling

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F6F8FC;
    color: #17243A;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.75rem;
    padding-bottom: 2.25rem;
}

.hero {
    background: linear-gradient(125deg, #0F2942 0%, #1D4E89 65%, #2563EB 100%);
    padding: 1.85rem 2.2rem;
    border-radius: 18px;
    color: white;
    margin-bottom: 1.35rem;
    box-shadow: 0 10px 28px rgba(16, 42, 67, 0.14);
}

.hero h1 {
    color: white;
    font-size: 2.05rem;
    font-weight: 800;
    margin-bottom: .4rem;
    letter-spacing: -0.02em;
}

.hero p {
    color: #E2EEFA;
    font-size: .98rem;
    margin-bottom: 0;
}

.section-label {
    color: #1D4E89;
    font-size: .75rem;
    font-weight: 800;
    letter-spacing: 1.3px;
    text-transform: uppercase;
}

.section-title {
    color: #102A43;
    font-size: 1.35rem;
    font-weight: 750;
    margin-top: .15rem;
}

.muted {
    color: #52657A;
    font-size: .92rem;
}

.card-header {
    display: flex;
    align-items: center;
    gap: .6rem;
    font-size: 1.25rem;
    font-weight: 750;
    color: #102A43;
    margin-bottom: .2rem;
}

.card-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: #E8F0FA;
    color: #1D4E89;
    font-size: .78rem;
    font-weight: 800;
    padding: .24rem .55rem;
    border-radius: 8px;
    letter-spacing: .5px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #DCE5F0;
    border-radius: 16px;
    padding: 1.2rem 1.25rem;
    box-shadow: 0 4px 18px rgba(16, 42, 67, 0.05);
}

/* Ensure crisp dark labels and light inputs even if browser defaults to dark mode */
label,
[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,
.stRadio div[role="radiogroup"] label p {
    color: #1E293B !important;
}

.hero h1,
.hero p {
    color: #FFFFFF !important;
}

[data-testid="stCaptionContainer"] p {
    color: #52657A !important;
}

[data-baseweb="select"] > div,
textarea,
input[type="text"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
    border-radius: 10px !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] div {
    color: #0F172A !important;
}

textarea::placeholder {
    color: #64748B !important;
}

.result-label {
    color: #1D4E89;
    font-weight: 700;
    font-size: .9rem;
    margin-top: .5rem;
    margin-bottom: .35rem;
}

.footer {
    color: #64748B;
    text-align: center;
    font-size: .8rem;
    padding: 1.2rem 0 .4rem;
}

.stButton > button {
    background: #1D4E89;
    color: #FFFFFF !important;
    border: 0;
    border-radius: 10px;
    min-height: 2.75rem;
    font-weight: 650;
    transition: background 0.15s ease, transform 0.1s ease;
}

.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background: #163D6B;
    color: #FFFFFF !important;
    border: 0;
}
</style>
""", unsafe_allow_html=True)


# Supported languages

LANGUAGE_CODES = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "French": "fra_Latn",
    "Spanish": "spa_Latn",
    "German": "deu_Latn",
    "Italian": "ita_Latn",
    "Portuguese": "por_Latn",
    "Russian": "rus_Cyrl",
    "Arabic": "arb_Arab",
    "Chinese": "zho_Hans",
    "Japanese": "jpn_Jpan",
    "Korean": "kor_Hang",
    "Bengali": "ben_Beng",
    "Urdu": "urd_Arab",
    "Punjabi": "pan_Guru",
    "Tamil": "tam_Taml",
    "Dutch": "nld_Latn",
    "Turkish": "tur_Latn",
    "Thai": "tha_Thai",
    "Vietnamese": "vie_Latn"
}


WHISPER_LANGUAGE_CODES = {
    "English": "en",
    "Hindi": "hi",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Russian": "ru",
    "Arabic": "ar",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "Bengali": "bn",
    "Urdu": "ur",
    "Punjabi": "pa",
    "Tamil": "ta",
    "Dutch": "nl",
    "Turkish": "tr",
    "Thai": "th",
    "Vietnamese": "vi"
}

WHISPER_CODE_TO_LANGUAGE = {
    code: lang for lang, code in WHISPER_LANGUAGE_CODES.items()
}

WHISPER_SAMPLE_RATE = 16000

WHISPER_MODEL_OPTIONS = {
    "small": "Small (Recommended - Accurate)",
    "base": "Base (Fast - Lightweight)",
    "medium": "Medium (Highest Accuracy - Slower on CPU)",
}

SILENCE_HALLUCINATION_PHRASES = {
    "thank you",
    "thank you very much",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subtitles by the amara org community",
    "amara org",
    "bye",
    "bye bye",
    "you",
    "silence",
}


# Text-to-speech voice configuration

VOICE_MAP = {
    "English": "en-IN-NeerjaNeural",
    "Hindi": "hi-IN-SwaraNeural",
    "French": "fr-FR-DeniseNeural",
    "Spanish": "es-ES-ElviraNeural",
    "German": "de-DE-KatjaNeural",
    "Italian": "it-IT-ElsaNeural",
    "Portuguese": "pt-BR-FranciscaNeural",
    "Russian": "ru-RU-SvetlanaNeural",
    "Arabic": "ar-SA-ZariyahNeural",
    "Chinese": "zh-CN-XiaoxiaoNeural",
    "Japanese": "ja-JP-NanamiNeural",
    "Korean": "ko-KR-SunHiNeural",
    "Bengali": "bn-IN-TanishaaNeural",
    "Urdu": "ur-PK-UzmaNeural",
    "Punjabi": "pa-IN-VaaniNeural",
    "Tamil": "ta-IN-PallaviNeural",
    "Dutch": "nl-NL-FennaNeural",
    "Turkish": "tr-TR-EmelNeural",
    "Thai": "th-TH-PremwadeeNeural",
    "Vietnamese": "vi-VN-HoaiMyNeural"
}


MODEL_NAME = "facebook/nllb-200-distilled-600M"


# Load translation model

@st.cache_resource(show_spinner=False)
def load_translation_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, low_cpu_mem_usage=True)

    model.eval()

    return tokenizer, model


# Load Whisper speech recognition model

@st.cache_resource(show_spinner=False)
def load_whisper_model(model_name="small"):

    return whisper.load_model(model_name)


# Audio decoding and preprocessing for Whisper

def decode_audio_bytes(audio_bytes, file_name="recording.wav"):
    """Decode audio bytes into a 16 kHz mono float32 waveform."""

    try:
        audio, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32",
            always_2d=False
        )
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sample_rate == WHISPER_SAMPLE_RATE and len(audio) > 0:
            return np.asarray(audio, dtype=np.float32)
    except Exception:
        pass

    suffix = os.path.splitext(file_name or "")[1] or ".wav"
    temp_audio_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_audio_path = temp_audio.name
        return whisper.load_audio(temp_audio_path)
    finally:
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)


def preprocess_voice_audio(audio_bytes, file_name="recording.wav"):
    """Clean, trim silence, and normalize recorded/uploaded speech for Whisper."""

    audio = decode_audio_bytes(audio_bytes, file_name=file_name)
    audio = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    if len(audio) < int(0.25 * WHISPER_SAMPLE_RATE):
        return None, "Recording is too short. Please speak clearly for at least 1 second.", {}

    # Remove microphone DC offset before energy calculations
    audio = audio - float(np.mean(audio))
    raw_peak = float(np.max(np.abs(audio)))
    raw_rms = float(np.sqrt(np.mean(audio ** 2)))

    if raw_peak < 0.003 or raw_rms < 0.0005:
        return (
            None,
            "No clear speech was detected (the microphone input is silent or too quiet). "
            "Please check your microphone and try again.",
            {},
        )

    # Adaptive frame-energy VAD to trim leading/trailing silence without clipping word edges
    frame_len = 320   # 20 ms at 16 kHz
    hop_len = 160     # 10 ms hop
    trimmed = audio

    if len(audio) >= frame_len:
        num_frames = 1 + (len(audio) - frame_len) // hop_len
        frames = np.lib.stride_tricks.sliding_window_view(audio, frame_len)[::hop_len][:num_frames]
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        noise_floor = float(np.percentile(frame_rms, 10))
        speech_thresh = max(noise_floor * 2.5, raw_peak * 0.05, 0.004)
        active_indices = np.where(frame_rms >= speech_thresh)[0]

        if len(active_indices) == 0:
            if raw_peak < 0.015:
                return (
                    None,
                    "No clear speech was detected. Please speak closer to the microphone and try again.",
                    {},
                )
        else:
            pad_before = int(0.25 * WHISPER_SAMPLE_RATE)
            pad_after = int(0.30 * WHISPER_SAMPLE_RATE)
            start_sample = max(0, int(active_indices[0] * hop_len) - pad_before)
            end_sample = min(len(audio), int(active_indices[-1] * hop_len + frame_len) + pad_after)
            trimmed = audio[start_sample:end_sample]

    if len(trimmed) < int(0.20 * WHISPER_SAMPLE_RATE):
        return None, "No clear speech was detected. Please record again.", {}

    # Safe RMS + peak normalization so quiet browser microphones transcribe accurately
    speech_rms = float(np.sqrt(np.mean(trimmed ** 2)))
    peak = float(np.max(np.abs(trimmed)))
    if peak > 0.0:
        gain = min(0.08 / max(speech_rms, 1e-6), 0.90 / peak, 20.0)
        normalized = np.clip(trimmed * gain, -1.0, 1.0).astype(np.float32)
    else:
        normalized = trimmed

    metadata = {
        "duration_sec": round(len(normalized) / WHISPER_SAMPLE_RATE, 2)
    }
    return normalized, None, metadata


def _is_hallucinated_segment(segment):
    """Identify silent or hallucinated Whisper segments."""

    text = segment.get("text", "").strip()
    if not text:
        return True

    no_speech_prob = float(segment.get("no_speech_prob", 0.0))
    avg_logprob = float(segment.get("avg_logprob", 0.0))

    if no_speech_prob > 0.75 and avg_logprob < -0.7:
        return True

    cleaned = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if no_speech_prob > 0.50 and cleaned in SILENCE_HALLUCINATION_PHRASES:
        return True

    return False


def transcribe_voice_audio(audio_array, whisper_model, spoken_language):
    """Run Whisper speech recognition with beam search and hallucination filtering."""

    transcribe_kwargs = {
        "task": "transcribe",
        "fp16": torch.cuda.is_available(),
        "beam_size": 2,
        "best_of": 2,
        "temperature": (0.0, 0.2, 0.4, 0.6),
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "logprob_threshold": -1.0,
        "compression_ratio_threshold": 2.4,
    }

    if spoken_language != "Auto-Detect":
        transcribe_kwargs["language"] = WHISPER_LANGUAGE_CODES[spoken_language]

    transcription = whisper_model.transcribe(audio_array, **transcribe_kwargs)
    segments = transcription.get("segments") or []

    if segments:
        valid_texts = [
            seg.get("text", "").strip()
            for seg in segments
            if not _is_hallucinated_segment(seg)
        ]
        recognized_text = " ".join(t for t in valid_texts if t)
    else:
        recognized_text = transcription.get("text", "")

    recognized_text = re.sub(r"\s+", " ", recognized_text).strip()
    detected_code = transcription.get("language") or WHISPER_LANGUAGE_CODES.get(spoken_language, "")
    detected_name = WHISPER_CODE_TO_LANGUAGE.get(detected_code, "")

    return {
        "text": recognized_text,
        "detected_code": detected_code,
        "detected_name": detected_name,
    }


# Translate text using NLLB-200

def translate_text(
    text,
    source_language,
    target_language,
    tokenizer,
    model
):

    if not text or not text.strip():
        return ""

    tokenizer.src_lang = LANGUAGE_CODES[source_language]

    inputs = tokenizer(
        text.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    target_token_id = tokenizer.convert_tokens_to_ids(
        LANGUAGE_CODES[target_language]
    )

    with torch.no_grad():

        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=target_token_id,
            max_new_tokens=200,
            num_beams=4
        )

    translated_text = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )[0]

    return translated_text


# Basic Hindi grammatical gender correction

def correct_hindi_gender(text, gender):

    if gender == "Feminine":

        replacements = {
            "मैं 20 साल का हूँ": "मैं 20 साल की हूँ",
            "मैं छात्र हूँ": "मैं छात्रा हूँ",
            "मैं अच्छा हूँ": "मैं अच्छी हूँ",
            "तुम कैसे हो?": "तुम कैसी हो?",
            "आप कैसे हैं?": "आप कैसी हैं?",
            "तुम अच्छे हो": "तुम अच्छी हो",
            "वह अच्छा है": "वह अच्छी है"
        }

    elif gender == "Masculine":

        replacements = {
            "मैं 20 साल की हूँ": "मैं 20 साल का हूँ",
            "मैं छात्रा हूँ": "मैं छात्र हूँ",
            "मैं अच्छी हूँ": "मैं अच्छा हूँ",
            "तुम कैसी हो?": "तुम कैसे हो?",
            "आप कैसी हैं?": "आप कैसे हैं?",
            "तुम अच्छी हो": "तुम अच्छे हो",
            "वह अच्छी है": "वह अच्छा है"
        }

    else:

        return text

    for old, new in replacements.items():

        text = text.replace(old, new)

    return text


def apply_gender_correction(
    text,
    target_language,
    gender
):

    if (
        target_language == "Hindi"
        and gender in ("Feminine", "Masculine")
    ):

        return correct_hindi_gender(text, gender)

    return text


def translate_and_store_voice(
    text,
    source_language,
    target_language,
    tokenizer,
    translation_model,
    gender=None
):
    """Translate recognized speech and update voice translation session state."""

    result = translate_text(
        text,
        source_language,
        target_language,
        tokenizer,
        translation_model
    )

    if gender in ("Feminine", "Masculine"):
        result = apply_gender_correction(
            result,
            target_language,
            gender
        )

    st.session_state.voice_translated_text = result
    st.session_state.voice_result_language = target_language
    st.session_state.voice_audio_bytes = None


# Generate speech using Edge TTS

async def generate_speech(text, voice):

    communicate = edge_tts.Communicate(text, voice)

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp3"
    ) as temp_file:

        temp_path = temp_file.name

    try:

        await communicate.save(temp_path)

        with open(temp_path, "rb") as audio_file:

            return audio_file.read()

    finally:

        if os.path.exists(temp_path):

            os.remove(temp_path)


def text_to_speech(text, voice):

    return asyncio.run(
        generate_speech(text, voice)
    )


# Initialize session state

state_defaults = {
    "translated_text": "",
    "voice_translated_text": "",
    "recognized_text": "",
    "recognized_text_editor": "",
    "text_audio_bytes": None,
    "voice_audio_bytes": None,
    "text_result_language": "",
    "voice_result_language": "",
    "voice_detected_language": "",
    "voice_duration_sec": 0.0,
    "whisper_model_choice": "small"
}


for key, value in state_defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# Application header

st.markdown("""
<div class="hero">
    <h1>AI-Powered Multilingual Translator</h1>
    <p>
        Translate text and voice across 20 languages using
        Natural Language Processing and Speech AI.
    </p>
</div>
""", unsafe_allow_html=True)


# Project highlights

st.markdown(
    '<div class="section-label">TRANSLATION WORKSPACE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-title">Choose how you want to translate</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="muted">Use text input for written content or record audio for voice-based translation.</div>',
    unsafe_allow_html=True
)

st.write("")


# Load AI models

try:

    with st.spinner("Loading translation model. Please wait..."):

        tokenizer, translation_model = load_translation_model()

except Exception as error:

    st.error(
        "AI models could not be loaded. "
        "Check your internet connection and installed packages."
    )

    st.caption(f"Technical details: {error}")

    st.stop()


# Text and voice translation workspace

text_col, voice_col = st.columns(2, gap="large")


# Text translation section

with text_col:

    with st.container(border=True):

        st.markdown(
            '<div class="card-header"><span class="card-badge">01</span>Text Translation</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Enter text and translate it into your selected language."
        )

        text_lang_col1, text_lang_col2 = st.columns(2)

        with text_lang_col1:
            source_language = st.selectbox(
                "Input language",
                list(LANGUAGE_CODES.keys()),
                index=0,
                key="text_source"
            )

        with text_lang_col2:
            target_language = st.selectbox(
                "Output language",
                list(LANGUAGE_CODES.keys()),
                index=1,
                key="text_target"
            )

        input_text = st.text_area(
            "Text to translate",
            placeholder="Type or paste your text here...",
            height=145,
            key="text_input"
        )

        gender = None

        if st.button(
            "Translate Text",
            key="translate_text",
            use_container_width=True
        ):

            if not input_text.strip():

                st.warning(
                    "Please enter some text before translating."
                )

            elif source_language == target_language:

                st.warning(
                    "Please select two different languages."
                )

            else:

                try:

                    with st.spinner("Translating your text..."):

                        result = translate_text(
                            input_text,
                            source_language,
                            target_language,
                            tokenizer,
                            translation_model
                        )

                        if gender in ("Feminine", "Masculine"):

                            result = apply_gender_correction(
                                result,
                                target_language,
                                gender
                            )

                    st.session_state.translated_text = result

                    st.session_state.text_result_language = target_language

                    st.session_state.text_audio_bytes = None

                except Exception as error:

                    st.error(
                        f"Translation failed: {error}"
                    )


        if st.session_state.translated_text:

            st.markdown(
                '<div class="result-label">Translated Text</div>',
                unsafe_allow_html=True
            )

            st.success(
                st.session_state.translated_text
            )

            if st.button(
                "Generate Translation Audio",
                key="generate_text_audio",
                use_container_width=True
            ):

                try:

                    with st.spinner("Generating speech..."):

                        st.session_state.text_audio_bytes = text_to_speech(
                            st.session_state.translated_text,
                            VOICE_MAP[
                                st.session_state.text_result_language
                            ]
                        )

                except Exception as error:

                    st.error(
                        f"Speech generation failed: {error}"
                    )


            if st.session_state.text_audio_bytes is not None:

                st.audio(
                    st.session_state.text_audio_bytes,
                    format="audio/mp3"
                )


# Voice translation section

with voice_col:

    with st.container(border=True):

        st.markdown(
            '<div class="card-header"><span class="card-badge">02</span>Voice Translation</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Record or upload speech, recognize it accurately with Whisper, and translate it."
        )

        voice_lang_col1, voice_lang_col2 = st.columns(2)

        with voice_lang_col1:
            voice_source = st.selectbox(
                "Spoken language",
                ["Auto-Detect"] + list(LANGUAGE_CODES.keys()),
                index=0,
                key="voice_source"
            )

        with voice_lang_col2:
            voice_target = st.selectbox(
                "Translate voice into",
                list(LANGUAGE_CODES.keys()),
                index=1,
                key="voice_target"
            )

        whisper_model_choice = st.selectbox(
            "Speech recognition model",
            list(WHISPER_MODEL_OPTIONS.keys()),
            format_func=lambda model_key: WHISPER_MODEL_OPTIONS[model_key],
            key="whisper_model_choice"
        )

        voice_gender = None

        input_mode = st.radio(
            "Voice input method",
            ["Microphone", "Upload Audio"],
            horizontal=True,
            key="voice_input_mode"
        )

        if input_mode == "Microphone":

            audio_input = st.audio_input(
                "Record your voice",
                sample_rate=WHISPER_SAMPLE_RATE,
                key="voice_recorder"
            )

        else:

            audio_input = st.file_uploader(
                "Upload an audio file",
                type=["wav", "mp3", "m4a", "ogg", "flac", "webm"],
                key="voice_uploader"
            )

        if st.button(
            "Recognize & Translate Voice",
            key="translate_voice",
            use_container_width=True
        ):

            # Clear previous voice outputs so stale results never remain on error
            st.session_state.recognized_text = ""
            st.session_state.recognized_text_editor = ""
            st.session_state.voice_translated_text = ""
            st.session_state.voice_result_language = ""
            st.session_state.voice_audio_bytes = None
            st.session_state.voice_detected_language = ""
            st.session_state.voice_duration_sec = 0.0

            if audio_input is None:

                st.warning(
                    "Please record your voice or upload an audio file first."
                )

            elif voice_source != "Auto-Detect" and voice_source == voice_target:

                st.warning(
                    "Please select two different languages."
                )

            else:

                try:

                    with st.spinner(
                        "Preparing audio and recognizing speech..."
                    ):

                        active_whisper_model = load_whisper_model(
                            whisper_model_choice
                        )

                        processed_audio, audio_warning, audio_meta = preprocess_voice_audio(
                            audio_input.getvalue(),
                            file_name=getattr(audio_input, "name", "recording.wav")
                        )

                        if processed_audio is None:

                            st.warning(audio_warning)

                        else:

                            recognition = transcribe_voice_audio(
                                processed_audio,
                                active_whisper_model,
                                voice_source
                            )

                            recognized = recognition["text"]

                            if not recognized:

                                st.warning(
                                    "No clear speech was detected. "
                                    "Please speak clearly and record again."
                                )

                            else:

                                st.session_state.recognized_text = recognized
                                st.session_state.recognized_text_editor = recognized
                                st.session_state.voice_duration_sec = audio_meta.get(
                                    "duration_sec", 0.0
                                )
                                st.session_state.voice_detected_language = (
                                    recognition["detected_name"]
                                    or recognition["detected_code"]
                                )

                                effective_source = (
                                    voice_source
                                    if voice_source != "Auto-Detect"
                                    else recognition["detected_name"]
                                )

                                if not effective_source:

                                    st.warning(
                                        f"Detected speech language ({recognition['detected_code'] or 'unknown'}) "
                                        "is not in the 20 supported translation languages. "
                                        "Select the spoken language manually and click 'Translate Edited Speech'."
                                    )

                                elif effective_source == voice_target:

                                    st.warning(
                                        f"Spoken language ({effective_source}) and target language are the same. "
                                        "Choose a different target language and click 'Translate Edited Speech'."
                                    )

                                else:

                                    with st.spinner(
                                        "Translating recognized speech..."
                                    ):

                                        translate_and_store_voice(
                                            recognized,
                                            effective_source,
                                            voice_target,
                                            tokenizer,
                                            translation_model,
                                            gender=voice_gender
                                        )

                except Exception as error:

                    st.error(
                        f"Voice translation failed: {error}"
                    )


        if st.session_state.recognized_text:

            st.markdown(
                '<div class="result-label">Recognized Speech</div>',
                unsafe_allow_html=True
            )

            meta_parts = []
            if st.session_state.voice_detected_language:
                meta_parts.append(f"Language: {st.session_state.voice_detected_language}")
            if st.session_state.voice_duration_sec:
                meta_parts.append(f"Speech clip: {st.session_state.voice_duration_sec}s")
            if meta_parts:
                st.caption(" • ".join(meta_parts))

            edited_speech = st.text_area(
                "Review or edit recognized speech",
                height=95,
                key="recognized_text_editor",
                label_visibility="collapsed"
            )

            if st.button(
                "Translate Edited Speech",
                key="retranslate_voice",
                use_container_width=True
            ):

                effective_source = (
                    voice_source
                    if voice_source != "Auto-Detect"
                    else st.session_state.voice_detected_language
                )

                if not edited_speech.strip():

                    st.warning(
                        "Recognized speech text cannot be empty."
                    )

                elif effective_source not in LANGUAGE_CODES:

                    st.warning(
                        "Please select a supported Spoken language before translating."
                    )

                elif effective_source == voice_target:

                    st.warning(
                        "Please select a different target language."
                    )

                else:

                    try:

                        with st.spinner("Translating speech text..."):

                            st.session_state.recognized_text = edited_speech.strip()

                            translate_and_store_voice(
                                edited_speech.strip(),
                                effective_source,
                                voice_target,
                                tokenizer,
                                translation_model,
                                gender=voice_gender
                            )

                    except Exception as error:

                        st.error(
                            f"Translation failed: {error}"
                        )


        if st.session_state.voice_translated_text:

            st.markdown(
                '<div class="result-label">Translated Voice Text</div>',
                unsafe_allow_html=True
            )

            st.success(
                st.session_state.voice_translated_text
            )


            if st.button(
                "Generate Voice Output",
                key="generate_voice_audio",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Generating translated speech..."
                    ):

                        st.session_state.voice_audio_bytes = text_to_speech(
                            st.session_state.voice_translated_text,
                            VOICE_MAP[
                                st.session_state.voice_result_language
                            ]
                        )

                except Exception as error:

                    st.error(
                        f"Speech generation failed: {error}"
                    )


            if st.session_state.voice_audio_bytes is not None:

                st.audio(
                    st.session_state.voice_audio_bytes,
                    format="audio/mp3"
                )
