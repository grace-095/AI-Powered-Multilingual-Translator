# AI-Powered Multilingual Translator

An AI-based multilingual translation application developed using Python and Streamlit. It translates written text and recorded or uploaded speech across 20 languages using Natural Language Processing and Speech AI.

## Project Overview

The AI-Powered Multilingual Translator provides two main functionalities:

1. **Text Translation:** Translates user-entered text from one language to another and generates spoken audio output.
2. **Voice Translation:** Captures speech from a microphone or uploaded audio file, preprocesses the audio (silence trimming and normalization), recognizes speech accurately using OpenAI Whisper, translates it into the selected language, and generates audio output.

## Features

- Supports 20 languages.
- Text-to-text translation using NLLB-200.
- Voice recording via microphone and audio file upload (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.webm`).
- Automatic speech recognition using OpenAI Whisper (`small` default, with `base` and `medium` options).
- **Auto-Detect** spoken language mode plus manual language selection.
- Audio preprocessing pipeline (16 kHz mono conversion, DC-offset removal, adaptive energy-based silence trimming, and RMS/peak normalization for quiet microphones).
- Beam-search Whisper decoding with segment-level silence and hallucination filtering.
- Editable recognized speech box with one-click re-translation (**Translate Edited Speech**).
- Text-to-speech generation and playback using Edge TTS.
- Clean Streamlit interface.

## Supported Languages

1. English
2. Hindi
3. French
4. Spanish
5. German
6. Italian
7. Portuguese
8. Russian
9. Arabic
10. Chinese
11. Japanese
12. Korean
13. Bengali
14. Urdu
15. Punjabi
16. Tamil
17. Dutch
18. Turkish
19. Thai
20. Vietnamese

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| PyTorch | Deep learning model execution |
| Hugging Face Transformers | Pre-trained translation model |
| NLLB-200 | Neural machine translation |
| OpenAI Whisper | Multilingual speech recognition |
| SoundFile & NumPy | In-memory audio decoding and signal preprocessing |
| FFmpeg | Audio format decoding and resampling (MP3, M4A, WebM, non-16 kHz files) |
| Edge TTS | Text-to-speech generation |
| SentencePiece | Text tokenization |

## AI Models

### 1. NLLB-200
Facebook's NLLB-200 distilled 600M (`facebook/nllb-200-distilled-600M`) pre-trained model is used for multilingual text translation.

### 2. OpenAI Whisper
OpenAI Whisper pre-trained models recognize speech from recorded or uploaded audio. By default, the app uses **`small`** for accurate multilingual recognition (including Hindi and Indian-accented English), and allows switching to **`base`** (faster) or **`medium`** (highest accuracy) directly from the UI.

### 3. Edge TTS
Edge TTS converts translated text into spoken MP3 audio using neural voices for all 20 supported languages.

**Note:** This project uses pre-trained AI models for inference. It does not train translation or speech recognition models from scratch.

## Project Structure

```text
multilingual_translator/
│
├── app.py
├── packages.txt
├── readme.md
├── requirements.txt
└── venv/
```

## Installation and Setup

### Step 1: Install Python

Install Python 3.11 or a compatible version.

### Step 2: Open the Project Folder

Open the `multilingual_translator` folder in Visual Studio Code.

### Step 3: Create a Virtual Environment

Open the VS Code terminal and execute:

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If script activation is restricted, you can directly use the virtual environment's Python executable in the following steps.

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Install FFmpeg

FFmpeg is required for decoding uploaded non-WAV audio formats (such as MP3, M4A, and WebM) and resampling non-16 kHz audio. Install FFmpeg and make sure it is accessible through the system PATH.

### Step 7: Run the Application

```bash
python -m streamlit run app.py
```

Alternatively, use this command on Windows:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

The application will open in your web browser at the local Streamlit address displayed in the terminal.

## How to Use

### Text Translation

1. Select the input language.
2. Select the output language.
3. Enter or paste the text.
4. Click **Translate Text**.
5. View the translated result.
6. Click **Generate Translation Audio** to listen to the translation.

### Voice Translation

1. Select the spoken language (or keep **Auto-Detect** selected).
2. Select the target language under **Translate voice into**.
3. Choose the **Speech recognition model** (`Small`, `Base`, or `Medium`).
4. Choose **Microphone** to record live audio or **Upload Audio** to upload an audio file.
5. Click **Recognize & Translate Voice**.
6. Review or edit the recognized speech if needed (click **Translate Edited Speech** to update the translation) and view the translated result.
7. Click **Generate Voice Output** to listen to the translated speech.

## System Requirements

- Operating System: Windows 10/11 or compatible OS.
- Python: 3.11 recommended.
- RAM: 8 GB or more recommended.
- Internet connection for initial model downloads and Edge TTS.
- FFmpeg for non-WAV audio decoding and resampling.
- Microphone for live voice recording.

## Limitations

- Translation quality may vary depending on the language and sentence structure.
- Running larger Whisper models (such as `medium`) on CPU can take longer per clip.
- Edge TTS requires an active internet connection.
- Initial model downloads require time and sufficient storage space.
- Very noisy background environments or extremely short clips (`< 0.25s`) may reduce speech recognition accuracy.

## Future Enhancements

- Add real-time streaming speech transcription.
- Add document translation support.
- Add conversational dual-speaker mode.
- Develop a deployable online version.
- Improve CPU inference speed (e.g., quantized Whisper backends).

## Academic Information

**Project Title:** AI-Powered Multilingual Translator  
**Course:** B.Tech – Computer Science and Engineering (AI & ML)  
**Project Type:** Minor Project  
**Programming Language:** Python

## Author

**Student Name:** Gracy  
**Department:** Computer Science and applications B.Tech(AI & ML)  
**University:** Chaudhary Ranbir Singh University,Jind

## Acknowledgements

This project uses open-source AI technologies and pre-trained models from Hugging Face and OpenAI Whisper, along with Streamlit and Edge TTS.
