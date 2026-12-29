# English.ai — AI English Speaking Coach

An interactive **voice + text AI English speaking coach** built with **Streamlit** and the **Google Gemini API** (`google-genai` Interactions API). Practice real-world conversations, get structured grammar and phrasing feedback, track your score trends, and build a personal vocabulary notebook.

## Features

- **Voice and text practice together** — Speak using the built-in microphone input or type directly in `st.chat_input` (no duplicate re-submission bugs).
- **Structured coaching on every turn** — Validated JSON feedback powered by Gemini:
  - Status badge (`Looks great` or `Suggestion`)
  - Corrected sentence & natural fluent alternative
  - Short, beginner-friendly explanations
  - One tailored **vocabulary tip** (meaning + example)
  - Brief **speaking / stress tip**
  - **1–10 scores** for Grammar, Clarity, and Naturalness
  - Warm reply + one follow-up question + tappable quick-reply chips
- **Scenario & level controls** — Practice *Free conversation*, *Job interview*, *Daily small talk*, *Travel & directions*, *Business meeting*, or *IELTS speaking* across CEFR levels **A2–C1**.
- **Accent & audio controls** — Choose *India*, *US*, *UK*, or *Australia* accents for speech recognition and text-to-speech playback, plus cached audio replay, auto-play, and slower-speech toggles.
- **Model switcher** — Switch between `gemini-helium` (balanced) and `gemini-3.5-flash-lite` (fastest).
- **Multi-session sidebar** — Create, switch, and delete multiple practice sessions with automatic starter prompts.
- **Progress tab** — KPI metrics, interactive ECharts score-trend chart, and a turn-by-turn correction log.
- **Vocabulary tab & exports** — Auto-collected vocabulary notebook with one-click **CSV** download and full session **Markdown** transcript export.
- **Dual light/dark theme** — Clean native Streamlit theme configured in `.streamlit/config.toml`.
- **Resilient error handling** — Gracefully handles missing API keys, unreadable/empty audio, speech recognition errors (`UnknownValueError`, `RequestError`), TTS failures, and expired conversation IDs (with retry support).

## Project Structure

```text
english.ai/
├── speak.py                        # Streamlit UI (Practice, Progress, Vocabulary tabs)
├── coach.py                        # Gemini Interactions API, STT, TTS, and helper logic
├── requirements.txt                # Python dependencies
├── run.bat                         # Windows launcher script
├── .gitignore                      # Keeps secrets.toml and local artifacts out of Git
└── .streamlit/
    ├── config.toml                 # Light/dark theme configuration
    └── secrets.toml.example        # Template for your local API key
```

> **Note:** Never commit or upload your real `.streamlit/secrets.toml` file to GitHub.

## Setup & Run Locally

1. **Install dependencies** (Python 3.11+ recommended):
   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Add your Gemini API key** — Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key from [Google AI Studio](https://aistudio.google.com/):
   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   ```
   *(Alternatively, set the `GEMINI_API_KEY` environment variable or enter a temporary key in the app sidebar.)*

3. **Launch the app**:
   ```bash
   python -m streamlit run speak.py
   ```
   On Windows, you can also double-click `run.bat`.

4. Open **http://localhost:8501** in your browser and allow microphone access if you want to practice speaking.

## Tech Stack

- [Streamlit](https://streamlit.io/) (`>=1.57`)
- [Google GenAI Python SDK](https://github.com/googleapis/python-genai) (`google-genai >=3.8`, Interactions API)
- [SpeechRecognition](https://pypi.org/project/SpeechRecognition/) + [gTTS](https://pypi.org/project/gTTS/)
- [Pydantic](https://docs.pydantic.dev/) & [Pandas](https://pandas.pydata.org/)

## Privacy & Limitations

- Pronunciation tips are generated from the transcribed text, not raw acoustic audio analysis.
- Interactions use `store=True` by default on the Gemini Interactions API for multi-turn conversation memory (`previous_interaction_id`).
- If you share or deploy this app publicly, protect it with authentication and configure `GEMINI_API_KEY` in your host's encrypted **Secrets** manager.

## License

MIT — feel free to fork, customize, and learn from it!
