"""Backend helpers for the english.ai speaking coach."""

from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass
from typing import Any

from google import genai
from gtts import gTTS
from pydantic import BaseModel, Field, ValidationError
import speech_recognition as sr


MODELS: dict[str, str] = {
    "gemini-helium": "Helium (balanced)",
    "gemini-3.5-flash-lite": "3.5 Flash-Lite (fastest)",
}

ACCENTS: dict[str, dict[str, str]] = {
    "English (India)": {"stt": "en-IN", "tld": "co.in"},
    "English (US)": {"stt": "en-US", "tld": "com"},
    "English (UK)": {"stt": "en-GB", "tld": "co.uk"},
    "English (Australia)": {"stt": "en-AU", "tld": "com.au"},
}

CEFR_LEVELS: list[str] = ["A2", "B1", "B2", "C1"]

COACHING_FOCUSES: list[str] = [
    "Grammar",
    "Vocabulary",
    "Natural phrasing",
    "Pronunciation",
]

SCENARIOS: dict[str, dict[str, Any]] = {
    "Free conversation": {
        "description": "Casual everyday English chat on any topic you like.",
        "starters": [
            "Tell me about your favorite weekend routine.",
            "I want to practice talking about my hobbies.",
            "Let's discuss a movie or book I enjoyed recently.",
        ],
    },
    "Job interview": {
        "description": "Practice confident, clear answers to common interview questions.",
        "starters": [
            "Can you ask me to introduce myself for a software role?",
            "I want to practice explaining my biggest strength.",
            "Ask me about a challenging problem I solved at work.",
        ],
    },
    "Daily small talk": {
        "description": "Build comfort with greetings, plans, and friendly conversations.",
        "starters": [
            "Hi! How is your day going so far?",
            "Let's role-play chatting with a new coworker at lunch.",
            "How can I politely keep a short conversation going?",
        ],
    },
    "Travel & directions": {
        "description": "Practice asking for help at airports, hotels, and restaurants.",
        "starters": [
            "Let's role-play checking into a hotel after a long flight.",
            "How do I ask for directions to the nearest train station?",
            "I want to practice ordering food at a busy restaurant.",
        ],
    },
    "Business meeting": {
        "description": "Improve clarity when giving updates, opinions, and feedback.",
        "starters": [
            "Let's practice giving a quick weekly project update.",
            "How do I politely disagree with a colleague's proposal?",
            "Help me practice wrapping up a meeting with next steps.",
        ],
    },
    "IELTS speaking": {
        "description": "Structured speaking practice with clear fluency and vocabulary cues.",
        "starters": [
            "Give me a Part 1 question about my hometown.",
            "Let's practice a Part 2 cue card about a memorable trip.",
            "Ask me a Part 3 question about technology in education.",
        ],
    },
}


class TurnScores(BaseModel):
    grammar: int = Field(default=7, ge=1, le=10)
    clarity: int = Field(default=7, ge=1, le=10)
    naturalness: int = Field(default=7, ge=1, le=10)


class VocabTip(BaseModel):
    term: str = ""
    meaning: str = ""
    example: str = ""


class CoachResponse(BaseModel):
    has_errors: bool = False
    corrected_text: str = ""
    natural_alternative: str = ""
    explanations: list[str] = Field(default_factory=list)
    vocab_tip: VocabTip = Field(default_factory=VocabTip)
    pronunciation_tip: str = ""
    scores: TurnScores = Field(default_factory=TurnScores)
    reply: str = ""
    follow_up_question: str = ""
    quick_replies: list[str] = Field(default_factory=list)


COACH_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "has_errors": {
            "type": "boolean",
            "description": "True if the learner's message has any grammar, word choice, or phrasing error worth correcting.",
        },
        "corrected_text": {
            "type": "string",
            "description": "The learner's message corrected cleanly in simple, accurate English. Keep unchanged if has_errors is false.",
        },
        "natural_alternative": {
            "type": "string",
            "description": "A concise, natural way a fluent speaker might express the same idea.",
        },
        "explanations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Up to 3 short, beginner-friendly bullet points explaining each change. Empty if has_errors is false.",
        },
        "vocab_tip": {
            "type": "object",
            "properties": {
                "term": {"type": "string"},
                "meaning": {"type": "string"},
                "example": {"type": "string"},
            },
            "required": ["term", "meaning", "example"],
            "description": "One useful word or phrase matched to the learner's CEFR level and this topic.",
        },
        "pronunciation_tip": {
            "type": "string",
            "description": "One brief tip on stress, rhythm, or tricky sounds relevant to the learner's message or the corrected phrasing.",
        },
        "scores": {
            "type": "object",
            "properties": {
                "grammar": {"type": "integer"},
                "clarity": {"type": "integer"},
                "naturalness": {"type": "integer"},
            },
            "required": ["grammar", "clarity", "naturalness"],
            "description": "Fair 1-to-10 scores reflecting the learner's message relative to their target CEFR level.",
        },
        "reply": {
            "type": "string",
            "description": "A warm, encouraging conversational reply (1-3 short sentences, plain text) that continues the scenario.",
        },
        "follow_up_question": {
            "type": "string",
            "description": "Exactly one engaging follow-up question to keep the learner speaking.",
        },
        "quick_replies": {
            "type": "array",
            "items": {"type": "string"},
            "description": "2 or 3 short sample reply ideas (under 10 words each) the learner can tap if they feel stuck.",
        },
    },
    "required": [
        "has_errors",
        "corrected_text",
        "natural_alternative",
        "explanations",
        "vocab_tip",
        "pronunciation_tip",
        "scores",
        "reply",
        "follow_up_question",
        "quick_replies",
    ],
}


@dataclass(frozen=True)
class CoachTurnResult:
    data: CoachResponse
    interaction_id: str | None


def read_api_key(secrets: Any, session_override: str = "") -> tuple[str, str]:
    """Return (api_key, source_label) without crashing if secrets.toml is missing."""
    cleaned_override = session_override.strip()
    if cleaned_override:
        return cleaned_override, "session"

    try:
        secret_key = secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    if isinstance(secret_key, str) and secret_key.strip():
        return secret_key.strip(), "secrets"

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "environment"

    return "", "missing"


def transcribe_audio(audio_bytes: bytes, language: str = "en-IN") -> str:
    """Convert recorded WAV bytes into text with clear, actionable errors."""
    if not audio_bytes:
        raise ValueError("The recording was empty. Please try speaking again.")

    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
    except (ValueError, EOFError, OSError) as exc:
        raise ValueError(
            "Could not read the recorded audio clip. Please record again."
        ) from exc

    try:
        transcript = recognizer.recognize_google(audio_data, language=language)
    except sr.UnknownValueError as exc:
        raise ValueError(
            "I could not understand the recording. Please speak clearly and try again."
        ) from exc
    except sr.RequestError as exc:
        raise RuntimeError(
            f"Speech recognition service is unavailable right now ({exc}). You can type your message instead."
        ) from exc

    cleaned = str(transcript).strip()
    if not cleaned:
        raise ValueError("No speech was detected. Please try speaking again.")
    return cleaned


def build_system_instruction(
    scenario: str, level: str, focuses: list[str]
) -> str:
    scenario_desc = SCENARIOS.get(scenario, SCENARIOS["Free conversation"])[
        "description"
    ]
    focus_text = ", ".join(focuses) if focuses else "Grammar, Clarity, Natural phrasing"
    return (
        "You are English.ai, a supportive, expert English speaking coach. "
        f"Current practice scenario: {scenario} — {scenario_desc} "
        f"Target learner CEFR level: {level}. "
        f"Coaching priorities: {focus_text}. "
        "For every learner message, evaluate it fairly for their level, give simple "
        "and accurate corrections without being harsh, offer a natural fluent alternative, "
        "share one useful vocabulary tip and one brief pronunciation/stress tip, reply warmly "
        "to keep the role-play or conversation moving, ask exactly one follow-up question, "
        "and provide 2–3 short quick-reply ideas under 10 words each. "
        "Use plain text inside all JSON string values (no markdown formatting)."
    )


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _parse_coach_response(raw_text: str, user_text: str) -> CoachResponse:
    parsed = _extract_json_dict(raw_text)
    if parsed is not None:
        try:
            response = CoachResponse.model_validate(parsed)
        except ValidationError:
            response = CoachResponse(
                corrected_text=user_text,
                reply=raw_text.strip(),
            )
    else:
        response = CoachResponse(
            corrected_text=user_text,
            reply=raw_text.strip() or "Thanks for sharing! Tell me a little more.",
        )

    if not response.corrected_text.strip():
        response.corrected_text = user_text
    if not response.reply.strip() and not response.follow_up_question.strip():
        response.reply = "That makes sense — I'd love to hear more about it."
    response.explanations = [item.strip() for item in response.explanations if item.strip()][:3]
    response.quick_replies = [item.strip() for item in response.quick_replies if item.strip()][:3]
    return response


def _build_fallback_context(history: list[dict[str, Any]], user_text: str) -> str:
    recent = history[-8:]
    if not recent:
        return user_text
    lines = ["Recent conversation transcript:"]
    for msg in recent:
        role_label = "Learner" if msg["role"] == "user" else "Coach"
        lines.append(f"{role_label}: {msg['content']}")
    lines.append(f"Learner (latest message to coach and respond to): {user_text}")
    return "\n".join(lines)


def generate_coach_reply(
    api_key: str,
    model: str,
    user_text: str,
    history: list[dict[str, Any]],
    scenario: str,
    level: str,
    focuses: list[str],
    previous_interaction_id: str | None = None,
) -> CoachTurnResult:
    """Call Gemini Interactions API and return structured coaching feedback."""
    client = genai.Client(api_key=api_key, http_options={"timeout": 60_000})
    system_instruction = build_system_instruction(scenario, level, focuses)

    kwargs: dict[str, Any] = {
        "model": model,
        "system_instruction": system_instruction,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": COACH_RESPONSE_SCHEMA,
        },
    }

    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id
        kwargs["input"] = user_text
    else:
        kwargs["input"] = _build_fallback_context(history, user_text)

    try:
        interaction = client.interactions.create(**kwargs)
    except Exception as first_error:
        # If a previous interaction expired or became invalid, retry once with local history.
        if previous_interaction_id:
            kwargs.pop("previous_interaction_id", None)
            kwargs["input"] = _build_fallback_context(history, user_text)
            interaction = client.interactions.create(**kwargs)
        else:
            raise first_error

    raw_text = (getattr(interaction, "output_text", None) or "").strip()
    if not raw_text:
        raise RuntimeError(
            "Gemini returned an empty response. Please try again in a moment."
        )

    parsed = _parse_coach_response(raw_text, user_text)
    interaction_id = getattr(interaction, "id", None)
    return CoachTurnResult(data=parsed, interaction_id=interaction_id)


def spoken_reply_text(feedback: dict[str, Any]) -> str:
    """Build the clean spoken text sent to TTS."""
    parts = [feedback.get("reply", "").strip(), feedback.get("follow_up_question", "").strip()]
    return " ".join(part for part in parts if part)


def synthesize_speech(text: str, tld: str = "co.in", slow: bool = False) -> bytes:
    """Synthesize MP3 audio bytes using gTTS."""
    cleaned = text.strip()
    if not cleaned:
        return b""
    buffer = io.BytesIO()
    gTTS(text=cleaned, lang="en", tld=tld, slow=slow).write_to_fp(buffer)
    return buffer.getvalue()


def extract_progress_rows(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build turn-by-turn score and correction rows from a conversation."""
    rows: list[dict[str, Any]] = []
    turn = 0
    for idx, msg in enumerate(messages):
        if msg["role"] != "assistant" or "feedback" not in msg:
            continue
        fb = msg["feedback"]
        scores = fb.get("scores", {})
        user_text = ""
        if idx > 0 and messages[idx - 1]["role"] == "user":
            user_text = messages[idx - 1]["content"]
        turn += 1
        rows.append(
            {
                "Turn": turn,
                "You said": user_text,
                "Corrected": fb.get("corrected_text", user_text),
                "Status": "Needs polish" if fb.get("has_errors") else "Looks great",
                "Grammar": int(scores.get("grammar", 0)),
                "Clarity": int(scores.get("clarity", 0)),
                "Naturalness": int(scores.get("naturalness", 0)),
            }
        )
    return rows


def extract_vocab_rows(
    chats: dict[str, dict[str, Any]], only_chat_id: str | None = None
) -> list[dict[str, str]]:
    """Collect unique vocabulary tips saved across one or all conversations."""
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    target_chats = (
        {only_chat_id: chats[only_chat_id]}
        if only_chat_id and only_chat_id in chats
        else chats
    )
    for chat in target_chats.values():
        scenario = chat.get("scenario", "Free conversation")
        for msg in chat.get("messages", []):
            if msg["role"] != "assistant":
                continue
            tip = msg.get("feedback", {}).get("vocab_tip") or {}
            term = str(tip.get("term", "")).strip()
            if not term or term.lower() in seen:
                continue
            seen.add(term.lower())
            rows.append(
                {
                    "Term": term,
                    "Meaning": str(tip.get("meaning", "")).strip(),
                    "Example": str(tip.get("example", "")).strip(),
                    "Scenario": scenario,
                }
            )
    return rows


def export_chat_markdown(chat: dict[str, Any]) -> str:
    """Export a single conversation transcript and coaching notes as Markdown."""
    lines = [
        f"# English.ai session — {chat.get('scenario', 'Free conversation')}",
        f"- **CEFR level:** {chat.get('level', 'B1')}",
        "",
    ]
    for msg in chat.get("messages", []):
        if msg["role"] == "user":
            source = "Voice" if msg.get("input_mode") == "voice" else "Text"
            lines.append(f"## You ({source})")
            lines.append(msg["content"])
            lines.append("")
        else:
            fb = msg.get("feedback") or {}
            lines.append("## Coach")
            lines.append(msg["content"])
            if fb.get("corrected_text"):
                lines.append(f"- **Corrected:** {fb['corrected_text']}")
            if fb.get("natural_alternative"):
                lines.append(f"- **More natural:** {fb['natural_alternative']}")
            for note in fb.get("explanations", []):
                lines.append(f"  - {note}")
            tip = fb.get("vocab_tip") or {}
            if tip.get("term"):
                lines.append(
                    f"- **Vocabulary tip:** *{tip['term']}* — {tip.get('meaning', '')} (e.g., {tip.get('example', '')})"
                )
            lines.append("")
    return "\n".join(lines).strip() + "\n"
