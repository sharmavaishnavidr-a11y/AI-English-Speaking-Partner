"""English.ai — AI English speaking coach built with Streamlit."""

from __future__ import annotations

import uuid
from typing import Any

import pandas as pd
import streamlit as st

from coach import (
    ACCENTS,
    CEFR_LEVELS,
    COACHING_FOCUSES,
    MODELS,
    SCENARIOS,
    export_chat_markdown,
    extract_progress_rows,
    extract_vocab_rows,
    generate_coach_reply,
    read_api_key,
    spoken_reply_text,
    synthesize_speech,
    transcribe_audio,
)


st.set_page_config(
    page_title="English.ai — Speaking coach",
    page_icon=":material/record_voice_over:",
    layout="wide",
)


@st.cache_data(max_entries=120, show_spinner=False)
def cached_tts(text: str, tld: str, slow: bool) -> bytes:
    return synthesize_speech(text, tld=tld, slow=slow)


def init_state() -> None:
    if "chats" not in st.session_state:
        first_id = uuid.uuid4().hex
        st.session_state.chats = {
            first_id: {
                "title": "New session",
                "scenario": "Free conversation",
                "level": "B1",
                "messages": [],
                "interaction_id": None,
                "context_signature": None,
            }
        }
        st.session_state.active_chat_id = first_id
    st.session_state.setdefault("autoplay_msg_id", None)
    st.session_state.setdefault("retry_requested", False)
    st.session_state.setdefault("session_api_key", "")


def create_new_chat(scenario: str, level: str) -> None:
    chats: dict[str, dict[str, Any]] = st.session_state.chats
    active = chats[st.session_state.active_chat_id]
    if not active["messages"]:
        active["scenario"] = scenario
        active["level"] = level
        st.session_state.autoplay_msg_id = None
        return
    chat_id = uuid.uuid4().hex
    chats[chat_id] = {
        "title": "New session",
        "scenario": scenario,
        "level": level,
        "messages": [],
        "interaction_id": None,
        "context_signature": None,
    }
    st.session_state.active_chat_id = chat_id
    st.session_state.autoplay_msg_id = None


def open_chat(chat_id: str) -> None:
    if chat_id in st.session_state.chats:
        target = st.session_state.chats[chat_id]
        st.session_state.active_chat_id = chat_id
        st.session_state.scenario_select = target["scenario"]
        st.session_state.cefr_level = target["level"]
        st.session_state.autoplay_msg_id = None


def delete_chat(chat_id: str) -> None:
    chats: dict[str, dict[str, Any]] = st.session_state.chats
    if chat_id in chats:
        chats.pop(chat_id)
    if not chats:
        new_id = uuid.uuid4().hex
        chats[new_id] = {
            "title": "New session",
            "scenario": "Free conversation",
            "level": "B1",
            "messages": [],
            "interaction_id": None,
            "context_signature": None,
        }
        st.session_state.active_chat_id = new_id
    elif st.session_state.active_chat_id not in chats:
        st.session_state.active_chat_id = list(chats.keys())[-1]
    current = chats[st.session_state.active_chat_id]
    st.session_state.scenario_select = current["scenario"]
    st.session_state.cefr_level = current["level"]
    st.session_state.autoplay_msg_id = None


def request_retry() -> None:
    st.session_state.retry_requested = True


def render_score_badges(scores: dict[str, Any]) -> None:
    grammar = int(scores.get("grammar", 0))
    clarity = int(scores.get("clarity", 0))
    naturalness = int(scores.get("naturalness", 0))
    st.caption(
        f"Grammar **{grammar}/10** · Clarity **{clarity}/10** · Naturalness **{naturalness}/10**"
    )


def render_assistant_message(
    msg: dict[str, Any],
    tld: str,
    slow_tts: bool,
    autoplay_enabled: bool,
) -> None:
    fb = msg.get("feedback") or {}
    has_errors = bool(fb.get("has_errors", False))

    with st.container(horizontal=True, vertical_alignment="center"):
        if has_errors:
            st.badge("Suggestion", icon=":material/edit_note:", color="orange")
        else:
            st.badge("Looks great", icon=":material/check_circle:", color="green")
        if scores := fb.get("scores"):
            render_score_badges(scores)

    reply_text = fb.get("reply", "").strip()
    follow_up = fb.get("follow_up_question", "").strip()
    if reply_text:
        st.markdown(reply_text)
    if follow_up:
        st.markdown(f"**{follow_up}**")
    if not reply_text and not follow_up:
        st.markdown(msg["content"])

    has_notes = any(
        [
            fb.get("corrected_text"),
            fb.get("natural_alternative"),
            fb.get("explanations"),
            (fb.get("vocab_tip") or {}).get("term"),
            fb.get("pronunciation_tip"),
        ]
    )
    if has_notes:
        label = "Coaching notes" if has_errors else "Tips & phrasing"
        with st.status(label, type="compact", state="complete"):
            if has_errors and fb.get("corrected_text"):
                st.markdown(f"**Corrected:** {fb['corrected_text']}")
            if fb.get("natural_alternative"):
                st.markdown(f"**More natural:** {fb['natural_alternative']}")
            explanations = fb.get("explanations") or []
            if explanations:
                st.markdown("**Why:**")
                for item in explanations:
                    st.markdown(f"- {item}")
            tip = fb.get("vocab_tip") or {}
            if tip.get("term"):
                example = f' *"{tip["example"]}"*' if tip.get("example") else ""
                st.markdown(
                    f"**Vocabulary tip:** `{tip['term']}` — {tip.get('meaning', '')}.{example}"
                )
            if fb.get("pronunciation_tip"):
                st.markdown(f"**Speaking tip:** {fb['pronunciation_tip']}")

    audio_text = spoken_reply_text(fb) or msg["content"]
    should_autoplay = (
        autoplay_enabled and st.session_state.autoplay_msg_id == msg["id"]
    )
    try:
        audio_bytes = cached_tts(audio_text, tld=tld, slow=slow_tts)
        if audio_bytes:
            st.audio(
                audio_bytes,
                format="audio/mp3",
                autoplay=should_autoplay,
                alt=f"Spoken reply from English.ai coach: {audio_text[:80]}",
            )
    except Exception:
        st.caption(":material/volume_off: Audio playback is temporarily unavailable.")

    if should_autoplay:
        st.session_state.autoplay_msg_id = None

    st.feedback(
        "thumbs",
        key=f"feedback_{msg['id']}",
        persist_state="session",
    )


def render_progress_tab(active_chat: dict[str, Any]) -> None:
    rows = extract_progress_rows(active_chat["messages"])
    if not rows:
        st.info(
            "Complete at least one speaking or typing turn in the Practice tab to see your score trends and correction log.",
            icon=":material/insights:",
            title="No progress data yet",
        )
        return

    df = pd.DataFrame(rows)
    avg_grammar = df["Grammar"].mean()
    avg_clarity = df["Clarity"].mean()
    avg_natural = df["Naturalness"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Turns practiced", len(df), border=True, height="stretch")
    col2.metric("Avg. grammar", f"{avg_grammar:.1f}/10", border=True, height="stretch")
    col3.metric("Avg. clarity", f"{avg_clarity:.1f}/10", border=True, height="stretch")
    col4.metric(
        "Avg. naturalness", f"{avg_natural:.1f}/10", border=True, height="stretch"
    )

    chart_df = df[["Turn", "Grammar", "Clarity", "Naturalness"]].copy()
    chart_df["Turn"] = chart_df["Turn"].apply(lambda t: f"Turn {t}")
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 36, "right": 20, "top": 40, "bottom": 32},
        "dataset": {"source": chart_df},
        "xAxis": {"type": "category", "name": "Turn"},
        "yAxis": {"type": "value", "min": 1, "max": 10, "name": "Score"},
        "series": [
            {
                "type": "line",
                "name": "Grammar",
                "smooth": True,
                "symbol": "circle",
                "symbolSize": 8,
                "lineStyle": {"type": "solid", "width": 2},
                "encode": {"x": "Turn", "y": "Grammar"},
            },
            {
                "type": "line",
                "name": "Clarity",
                "smooth": True,
                "symbol": "rect",
                "symbolSize": 8,
                "lineStyle": {"type": "dashed", "width": 2},
                "encode": {"x": "Turn", "y": "Clarity"},
            },
            {
                "type": "line",
                "name": "Naturalness",
                "smooth": True,
                "symbol": "triangle",
                "symbolSize": 8,
                "lineStyle": {"type": "dotted", "width": 2},
                "encode": {"x": "Turn", "y": "Naturalness"},
            },
        ],
    }
    with st.card("Score trend", icon=":material/show_chart:"):
        st.echarts_chart(
            option,
            height=300,
            key=f"progress_chart_{st.session_state.active_chat_id}",
            alt=(
                f"Turn-by-turn speaking scores across {len(df)} turns: "
                f"grammar averages {avg_grammar:.1f}, clarity {avg_clarity:.1f}, "
                f"and naturalness {avg_natural:.1f} out of 10."
            ),
        )

    with st.card("Correction log", icon=":material/fact_check:"):
        st.dataframe(
            df,
            hide_index=True,
            width="stretch",
            alt="Turn-by-turn log of what you said, suggested corrections, status, and scores.",
        )


def render_vocab_tab(active_chat: dict[str, Any]) -> None:
    scope = st.segmented_control(
        "Vocabulary scope",
        ["All sessions", "Current session"],
        default="All sessions",
        key="vocab_scope",
    )
    only_id = st.session_state.active_chat_id if scope == "Current session" else None
    vocab_rows = extract_vocab_rows(st.session_state.chats, only_chat_id=only_id)

    if not vocab_rows:
        st.info(
            "Each coaching reply adds a tailored vocabulary tip here automatically.",
            icon=":material/book:",
            title="Vocabulary notebook is empty",
        )
    else:
        vocab_df = pd.DataFrame(vocab_rows)
        st.dataframe(
            vocab_df,
            hide_index=True,
            width="stretch",
            alt=f"Saved vocabulary notebook containing {len(vocab_df)} terms with meanings, examples, and practice scenarios.",
        )
        st.download_button(
            "Download vocabulary (CSV)",
            data=vocab_df.to_csv(index=False).encode("utf-8"),
            file_name="english_ai_vocabulary.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    if active_chat["messages"]:
        st.download_button(
            "Download session transcript (Markdown)",
            data=export_chat_markdown(active_chat).encode("utf-8"),
            file_name="english_ai_session.md",
            mime="text/markdown",
            icon=":material/description:",
        )


init_state()

chats: dict[str, dict[str, Any]] = st.session_state.chats
active_id: str = st.session_state.active_chat_id
active_chat: dict[str, Any] = chats[active_id]

with st.sidebar:
    st.title("English.ai", icon=":material/record_voice_over:")
    st.caption("Voice and text English speaking coach")

    st.button(
        "New session",
        icon=":material/edit_square:",
        width="stretch",
        type="primary",
        on_click=create_new_chat,
        args=(active_chat["scenario"], active_chat["level"]),
    )

    with st.container(gap=None):
        st.caption("Practice settings")
        scenario = st.selectbox(
            "Scenario",
            options=list(SCENARIOS.keys()),
            index=list(SCENARIOS.keys()).index(active_chat["scenario"])
            if active_chat["scenario"] in SCENARIOS
            else 0,
            key="scenario_select",
        )
        level = st.segmented_control(
            "CEFR level",
            options=CEFR_LEVELS,
            default=active_chat["level"] if active_chat["level"] in CEFR_LEVELS else "B1",
            key="cefr_level",
        ) or "B1"
        focuses = st.pills(
            "Coaching focus",
            options=COACHING_FOCUSES,
            default=["Grammar", "Natural phrasing"],
            selection_mode="multi",
            key="coaching_focuses",
        )
        accent_label = st.selectbox(
            "Accent (voice & speech recognition)",
            options=list(ACCENTS.keys()),
            index=0,
            key="accent_select",
        )
        model_id = st.segmented_control(
            "AI model",
            options=list(MODELS.keys()),
            default="gemini-helium",
            format_func=lambda m: MODELS[m],
            key="model_select",
        ) or "gemini-helium"

        autoplay_enabled = st.toggle(
            "Auto-play coach voice",
            value=True,
            key="autoplay_toggle",
        )
        slow_tts = st.toggle(
            "Slower speech playback",
            value=False,
            key="slow_tts_toggle",
        )

    active_chat["scenario"] = scenario
    active_chat["level"] = level
    accent = ACCENTS[accent_label]

    api_key, key_source = read_api_key(
        st.secrets, session_override=st.session_state.session_api_key
    )
    if key_source == "missing":
        with st.expander("API key setup", icon=":material/key:", expanded=True):
            st.caption(
                "Add `GEMINI_API_KEY` to `.streamlit/secrets.toml` or paste one below for this session only."
            )
            st.text_input(
                "Gemini API key",
                type="password",
                key="session_api_key",
                placeholder="Paste your Gemini API key",
            )
            api_key, key_source = read_api_key(
                st.secrets, session_override=st.session_state.session_api_key
            )

    st.space("small")
    st.caption("Recent sessions")
    with st.container(gap=None):
        for chat_id, chat in reversed(chats.items()):
            title = chat.get("title", "New session")
            row_col, del_col = st.columns([5, 1], vertical_alignment="center")
            row_col.button(
                f"**{title}**" if chat_id == active_id else title,
                type="tertiary",
                width="stretch",
                wrap=False,
                key=f"open_chat_{chat_id}",
                on_click=open_chat,
                args=(chat_id,),
            )
            del_col.button(
                "",
                icon=":material/delete:",
                type="tertiary",
                key=f"del_chat_{chat_id}",
                on_click=delete_chat,
                args=(chat_id,),
            )

# Main header
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("AI English speaking coach", icon=":material/forum:")
    st.badge(scenario, icon=":material/theater_comedy:", color="blue")
    st.badge(f"CEFR {level}", icon=":material/school:", color="violet")

st.caption(SCENARIOS[scenario]["description"])

if not api_key:
    st.error(
        "No Gemini API key was found. Add `GEMINI_API_KEY = \"...\"` in `.streamlit/secrets.toml`, "
        "set the `GEMINI_API_KEY` environment variable, or enter a temporary key in the sidebar.",
        icon=":material/key_off:",
        title="API key missing",
    )

practice_tab, progress_tab, vocab_tab = st.tabs(
    [
        ":material/chat: Practice",
        ":material/insights: Progress",
        ":material/book: Vocabulary",
    ],
    key="main_tabs",
    on_change="rerun",
)

new_user_text: str | None = None
new_input_mode: str = "text"
retrying = False

if practice_tab.open:
    history = active_chat["messages"]
    stopped = bool(history) and history[-1]["role"] == "user"
    if stopped and st.session_state.retry_requested:
        st.session_state.retry_requested = False
        new_user_text = history[-1]["content"]
        new_input_mode = history[-1].get("input_mode", "text")
        retrying = True

    if not history and api_key:
        starters_slot = st.empty()
        with starters_slot.container(border=True):
            st.markdown("**Try a starter prompt**")
            picked_starter = st.pills(
                "Starter prompts",
                options=SCENARIOS[scenario]["starters"],
                label_visibility="collapsed",
                key=f"starters_{active_id}",
            )
            if picked_starter:
                starters_slot.empty()
                new_user_text = picked_starter
                new_input_mode = "text"

    for msg in history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                if msg.get("input_mode") == "voice":
                    st.caption(":material/mic: Voice transcript")
                st.markdown(msg["content"])
            else:
                render_assistant_message(
                    msg,
                    tld=accent["tld"],
                    slow_tts=slow_tts,
                    autoplay_enabled=autoplay_enabled,
                )

    if stopped and not retrying and not new_user_text:
        with st.chat_message("assistant"):
            st.caption("This turn did not receive a coaching reply.")
            st.button(
                "Try again",
                icon=":material/refresh:",
                type="tertiary",
                on_click=request_retry,
                key=f"retry_{active_id}",
            )

    # Quick-reply ideas for the latest assistant message
    latest_quick_replies: list[str] = []
    if history and history[-1]["role"] == "assistant":
        latest_quick_replies = history[-1].get("feedback", {}).get("quick_replies") or []

    quick_slot = st.empty()
    if latest_quick_replies and api_key and not new_user_text:
        qr_key = f"quick_reply_{history[-1]['id']}"
        with quick_slot.container():
            picked_qr = st.pills(
                "Suggested replies",
                options=latest_quick_replies,
                label_visibility="collapsed",
                wrap=False,
                key=qr_key,
            )
            if picked_qr:
                quick_slot.empty()
                new_user_text = picked_qr
                new_input_mode = "text"

    chat_value = st.chat_input(
        "Speak with the microphone or type your message in English...",
        accept_audio=True,
        audio_sample_rate=16000,
        submit_mode="disable",
        disabled=not bool(api_key),
        key="main_chat_input",
    )

    if chat_value:
        audio_file = getattr(chat_value, "audio", None)
        typed_text = (getattr(chat_value, "text", "") or "").strip()
        if audio_file:
            with st.status("Transcribing your voice...", type="compact", state="running") as status:
                try:
                    transcript = transcribe_audio(
                        audio_file.getvalue(),
                        language=accent["stt"],
                    )
                    status.update(label="Transcribed your voice", state="complete")
                except (ValueError, RuntimeError) as exc:
                    status.update(label="Could not transcribe audio", state="error")
                    st.warning(str(exc), icon=":material/mic_off:")
                    st.stop()
            new_user_text = f"{typed_text} {transcript}".strip() if typed_text else transcript
            new_input_mode = "voice"
        elif typed_text:
            new_user_text = typed_text
            new_input_mode = "text"

    if new_user_text:
        if not retrying:
            user_msg = {
                "id": uuid.uuid4().hex,
                "role": "user",
                "content": new_user_text,
                "input_mode": new_input_mode,
            }
            history.append(user_msg)
            if active_chat["title"] == "New session":
                active_chat["title"] = (
                    new_user_text[:38].rstrip() + "…"
                    if len(new_user_text) > 40
                    else new_user_text
                )
            # Move active session to the end so recent sessions stay sorted.
            chats[active_id] = chats.pop(active_id)
            with st.chat_message("user"):
                if new_input_mode == "voice":
                    st.caption(":material/mic: Voice transcript")
                st.markdown(new_user_text)

        context_sig = (scenario, level, tuple(sorted(focuses or [])), model_id)
        prev_id = (
            active_chat.get("interaction_id")
            if active_chat.get("context_signature") == context_sig
            else None
        )

        with st.chat_message("assistant"):
            with st.status(
                ":shimmer[Analyzing your English and preparing feedback...]",
                type="compact",
                state="running",
            ) as status:
                try:
                    result = generate_coach_reply(
                        api_key=api_key,
                        model=model_id,
                        user_text=new_user_text,
                        history=history[:-1],
                        scenario=scenario,
                        level=level,
                        focuses=list(focuses or []),
                        previous_interaction_id=prev_id,
                    )
                    status.update(label="Feedback ready", state="complete")
                except Exception as exc:
                    status.update(label="Reply failed", state="error")
                    st.error(
                        f"Could not get a response from Gemini: {exc}",
                        icon=":material/error:",
                        title="Coach reply failed",
                    )
                    st.stop()

        fb_dict = result.data.model_dump()
        assistant_msg_id = uuid.uuid4().hex
        assistant_msg = {
            "id": assistant_msg_id,
            "role": "assistant",
            "content": spoken_reply_text(fb_dict),
            "feedback": fb_dict,
        }
        history.append(assistant_msg)
        active_chat["interaction_id"] = result.interaction_id
        active_chat["context_signature"] = context_sig
        st.session_state.autoplay_msg_id = assistant_msg_id
        st.rerun()

if progress_tab.open:
    render_progress_tab(active_chat)

if vocab_tab.open:
    render_vocab_tab(active_chat)
