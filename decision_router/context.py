"""Normalise chat / responses / anthropic requests and build a compact routing state.

Long agent conversations (Codex, Claude Code) are dominated by harness text: system prompts,
AGENTS.md, environment blocks and large tool outputs. None of that says anything about how hard the
*current* request is, and it would blow the 32K window of the decision model. This module keeps only
what matters for routing:

- the current user request (head + tail when very long, harness blocks removed),
- a few earlier user requests (to resolve "it" / "继续" / "do the same for X"),
- an excerpt of the last assistant reply (answers to its questions, "方案二" style references),
- cheap structural statistics (turns, tool calls, recent errors, images, context size).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import StateConfig

# Blocks injected by agent harnesses inside user-role messages. Their content is not the user's request.
HARNESS_TAGS = (
    "environment_context",
    "turn_aborted",
    "user_instructions",
    "system-reminder",
    "ide_opened_file",
    "ide_selection",
    "local-command-stdout",
    "local-command-stderr",
    "command-name",
    "command-message",
    "command-args",
    "codex_apps_client_time_context",
    "app-context",
    "permissions instructions",
    "INSTRUCTIONS",
    "user_shell_command",
    "subagent_notification",
    "pasted_content",
)
_HARNESS_BLOCK_RE = re.compile(
    r"<(?P<tag>" + "|".join(re.escape(t) for t in HARNESS_TAGS) + r")(?:\s[^>]*)?>.*?</(?P=tag)>",
    re.S | re.I,
)
_UNCLOSED_HARNESS_RE = re.compile(
    r"^\s*<(?:" + "|".join(re.escape(t) for t in HARNESS_TAGS) + r")(?:\s[^>]*)?>", re.I
)
_AGENTS_MD_RE = re.compile(r"^\s*# AGENTS\.md instructions for .*", re.S)
# Codex desktop wraps the real request after a context header.
_MY_REQUEST_RE = re.compile(r"^##\s*My request(?: for Codex)?:\s*$", re.M | re.I)
_QUESTION_REPLY_RE = re.compile(
    r"<send_user_message_question_reply>(.*?)</send_user_message_question_reply>", re.S | re.I
)
_IMAGE_ATTACHMENT_RE = re.compile(r"Image attachment:\s*true", re.I)
_ERROR_RE = re.compile(
    r"(Traceback \(most recent call last\)|\bError\b|\bERROR\b|\bFAILED\b|\bfailed\b|exit code:? [1-9]"
    r"|Exception\b|panicked at|AssertionError|SyntaxError|command not found|No such file|编译失败|报错)",
)
_CJK_RE = re.compile(r"[　-鿿가-힯＀-￯]")


@dataclass
class Event:
    kind: str  # user | assistant | tool_call | tool_result | system | reasoning | other
    text: str = ""
    name: str | None = None
    images: int = 0
    harness_only: bool = False  # user message made only of harness blocks


@dataclass
class ConversationView:
    events: list[Event]
    client: str
    approx_context_tokens: int
    user_turns: list[Event] = field(default_factory=list)

    @property
    def last_event(self) -> Event | None:
        return self.events[-1] if self.events else None

    @property
    def is_new_user_turn(self) -> bool:
        """True when the newest non-harness item is a real user message (not a tool-loop continuation)."""
        for event in reversed(self.events):
            if event.kind in ("system", "reasoning", "other"):
                continue
            if event.kind == "user" and event.harness_only:
                continue
            return event.kind == "user"
        return False

    @property
    def current_request(self) -> Event | None:
        return self.user_turns[-1] if self.user_turns else None

    @property
    def previous_user_turns(self) -> list[Event]:
        return self.user_turns[:-1]

    def tool_calls(self) -> list[Event]:
        return [e for e in self.events if e.kind == "tool_call"]

    def tool_calls_since_last_user(self) -> int:
        n = 0
        for event in reversed(self.events):
            if event.kind == "user" and not event.harness_only:
                break
            if event.kind == "tool_call":
                n += 1
        return n

    def last_assistant_text(self) -> str:
        for event in reversed(self.events[:-1] if self.is_new_user_turn else self.events):
            if event.kind == "assistant" and event.text.strip():
                return event.text
        return ""

    def recent_tool_errors(self, last_n: int = 8) -> tuple[int, str]:
        results = [e for e in self.events if e.kind == "tool_result"][-last_n:]
        errors = [e for e in results if _ERROR_RE.search(e.text or "")]
        excerpt = ""
        if errors:
            text = errors[-1].text.strip()
            match = _ERROR_RE.search(text)
            start = max(0, (match.start() if match else 0) - 80)
            excerpt = text[start : start + 240]
        return len(errors), excerpt


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    return int(cjk * 0.9 + (len(text) - cjk) / 4) + 1


def _content_text_and_images(content: Any) -> tuple[str, int]:
    if content is None:
        return "", 0
    if isinstance(content, str):
        return content, 0
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return str(content), 0
    texts: list[str] = []
    images = 0
    for part in content:
        if isinstance(part, str):
            texts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type", "")
        if ptype in ("text", "input_text", "output_text"):
            texts.append(str(part.get("text") or ""))
        elif ptype in ("image_url", "input_image", "image"):
            images += 1
        elif ptype in ("input_file", "file", "document"):
            texts.append("[file attachment]")
        elif ptype == "refusal":
            texts.append(str(part.get("refusal") or ""))
    return "\n".join(t for t in texts if t), images


def clean_user_text(text: str) -> tuple[str, int]:
    """Remove harness blocks; return (real user text, image attachments mentioned)."""
    images = len(_IMAGE_ATTACHMENT_RE.findall(text))
    replies = [m.strip() for m in _QUESTION_REPLY_RE.findall(text)]
    text = _QUESTION_REPLY_RE.sub("", text)
    text = _HARNESS_BLOCK_RE.sub("", text)
    if _AGENTS_MD_RE.match(text) or _UNCLOSED_HARNESS_RE.match(text):
        text = ""
    marker = None
    for marker in _MY_REQUEST_RE.finditer(text):
        pass
    if marker is not None:
        text = text[marker.end() :]
    if replies:
        text = ("\n".join(f"[answer to assistant question] {r}" for r in replies) + "\n" + text).strip()
    return text.strip(), images


def head_tail(text: str, limit: int, head_ratio: float = 0.65) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    head = int(limit * head_ratio)
    tail = max(0, limit - head - 30)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n…[{omitted} chars omitted]…\n{text[-tail:] if tail else ''}".rstrip()


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# normalisation per API surface
# ---------------------------------------------------------------------------


def _user_event(content: Any) -> Event:
    raw, images = _content_text_and_images(content)
    text, mentioned = clean_user_text(raw)
    return Event("user", text, images=images + mentioned, harness_only=not text and not (images + mentioned))


def _events_from_responses_input(items: Any) -> list[Event]:
    if isinstance(items, str):
        return [_user_event(items)]
    if not isinstance(items, list):
        return []
    events: list[Event] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        role = item.get("role")
        if itype in (None, "message") and role:
            if role == "user":
                events.append(_user_event(item.get("content")))
            elif role == "assistant":
                text, _ = _content_text_and_images(item.get("content"))
                events.append(Event("assistant", text))
            else:  # system / developer
                text, _ = _content_text_and_images(item.get("content"))
                events.append(Event("system", text))
        elif itype in ("function_call", "custom_tool_call", "local_shell_call", "web_search_call", "mcp_call",
                       "computer_call", "file_search_call", "code_interpreter_call", "image_generation_call"):
            args = item.get("arguments") if itype == "function_call" else item.get("input", item.get("action"))
            events.append(Event("tool_call", _json_text(args or ""), name=item.get("name") or itype))
        elif itype and itype.endswith("_output"):
            events.append(Event("tool_result", _json_text(item.get("output", ""))))
        elif itype == "reasoning":
            events.append(Event("reasoning"))
        else:
            events.append(Event("other"))
    return events


def _events_from_chat_messages(messages: Any) -> list[Event]:
    if not isinstance(messages, list):
        return []
    events: list[Event] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            # Anthropic-style tool results arrive inside user messages.
            if isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") == "tool_result" for p in content
            ):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "tool_result":
                        inner, _ = _content_text_and_images(part.get("content"))
                        events.append(Event("tool_result", inner))
                rest = [p for p in content if not (isinstance(p, dict) and p.get("type") == "tool_result")]
                if rest:
                    user = _user_event(rest)
                    if not user.harness_only:
                        events.append(user)
                continue
            events.append(_user_event(content))
        elif role == "assistant":
            text, _ = _content_text_and_images(content)
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "tool_use":
                        events.append(Event("tool_call", _json_text(part.get("input", "")), name=part.get("name")))
            if text:
                events.append(Event("assistant", text))
            for call in msg.get("tool_calls") or []:
                fn = (call or {}).get("function") or {}
                events.append(Event("tool_call", str(fn.get("arguments", "")), name=fn.get("name")))
        elif role in ("tool", "function"):
            text, _ = _content_text_and_images(content)
            events.append(Event("tool_result", text))
        elif role in ("system", "developer"):
            text, _ = _content_text_and_images(content)
            events.append(Event("system", text))
    return events


def build_view(data: dict) -> ConversationView:
    """Normalise a proxy request body into a ConversationView."""
    if data.get("input") is not None and data.get("messages") is None:
        events = _events_from_responses_input(data.get("input"))
        client = "responses"
        system_text = str(data.get("instructions") or "")
    else:
        events = _events_from_chat_messages(data.get("messages"))
        client = "chat"
        system = data.get("system")  # anthropic /v1/messages
        system_text = _content_text_and_images(system)[0] if system is not None else ""
        if system is not None:
            client = "anthropic"
    approx = estimate_tokens(system_text) + sum(estimate_tokens(e.text) for e in events)
    approx += 900 * sum(e.images for e in events) + 600 * sum(1 for e in events if e.kind == "reasoning")
    tools = data.get("tools")
    if isinstance(tools, list) and tools:
        approx += estimate_tokens(_json_text(tools))
    user_turns = [e for e in events if e.kind == "user" and not e.harness_only]
    return ConversationView(events=events, client=client, approx_context_tokens=approx, user_turns=user_turns)


# ---------------------------------------------------------------------------
# session identity
# ---------------------------------------------------------------------------

_SESSION_HEADERS = ("x-session-id", "session_id", "session-id", "conversation_id", "x-claude-code-session-id",
                    "x-litellm-session-id")


def _lower_headers(data: dict) -> dict[str, str]:
    headers = ((data.get("proxy_server_request") or {}).get("headers")) or {}
    return {str(k).lower(): str(v) for k, v in headers.items()} if isinstance(headers, dict) else {}


def request_headers(data: dict) -> dict[str, str]:
    return _lower_headers(data)


def session_key(data: dict, view: ConversationView, user_key: str | None = None) -> str:
    """Stable id for the conversation, preferring explicit ids sent by the client."""
    headers = _lower_headers(data)
    explicit = None
    for name in _SESSION_HEADERS:
        if headers.get(name):
            explicit = headers[name]
            break
    if explicit is None:
        explicit = data.get("prompt_cache_key") or None
    if explicit is None:
        for meta_key in ("metadata", "litellm_metadata"):
            meta = data.get(meta_key)
            if isinstance(meta, dict) and meta.get("session_id"):
                explicit = str(meta["session_id"])
                break
    if explicit is not None:
        basis = f"id:{explicit}"
    else:
        first = view.user_turns[0].text[:2000] if view.user_turns else ""
        system = next((e.text[:500] for e in view.events if e.kind == "system"), "")
        basis = f"fp:{data.get('user') or ''}:{system}:{first}"
    return hashlib.sha256(f"{user_key or ''}|{basis}".encode("utf-8", "ignore")).hexdigest()[:24]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# compact routing state for the decision model
# ---------------------------------------------------------------------------


def build_state(view: ConversationView, cfg: StateConfig) -> dict:
    current = view.current_request
    current_text = head_tail(current.text, cfg.current_request_chars) if current else ""
    budget = max(0, cfg.max_state_chars - len(current_text))

    earlier: list[str] = []
    for turn in reversed(view.previous_user_turns[-cfg.max_previous_user_turns :]):
        snippet = head_tail(turn.text, cfg.previous_user_turn_chars)
        if len(snippet) > budget - 400:
            break
        earlier.insert(0, snippet)
        budget -= len(snippet)

    last_assistant = head_tail(view.last_assistant_text(), min(cfg.last_assistant_chars, max(0, budget - 300)), 0.4)
    budget -= len(last_assistant)

    error_count, error_excerpt = view.recent_tool_errors()
    tool_names: list[str] = []
    for event in reversed(view.tool_calls()):
        if event.name and event.name not in tool_names:
            tool_names.append(event.name)
        if len(tool_names) >= 6:
            break

    state: dict[str, Any] = {"current_user_request": current_text or "(no text)"}
    if current and current.images:
        state["current_request_images"] = current.images
    if earlier:
        state["earlier_user_requests_oldest_first"] = earlier
    if last_assistant:
        state["last_assistant_reply_excerpt"] = last_assistant
    state["conversation_stats"] = {
        "user_turns_so_far": len(view.user_turns),
        "tool_calls_so_far": len(view.tool_calls()),
        "recent_tools": tool_names,
        "approx_context_tokens": view.approx_context_tokens,
        "recent_failed_tool_results": error_count,
    }
    if error_excerpt and budget > 300:
        state["last_tool_error_excerpt"] = error_excerpt
    return state
