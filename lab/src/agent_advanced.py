
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    PROFILE_FIELDS,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline

        self.profile_store = UserProfileStore(
            self.config.state_dir / "profiles"
        )

        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )

        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(
        self,
        user_id: str,
        thread_id: str,
        message: str,
    ) -> dict[str, Any]:
        """TODO CP3: route between offline mode and live mode.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        return self._reply_offline(
            user_id, thread_id, message
        )

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _read_profile_facts(self, user_id: str) -> dict[str, str]:
        """Read structured facts from the persistent markdown profile."""

        profile = self.profile_store.read_text(user_id)
        facts: dict[str, str] = {}

        for line in profile.splitlines():
            line = line.strip().removeprefix("- ")

            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()

            if key in PROFILE_FIELDS and value:
                facts[key] = value

        return facts

    def _persist_profile_updates(
        self,
        user_id: str,
        updates: dict[str, str],
    ) -> None:
        """Merge new stable facts into User.md."""

        if not updates:
            return

        original = self.profile_store.read_text(user_id)
        facts = self._read_profile_facts(user_id)

        # New facts replace outdated facts.
        facts.update({
            key: value
            for key, value in updates.items()
            if key in PROFILE_FIELDS and value.strip()
        })

        # Preserve other existing markdown content.
        extra_lines = []

        for line in original.splitlines():
            clean = line.strip().removeprefix("- ")
            key = clean.split(":", 1)[0].strip()

            if key in PROFILE_FIELDS:
                continue

            if clean == "# User Profile":
                continue

            if line.strip():
                extra_lines.append(line)

        lines = ["# User Profile", ""]

        for key in PROFILE_FIELDS:
            if key in facts:
                lines.append(f"- {key}: {facts[key]}")

        if extra_lines:
            lines.extend(["", *extra_lines])

        updated = "\n".join(lines) + "\n"

        if updated != original:
            self.profile_store.write_text(user_id, updated)

    def _reply_offline(
        self,
        user_id: str,
        thread_id: str,
        message: str,
    ) -> dict[str, Any]:
        """TODO CP3: implement the deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        # 1. Extract stable information.
        updates = extract_profile_updates(message)

        # 2. Persist profile facts.
        self._persist_profile_updates(user_id, updates)

        # 3. Append the current user message.
        self.compact_memory.append(
            thread_id, "user", message
        )

        # 4. Estimate prompt context before generating the reply.
        prompt_tokens = self._estimate_prompt_context_tokens(
            user_id, thread_id
        )

        self.thread_prompt_tokens[thread_id] = (
            self.prompt_token_usage(thread_id)
            + prompt_tokens
        )

        # 5. Generate a deterministic memory-based response.
        response = self._offline_response(
            user_id, thread_id, message
        )

        # 6. Store the reply and update token counters.
        self.compact_memory.append(
            thread_id, "assistant", response
        )

        self.thread_tokens[thread_id] = (
            self.token_usage(thread_id)
            + estimate_tokens(message)
            + estimate_tokens(response)
        )

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(
        self,
        user_id: str,
        thread_id: str,
    ) -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(thread_id)

        total = estimate_tokens(profile)
        total += estimate_tokens(context["summary"])

        total += sum(
            estimate_tokens(item["content"])
            for item in context["messages"]
        )

        return total

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
    ) -> str:
        """TODO CP3: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        query = normalize_text(message).casefold()

        context = self.compact_memory.context(thread_id)
        facts: dict[str, str] = {}

        # Recall stable facts from compacted history.
        for line in context["summary"].splitlines():
            if ":" in line:
                key, value = line.split(":", 1)

                if key in PROFILE_FIELDS:
                    facts[key] = value.strip()

        # Recall facts from recent user messages.
        for item in context["messages"]:
            if item["role"] == "user":
                facts.update(
                    extract_profile_updates(item["content"])
                )

        # Persistent profile takes priority over outdated history.
        facts.update(self._read_profile_facts(user_id))

        recall_request = (
            "?" in query
            or any(marker in query for marker in (
                "nhắc lại",
                "tóm tắt",
                "còn nhớ",
                "cho mình biết",
            ))
        )

        if not recall_request:
            return "Mình đã hiểu thông tin bạn chia sẻ."

        field_keywords = {
            "name": (
                "tên",
            ),
            "location": (
                "ở đâu",
                "nơi ở",
                "nơi mình",
                "đang sống",
                "sống ở",
                "đang ở",
            ),
            "profession": (
                "nghề",
                "công việc",
                "làm gì",
                "nghề nghiệp",
            ),
            "response_style": (
                "style",
                "phong cách",
                "trả lời",
                "trình bày",
            ),
            "interests": (
                "quan tâm",
                "kỹ thuật",
                "chủ đề",
                "thích gì",
            ),
            "favorite_drink": (
                "đồ uống",
                "uống gì",
            ),
            "favorite_food": (
                "món ăn",
                "ăn gì",
            ),
            "pet": (
                "thú cưng",
                "nuôi con",
                "nuôi gì",
            ),
        }

        recalled = []

        for key, keywords in field_keywords.items():
            if any(word in query for word in keywords):
                if key in facts:
                    recalled.append(
                        f"{PROFILE_FIELDS[key]}: {facts[key]}"
                    )

        if recalled:
            return "; ".join(recalled) + "."

        return "Mình chưa có thông tin đó trong bộ nhớ."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
