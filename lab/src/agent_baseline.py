from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from vi_text import normalize_text
from model_provider import build_chat_model, message_text, input_tokens_from_usage


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        # TODO CP2: return cumulative agent token count for one thread.
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        # TODO CP2: estimate how much prompt context this baseline kept processing.
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        session.prompt_tokens_processed += prompt_tokens
        facts = {}
        for item in session.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))
        query = normalize_text(message).casefold()
        field_keywords = {
            "name": ("tên",),
            "location": ("ở đâu", "sống ở", "nơi ở", "đang sống"),
            "profession": ("nghề", "công việc", "làm gì"),
            "response_style": ("phong cách", "trả lời"),
            "interests": ("quan tâm", "kỹ thuật", "chủ đề", "thích gì"),
            "favorite_drink": ("đồ uống", "uống gì"),
            "favorite_food": ("món ăn", "ăn gì"),
            "pet": ("thú cưng", "nuôi con"),
        }
        response = "Mình đã hiểu thông tin bạn chia sẻ."
        if "?" in query:
            recalled = [facts[key] for key, words in field_keywords.items()
                        if key in facts and any(word in query for word in words)]
            response = ("Theo thông tin bạn chia sẻ: " + "; ".join(recalled)
                        if recalled else "Mình chưa có thông tin đó trong cuộc hội thoại này.")
        mode = "offline"
        provider_input_tokens = None
        if self.langchain_agent is not None:
            messages = [("system", "Trả lời bằng tiếng Việt. Chỉ dùng thông tin trong cuộc hội thoại này; nếu không biết, hãy nói không biết.")]
            messages.extend(("human" if item["role"] == "user" else "ai", item["content"]) for item in session.messages)
            result = self.langchain_agent.invoke(messages)
            response = message_text(result)
            if not response.strip():
                raise RuntimeError("Empty live model response")
            provider_input_tokens = input_tokens_from_usage([result])
            mode = "live"
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens,
                "provider_input_tokens": provider_input_tokens, "mode": mode}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        return build_chat_model(self.config.model)
