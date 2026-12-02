from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from vi_text import normalize_text, split_sentences, find_known_locations

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """
    text = text.strip()

    if not text:
        return 0

    return (len(text) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # TODO CP1: slugify or sanitize the user id before building the file path.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", user_id):
            raise ValueError("Invalid user ID")

        root = self.root_dir.resolve()
        path = (root / user_id / "User.md").resolve()

        if not path.is_relative_to(root):
            raise ValueError("Invalid profile path")

        return path

    def read_text(self, user_id: str) -> str:
        # TODO CP1: return file content or an empty default markdown profile.
        path = self.path_for(user_id)

        if not path.exists():
            return ""

        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        # TODO CP1: write markdown to disk and return the file path.
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(content, encoding="utf-8")

        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        # TODO CP1: replace one occurrence inside User.md and return whether it changed.
        content = self.read_text(user_id)

        if not search_text or search_text not in content:
            return False

        updated = content.replace(search_text, replacement, 1)

        if updated == content:
            return False

        self.write_text(user_id, updated)

        return True

    def file_size(self, user_id: str) -> int:
        # TODO CP1: return the current file size in bytes.
        path = self.path_for(user_id)

        return path.stat().st_size if path.exists() else 0


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    facts: dict[str, str] = {}

    for sentence in split_sentences(message):
        text = normalize_text(sentence)
        lower = text.casefold()

        # Ignore questions and hypothetical statements
        if "?" in text or lower.startswith(
            ("nếu ", "giả sử ", "liệu ")
        ):
            continue

        # Ignore misleading information
        if any(marker in lower for marker in (
            "chỉ là câu đùa",
            "chỉ là nơi đi họp",
            "chỉ nói đùa",
        )):
            stable_fact = re.search(
                r"nghề của mình vẫn là\s+([^.!?,;]+)",
                text,
                re.IGNORECASE,
            )

            if stable_fact:
                facts["profession"] = stable_fact.group(1).strip()

            continue

        # Name
        match = re.search(
            r"(?:mình|tôi|em)\s+tên\s+là\s+([^.!?]+)",
            text,
            re.IGNORECASE,
        )
        if match:
            facts["name"] = match.group(1).strip()

        # Current location
        locations = find_known_locations(text)

        for location, position in locations:
            prefix = lower[:position]

            if re.search(
                r"(?:không còn|không sống|không ở)"
                r"[^,;]*$",
                prefix,
            ) and not re.search(
                r"(?:giờ|chuyển sang|hiện tại)[^,;]*$",
                prefix,
            ):
                continue

            if re.search(
                r"(?:mình|tôi|em)\s+"
                r"(?:(?:đang|vẫn|chuyển sang)\s+)*"
                r"(?:sống\s+)?ở\s*$",
                prefix,
            ):
                facts["location"] = location

        # Explicit location correction
        correction = re.search(
            r"(?:giờ|hiện tại|bây giờ)\s+"
            r"(?:(?:mình|tôi|em)\s+)?"
            r"chuyển sang\s+(?:sống\s+)?ở\s+([^.!?,;]+)",
            text,
            re.IGNORECASE,
        )

        if correction:
            facts["location"] = correction.group(1).strip()

        # Current profession
        match = re.search(
            r"(?:giờ\s+(?:mình\s+)?chuyển sang\s+"
            r"(?!sống\b|ở\b)|"
            r"mình\s+(?:đang\s+)?làm\s+|"
            r"tôi\s+(?:đang\s+)?làm\s+|"
            r"nghề của mình vẫn là\s+)"
            r"([^.!?,]+)",
            text,
            re.IGNORECASE,
        )

        if match:
            value = match.group(1).strip()

            value = re.split(
                r"\s+(?:chứ không|cho startup|nữa)",
                value,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()

            if value and not re.match(
                r"^(?:sống|ở)\b",
                value,
                re.IGNORECASE,
            ):
                facts["profession"] = value

        # Favorite drink
        match = re.search(
            r"đồ uống yêu thích\s+là\s+([^.!?]+)",
            text,
            re.IGNORECASE,
        )
        if match:
            facts["favorite_drink"] = match.group(1).strip()

        # Favorite food
        match = re.search(
            r"món ăn yêu thích\s+là\s+([^.!?]+)",
            text,
            re.IGNORECASE,
        )
        if match:
            facts["favorite_food"] = match.group(1).strip()

        # Pet
        match = re.search(
            r"(?:mình|tôi)\s+nuôi\s+([^.!?]+)",
            text,
            re.IGNORECASE,
        )
        if match:
            facts["pet"] = match.group(1).strip()

        # Response style
        if "trả lời" in lower and "ngắn gọn" in lower:
            facts["response_style"] = "ngắn gọn"

            if "bullet" in lower:
                facts["response_style"] += ", có bullet"

            if "ví dụ" in lower:
                facts["response_style"] += ", có ví dụ thực tế"

        # Technical interests
        if any(marker in lower for marker in (
            "mình thích",
            "mình vẫn thích",
            "mình đang quan tâm",
        )):
            keywords = []

            for keyword in ("Python", "AI", "RAG", "MLOps"):
                if re.search(
                    rf"\b{keyword}\b",
                    text,
                    re.IGNORECASE,
                ):
                    keywords.append(keyword)

            if keywords:
                facts["interests"] = ", ".join(keywords)

    return facts



def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []

    for message in messages:
        content = message.get("content", "").strip()
        role = message.get("role", "")

        if not content:
            continue

        if role == "user":
            facts.update(extract_profile_updates(content))

        # Keep a short version of older messages.
        short_content = " ".join(content.split())[:100]

        if short_content not in notes:
            notes.append(short_content)

    summary_lines = [
        f"{key}: {value}"
        for key, value in facts.items()
    ]

    if max_items > 0:
        summary_lines.extend(notes[-max_items:])

    return "\n".join(summary_lines)


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        # TODO CP1:
        # 1. create thread state if missing
        # 2. append the new message
        # 3. trigger compaction if needed

        thread = self.state.setdefault(
            thread_id,
            {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
                "notes": [],
            },
        )

        thread["messages"].append({
            "role": role,
            "content": content,
        })

        messages = thread["messages"]

        total_tokens = estimate_tokens(thread["summary"])

        total_tokens += sum(
            estimate_tokens(message["content"])
            for message in messages
        )

        keep = max(0, self.keep_messages)

        if (
            total_tokens > self.threshold_tokens
            and len(messages) > keep
        ):
            cutoff = len(messages) - keep

            older_messages = messages[:cutoff]
            recent_messages = messages[cutoff:]

            for message in older_messages:
                if message["role"] == "user":
                    thread["facts"].update(
                        extract_profile_updates(
                            message["content"]
                        )
                    )

            new_summary = summarize_messages(
                older_messages,
                max_items=3,
            )

            for line in new_summary.splitlines():
                if line not in thread["notes"]:
                    thread["notes"].append(line)

            # Keep the summary from growing forever.
            thread["notes"] = thread["notes"][-6:]

            fact_lines = [
                f"{key}: {value}"
                for key, value in thread["facts"].items()
            ]

            fact_keys = tuple(
                f"{key}:" for key in thread["facts"]
            )

            note_lines = [
                note
                for note in thread["notes"]
                if not note.startswith(fact_keys)
            ]

            thread["summary"] = "\n".join(
                fact_lines + note_lines
            )

            thread["messages"] = recent_messages
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        # TODO CP1: return per-thread state with keys like messages, summary, compactions.

        thread = self.state.get(thread_id)

        if thread is None:
            return {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }

        return {
            "messages": [
                dict(message)
                for message in thread["messages"]
            ],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        # TODO CP1: return number of compactions for this thread.

        return self.context(thread_id)["compactions"]

