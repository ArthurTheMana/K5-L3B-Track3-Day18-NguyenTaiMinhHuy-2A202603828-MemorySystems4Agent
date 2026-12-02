from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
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
    return (len(text) + 3) // 4 if text else 0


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
        return path.read_text(encoding="utf-8") if path.exists() else ""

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


def merge_response_style(previous: str, current: str) -> str:
    """Merge compatible preferences, retaining explicit bullet counts."""
    merged: dict[str, str] = {}
    for part in (previous + ", " + current).split(","):
        part = part.strip()
        if not part:
            continue
        lower = part.casefold()
        if "bullet" in lower:
            key = "bullet"
            if re.search(r"\b\d+\s*bullet\b", merged.get(key, "")) and not re.search(r"\b\d+\s*bullet\b", lower):
                continue
        elif any(word in lower for word in ("ngắn gọn", "chi tiết", "dài")):
            key = "length"
        elif "ví dụ" in lower:
            key = "example"
        elif "trade-off" in lower:
            key = "tradeoff"
        else:
            key = lower
        merged[key] = part
    return ", ".join(merged.values())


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
    request = normalize_text(message).casefold()
    if request.startswith(("nhắc lại", "tóm tắt", "cho mình biết", "bạn có nhớ", "hãy nhắc lại")):
        return facts
    for sentence in split_sentences(message):
        text = normalize_text(sentence)
        lower = text.casefold()
        if "?" in text or lower.startswith(("nếu ", "giả sử ", "liệu ")):
            continue
        if any(marker in lower for marker in ("chỉ là câu đùa", "chỉ là nơi đi họp", "chỉ nói đùa")):
            stable_fact = re.search(r"nghề(?:\s+nghiệp)?\s+(?:của mình\s+|hiện tại\s+)?(?:vẫn\s+)?là\s+([^.!?,;]+)", text, re.IGNORECASE)
            if stable_fact:
                facts["profession"] = stable_fact.group(1).strip()
            continue
        # Name
        match = re.search(r"(?:(?:mình|tôi|em)\s+tên\s+là|tên\s+(?:mình|tôi|em)\s+là)\s+([^.!?,;]+)", text, re.IGNORECASE)
        if match:
            name = re.split(r"\s+(?:hiện|đang|và|còn)\s+", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if name:
                facts["name"] = name
        # Current location
        for location, position in find_known_locations(text):
            prefix = lower[:position]
            if re.search(r"(?:không còn|không sống|không ở)[^,;]*$", prefix) and not re.search(r"(?:giờ|chuyển sang|hiện tại)[^,;]*$", prefix):
                continue
            if re.search(r"(?:mình|tôi|em)\s+(?:(?:đang|vẫn|chuyển sang)\s+)*(?:sống\s+)?ở\s*$", prefix):
                facts["location"] = location
        # Explicit location correction
        correction = re.search(r"(?:giờ|hiện tại|bây giờ)\s+(?:(?:mình|tôi|em)\s+)?chuyển sang\s+(?:sống\s+)?ở\s+([^.!?,;]+)", text, re.IGNORECASE)
        if correction:
            facts["location"] = correction.group(1).strip()
        # Current profession
        match = re.search(r"(?:(?:mình|tôi|em)\s+(?:đang\s+)?làm\s+|đang\s+làm\s+|nghề(?:\s+nghiệp)?\s+(?:của\s+mình\s+|hiện\s+tại\s+)?(?:thì\s+)?(?:vẫn\s+)?là\s+|giờ\s+(?:mình\s+)?chuyển\s+sang\s+)([^.!?,;]+)", text, re.IGNORECASE)
        if match:
            value = re.split(r"\s+(?:chứ không|cho|tại|nữa)", match.group(1).strip(), maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if value and not re.match(r"^(?:việc|sống|ở|thế nào|gì)\b", value, re.IGNORECASE):
                facts["profession"] = value
        # Favorite drink and food
        for key, label in (("favorite_drink", "đồ uống"), ("favorite_food", "món ăn")):
            match = re.search(label + r" yêu thích\s+là\s+([^.!?]+)", text, re.IGNORECASE)
            if match and not re.search(r"\b(?:gì|nào|không)\b", match.group(1), re.IGNORECASE):
                facts[key] = match.group(1).strip()
        # Pet
        match = re.search(r"(?:mình|tôi)\s+nuôi\s+([^.!?]+)", text, re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            if value and not re.search(r"\b(?:gì|nào|không)\b", value, re.IGNORECASE):
                facts["pet"] = value
        # Response style
        if any(marker in lower for marker in ("trả lời", "giải thích", "style", "preference", "phong cách")):
            style_parts = []
            bullet = re.search(r"\b(\d+)\s*bullet\b", lower)
            if bullet:
                style_parts.append(f"{bullet.group(1)} bullet ngắn")
            elif "ngắn gọn" in lower or "bullet ngắn" in lower or "trả lời gọn" in lower:
                style_parts.append("ngắn gọn")
                if "bullet" in lower:
                    style_parts.append("có bullet")
            if "ví dụ thực chiến" in lower:
                style_parts.append("có ví dụ thực chiến")
            elif "ví dụ" in lower:
                style_parts.append("có ví dụ thực tế")
            if "trade-off" in lower:
                style_parts.append("ưu tiên trade-off")
            if style_parts:
                facts["response_style"] = merge_response_style(facts.get("response_style", ""), ", ".join(style_parts))
        # Technical interests
        if any(marker in lower for marker in ("mình thích", "mình vẫn thích", "mình đang quan tâm")):
            keywords = [key for key in ("Python", "AI", "RAG", "MLOps") if re.search(rf"\b{key}\b", text, re.IGNORECASE)]
            if keywords:
                facts["interests"] = ", ".join(keywords)
    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    facts = {}
    notes = []
    for message in messages:
        content = message.get("content", "").strip()
        if not content:
            continue
        if message.get("role") == "user":
            updates = extract_profile_updates(content)
            if "response_style" in updates:
                updates["response_style"] = merge_response_style(facts.get("response_style", ""), updates["response_style"])
            facts.update(updates)
        short_content = " ".join(content.split())[:100]
        if short_content not in notes:
            notes.append(short_content)
    lines = [f"{key}: {value}" for key, value in facts.items()]
    if max_items > 0:
        lines.extend(notes[-max_items:])
    return "\n".join(lines)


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
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []})
        thread["messages"].append({"role": role, "content": content})
        messages = thread["messages"]
        total = estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in messages)
        keep = max(0, self.keep_messages)
        if total > self.threshold_tokens and len(messages) > keep:
            cutoff = len(messages) - keep
            older = messages[:cutoff]
            for message in older:
                if message["role"] == "user":
                    updates = extract_profile_updates(message["content"])
                    if "response_style" in updates:
                        updates["response_style"] = merge_response_style(thread["facts"].get("response_style", ""), updates["response_style"])
                    thread["facts"].update(updates)
            for line in summarize_messages(older, max_items=3).splitlines():
                if line not in thread["notes"]:
                    thread["notes"].append(line)
            thread["notes"] = thread["notes"][-6:]
            fact_lines = [f"{key}: {value}" for key, value in thread["facts"].items()]
            prefixes = tuple(f"{key}:" for key in thread["facts"])
            notes = [note for note in thread["notes"] if not note.startswith(prefixes)]
            thread["summary"] = "\n".join(fact_lines + notes)
            thread["messages"] = messages[cutoff:]
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        # TODO CP1: return per-thread state with keys like messages, summary, compactions.
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {"messages": [dict(m) for m in thread["messages"]], "summary": thread["summary"], "compactions": thread["compactions"]}

    def compaction_count(self, thread_id: str) -> int:
        # TODO CP1: return number of compactions for this thread.
        return self.context(thread_id)["compactions"]
