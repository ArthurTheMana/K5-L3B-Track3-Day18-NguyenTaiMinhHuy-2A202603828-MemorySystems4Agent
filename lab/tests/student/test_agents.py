from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates


def make_config(tmp_path: Path):
    """TODO CP5: build an isolated config for tests."""

    # Hint:
    # - point `state_dir` into tmp_path
    # - reduce compact threshold so compaction happens quickly in tests
    return replace(load_config(), state_dir=tmp_path / 'state',
                   compact_threshold_tokens=120, compact_keep_messages=2,
                   live_mode=False)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """TODO CP5: verify `User.md` can be created, updated, and edited."""
    store = UserProfileStore(tmp_path / 'profiles')
    original = '# Profile\n- name: An\n- note: An\n'
    path = store.write_text('alpha', original)
    assert path.is_file()
    assert store.read_text('alpha') == original
    assert store.edit_text('alpha', 'An', 'Bình')
    assert store.read_text('alpha') == original.replace('An', 'Bình', 1)
    assert not store.edit_text('alpha', 'missing', 'new')
    assert 'Bình' not in store.read_text('beta')


def test_compact_trigger(tmp_path: Path) -> None:
    """TODO CP5: verify long threads trigger compaction."""
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    messages = ['Ghi chú dự án ' * 80, 'Thông tin bổ sung ' * 80, 'Tin mới một', 'Tin mới hai']
    for text in messages:
        manager.append('thread', 'user', text)
    context = manager.context('thread')
    assert manager.compaction_count('thread') > 0
    assert context['summary'].strip()
    assert [m['content'] for m in context['messages']] == messages[-2:]
    assert manager.context('other')['messages'] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    """TODO CP5: verify advanced remembers across sessions and baseline does not."""
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply('alpha', 'learn', 'Mình tên là Thanh Lam.')
        assert 'Thanh Lam' in agent.reply('alpha', 'learn', 'Mình tên gì?')['response']
    assert 'Thanh Lam' not in baseline.reply('alpha', 'fresh', 'Mình tên gì?')['response']
    restarted = AdvancedAgent(config, force_offline=True)
    assert 'Thanh Lam' in restarted.reply('alpha', 'fresh', 'Mình tên gì?')['response']
    assert 'Thanh Lam' not in restarted.reply('beta', 'other', 'Mình tên gì?')['response']


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """TODO CP5: compare prompt load of baseline vs advanced on a long thread."""
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for i in range(20):
        message = f'Ghi chú dự án số {i}: ' + 'nội dung kỹ thuật cần xem xét. ' * 50
        for agent in (baseline, advanced):
            agent.reply('alpha', 'long', message)
    assert advanced.compaction_count('long') > 0
    assert 0 < advanced.prompt_token_usage('long') < baseline.prompt_token_usage('long')


# Additional regression tests using independent examples.
def test_name_extraction_stops_at_other_facts():
    facts = extract_profile_updates('Tên mình là Mai Linh, hiện ở Huế và đang làm QA engineer.')
    assert facts['name'] == 'Mai Linh'
    assert facts['profession'] == 'QA engineer'


def test_work_location_does_not_replace_profession(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('alpha', 'learn', 'Mình làm QA engineer.')
    agent.reply('alpha', 'learn', 'Mình đang làm việc ở Hà Nội.')
    assert 'QA engineer' in agent.reply('alpha', 'fresh', 'Mình làm nghề gì?')['response']


def test_response_preferences_merge(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('alpha', 'learn', 'Mình thích trả lời ngắn gọn.')
    agent.reply('alpha', 'learn', 'Khi giải thích, hãy có ví dụ thực tế.')
    answer = agent.reply('alpha', 'fresh', 'Nhắc lại style trả lời mình thích.')['response']
    assert 'ngắn gọn' in answer and 'ví dụ thực tế' in answer


def test_recall_request_does_not_overwrite_pet(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('alpha', 'learn', 'Mình nuôi một bé mèo tên Mây.')
    before = agent.profile_store.read_text('alpha')
    answer = agent.reply('alpha', 'fresh', 'Nhắc lại giúp mình nuôi con gì.')['response']
    assert 'mèo' in answer
    assert agent.profile_store.read_text('alpha') == before


def test_location_recall_alternate_question(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('alpha', 'learn', 'Mình đang sống ở Hà Nội.')
    answer = agent.reply('alpha', 'fresh', 'Mình còn ở Hà Nội không?')['response']
    assert 'Hà Nội' in answer


def test_repeated_compaction_keeps_stable_fact():
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append('long', 'user', 'Mình tên là Hồng Vân.')
    for i in range(20):
        manager.append('long', 'user', f'Ghi chú {i}: ' + 'nội dung dự án ' * 60)
    assert manager.compaction_count('long') > 1
    assert 'Hồng Vân' in manager.context('long')['summary']


# B1: compare identical input with different confidence thresholds.
def test_confidence_threshold_low_vs_high(tmp_path: Path):
    config = make_config(tmp_path)
    strict = AdvancedAgent(replace(config, state_dir=tmp_path / "strict", confidence_threshold=0.7), force_offline=True)
    permissive = AdvancedAgent(replace(config, state_dir=tmp_path / "permissive", confidence_threshold=0.3), force_offline=True)
    for agent in (strict, permissive):
        agent.reply("alpha", "learn", "Mình làm QA engineer.")
        assert "QA engineer" in agent.profile_store.read_text("alpha")
        agent.reply("alpha", "learn", "Hình như mình làm Data engineer.")
    assert "QA engineer" in strict.profile_store.read_text("alpha")
    assert "Data engineer" not in strict.profile_store.read_text("alpha")
    assert "Data engineer" in permissive.profile_store.read_text("alpha")
    assert "QA engineer" in strict.reply("alpha", "fresh", "Mình làm nghề gì?")["response"]
    strict.reply("alpha", "confirm", "Mình làm Data engineer.")
    assert "Data engineer" in strict.reply("alpha", "fresh2", "Mình làm nghề gì?")["response"]


def test_memory_decay_restart_and_refresh(tmp_path: Path) -> None:
    """B2: deterministic aging, restart, no deletion, and confirmation refresh."""
    config = replace(make_config(tmp_path), confidence_threshold=0.7)
    now = [1_800_000_000.0]
    clock = lambda: now[0]
    agent = AdvancedAgent(config, force_offline=True, clock=clock)
    agent.reply("decay-user", "learn", "Mình tên là Mai. Mình làm QA engineer.")
    assert "QA engineer" in agent.reply("decay-user", "fresh", "Mình làm nghề gì?")["response"]
    now[0] += 30 * 86400
    restarted = AdvancedAgent(config, force_offline=True, clock=clock)
    assert abs(restarted.memory_confidence("decay-user", "profession") - 0.45) < 1e-9
    answer = restarted.reply("decay-user", "new", "Mình làm nghề gì?")["response"]
    assert "xác nhận lại" in answer and "QA engineer" not in answer
    assert "QA engineer" in restarted.profile_store.read_text("decay-user")
    assert "Mai" in restarted.reply("decay-user", "name", "Mình tên gì?")["response"]
    restarted.reply("decay-user", "confirm", "Mình làm QA engineer.")
    assert "QA engineer" in restarted.reply("decay-user", "after", "Mình làm nghề gì?")["response"]
    assert restarted.memory_confidence("decay-user", "profession") == 0.9


# B3: no API key or network needed for routing regression tests.
def test_live_routing_and_memory(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import agent_advanced
    import agent_baseline

    class FakeModel:
        def __init__(self):
            self.calls = []
        def invoke(self, messages):
            self.calls.append(messages)
            return SimpleNamespace(content="Test response", usage_metadata={"input_tokens": 42})

    advanced_model, baseline_model = FakeModel(), FakeModel()
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda config: advanced_model)
    monkeypatch.setattr(agent_baseline, "build_chat_model", lambda config: baseline_model)
    config = replace(make_config(tmp_path), live_mode=True)
    advanced = AdvancedAgent(config)
    baseline = BaselineAgent(config)
    for agent in (advanced, baseline):
        agent.reply("alpha", "learn", "Mình tên là Mai Linh.")
        result = agent.reply("alpha", "fresh", "Mình tên gì?")
        assert result["mode"] == "live"
        assert result["provider_input_tokens"] == 42
    payload = json.loads(advanced_model.calls[-1][-1][1])
    assert payload["confirmed_profile"]["name"] == "Mai Linh"
    assert "Mai Linh" not in str(baseline_model.calls[-1])
    assert BaselineAgent(config, force_offline=True).reply("alpha", "offline", "Hello")["mode"] == "offline"
    assert AdvancedAgent(config, force_offline=True).reply("alpha", "offline", "Hello")["mode"] == "offline"
    assert len(advanced_model.calls) == len(baseline_model.calls) == 2
