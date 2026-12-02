"""Day 18 B3: real provider evaluation with synthetic facts and isolated state."""
import sys
import tempfile
from pathlib import Path
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from config import load_config
from agent_baseline import BaselineAgent
from agent_advanced import AdvancedAgent


def main():
    config = load_config()
    assert config.live_mode, 'Live mode is disabled'
    print('Provider:', config.model.provider)
    print('Model:', config.model.model_name)
    passed = 0
    for mode in ('offline', 'live'):
        for agent_class in (BaselineAgent, AdvancedAgent):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = replace(config, state_dir=Path(tmp), live_mode=mode == 'live')
                agent = agent_class(cfg, force_offline=mode == 'offline')
                print('\n===', agent_class.__name__, mode, '===')
                training = agent.reply('demo_user', 'session_one', 'Mình tên là Mai. Mình làm QA engineer.')
                recall = agent.reply('demo_user', 'session_two', 'Mình tên gì và hiện tại làm nghề gì?')
                answer = recall['response']
                success = 'mai' in answer.casefold() and 'qa engineer' in answer.casefold()
                expected = agent_class is AdvancedAgent
                memory_bytes = agent.memory_file_size('demo_user')
                print('Training:', training)
                print('Recall:', recall)
                print('Recall success:', success)
                print('Expected:', expected)
                print('Actual mode:', recall.get('mode'))
                print('Memory bytes:', memory_bytes)
                assert success == expected
                assert recall.get('mode') == mode
                assert (memory_bytes > 0) == expected
                if mode == 'live':
                    assert (recall.get('provider_input_tokens') or 0) > 0
                passed += 1
                print('RESULT: PASS')
    print(f'\nFINAL LIVE EVALUATION: {passed}/4 PASS')


if __name__ == '__main__':
    main()
