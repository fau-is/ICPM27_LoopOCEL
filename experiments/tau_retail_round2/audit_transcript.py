"""Inspect serial transcript boundaries independently of the OCEL converter.

This audit counts observable input windows; it does not certify the hidden full
provider request, execution lifecycles, historical admission, or causal effects.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

PINNED_SHA256 = '76ad0d0a0c9b7f96cd07e8ab7efda68a266ef6d9fda74620abdad57de64e0449'


def audit(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINNED_SHA256:
        raise ValueError('Source checksum differs from the declared retail corpus')
    source = json.loads(raw)
    counts = Counter()
    windows = Counter()
    rows = []
    for simulation in source['simulations']:
        messages = simulation['messages']
        positions = [i for i, m in enumerate(messages)
                     if m['role'] == 'assistant' and isinstance(m.get('raw_data'), dict)]
        if not positions:
            raise ValueError('No identified model interaction in simulation')
        previous = -1
        seen_inputs = set()
        row = {'simulation_id': simulation['id'], 'responses': len(positions),
               'input_blocks': [], 'seeded_positions': [], 'terminal_positions': []}
        for position in positions:
            block = []
            for i in range(previous + 1, position):
                message = messages[i]
                if i == 0 and message['role'] == 'assistant' and not isinstance(message.get('raw_data'), dict) and not message.get('tool_calls'):
                    row['seeded_positions'].append(i)
                    counts['seeded_greetings'] += 1
                    continue
                if message['role'] not in ('user', 'tool'):
                    raise ValueError('Unsupported record within a serial input block')
                block.append(i)
                if i in seen_inputs:
                    raise ValueError('Input message assigned twice')
                seen_inputs.add(i)
                counts['admitted_' + message['role'] + '_messages'] += 1
            roles = [messages[i]['role'] for i in block]
            if not block:
                raise ValueError('Empty input window in pinned corpus')
            counts['input_blocks'] += 1
            windows['+'.join(roles)] += 1
            row['input_blocks'].append({'response_position': position, 'input_positions': block,
                                        'roles': roles})
            previous = position
        trailing = list(range(positions[-1] + 1, len(messages)))
        row['terminal_positions'] = trailing
        counts['terminal_messages'] += len(trailing)
        counts['terminal_user_messages'] += sum(messages[i]['role'] == 'user' for i in trailing)
        row['terminal_roles'] = [messages[i]['role'] for i in trailing]
        counts['continuation_edges'] += len(positions) - 1
        counts['responses'] += len(positions)
        if len(seen_inputs) + len(positions) + len(row['seeded_positions']) + len(trailing) != len(messages):
            raise ValueError('Transcript partition does not cover source exactly once')
        rows.append(row)
    return {'source_sha256': PINNED_SHA256, 'admission_basis': 'transcript_alternation',
            'capture_scope': 'newly_visible_input', 'capture_completeness': 'partial',
            'simulations': len(rows), 'counts': dict(counts),
            'input_role_sequences': dict(sorted(windows.items())),
            'partition_complete': True, 'simulation_windows': rows,
            'scope': 'Source-order partition under the declared single-agent serial profile; not captured provider-request equality.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'simulation_windows'}, indent=2))
