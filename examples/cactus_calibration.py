"""Generate small, disjoint, unlabeled JSONL inputs. No model, SDK or download.

    python examples/cactus_calibration.py output/cactus-inputs --audio

--audio requires FFmpeg with the flite filter. Speech search sees WAV paths
only. The phrases are available here for a separate transcription sanity check.
"""

import argparse
import json
from pathlib import Path
import subprocess


PHRASES = {
    'calibration': (
        'Dim the dining room lamps.', 'What is the weather outside?',
        'Please start a timer for ten minutes.', 'The garage door is closed.',
        'Do not switch off the fan.', 'Read the next message.',
        'Can you check both windows?', 'The train arrives at noon.',
    ),
    'holdout': (
        'Set the alarm for seven.', 'Is the front door open?',
        'Turn off the bedroom light.', 'Leave the oven alone.',
    ),
}


def tool_prompt(phrase):
    """Synthetic device schema; no target calls or runnable tools are attached."""
    tools = []
    for name, description, args in (
        ('set_power', 'Switch on or off an appliance.', {'device': 'string', 'on': 'boolean'}),
        ('start_timer', 'Start a timer.', {'minutes': 'integer'}),
        ('read_sensor', 'Read an appliance or door sensor.', {'name': 'string'}),
    ):
        properties = {k: {'type': v} for k, v in args.items()}
        tools.append({'name': name, 'description': description,
                      'parameters': {'type': 'object', 'properties': properties, 'required': list(args)}})
    schema = json.dumps(tools, separators=(',', ':'))
    return ('<|im_start|>system\nYou control appliances in a house.<|im_end|>\n'
            f'<|im_start|>user\n<tools>{schema}</tools>\n{phrase}<|im_end|>\n'
            '<|im_start|>assistant\n<tool_call>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='new directory, must not already exist')
    parser.add_argument('--audio', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for split, phrases in PHRASES.items():
        with (args.out / f'{split}.jsonl').open('x', encoding='utf-8') as f:
            for phrase in phrases:
                text = f'<|im_start|>user\n{phrase}<|im_end|>\n<|im_start|>assistant\n'
                print(json.dumps({'text': text}), file=f)
        with (args.out / f'{split}-tools.jsonl').open('x', encoding='utf-8') as f:
            for phrase in phrases:
                print(json.dumps({'text': tool_prompt(phrase)}), file=f)
        if not args.audio:
            continue
        with (args.out / f'{split}-audio.jsonl').open('x', encoding='utf-8') as f:
            for i, phrase in enumerate(phrases):
                path = args.out / f'{split}-{i}.wav'
                voice = ('slt', 'kal')[i % 2]
                subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i',
                                f'flite=text={phrase}:voice={voice}', '-ar', '16000', '-ac', '1',
                                '-c:a', 'pcm_s16le', str(path)], check=True)
                print(json.dumps({'audio': path.name}), file=f)


if __name__ == '__main__':
    main()
