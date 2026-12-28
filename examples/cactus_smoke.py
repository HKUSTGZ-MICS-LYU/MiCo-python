"""Offline real-engine acceptance check: seven APIs and a speech + vision tool proposal.

Run at the repository root after `python -m mico_cactus fetch all`.
Requires Pillow and FFmpeg with its flite filter. No user data or live tools.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from PIL import Image, ImageDraw


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk-python', default=sys.executable)
    parser.add_argument('--cache', default='data/cactus')
    args = parser.parse_args()
    cli = [args.sdk_python, '-m', 'mico_cactus', '--cache', args.cache]

    def request(family, task, **data):
        output = subprocess.check_output([*cli, 'run', family, task], input=json.dumps(data), text=True)
        return json.loads(output)['result']

    subprocess.run([*cli, 'verify', 'all'], stdout=subprocess.DEVNULL, check=True)
    suite = json.loads(subprocess.check_output([*cli, 'smart-home']))
    require(suite['samples'] == 32, 'incomplete smart_home suite')
    colors = ['red', 'green', 'blue']
    phrases = ['Turn on the kitchen lights.', 'Open the blinds.', 'Set the temperature to twenty.',
               'Close the window.', 'Turn off the fan.']
    audio_results, image_results = [], []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for i, phrase in enumerate(phrases):
            audio = str(root / f'{i}.wav')
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            f'flite=text={phrase}:voice=slt', '-ar', '16000', '-ac', '1', audio], check=True)
            r = request('whistle', 'transcribe', audio=audio, options={'word_timestamps': True})
            require(r['text'] and r['language'] == 'en', f'no English transcript {i}')
            words = r['words']
            require(words and all(0 <= w['start'] <= w['end'] for w in words)
                    and all(a['start'] <= b['start'] for a, b in zip(words, words[1:])), 'invalid timestamps')
            audio_results.append(r['text'])
        embedding = request('whistle', 'embed', audio=str(root / '0.wav'))
        require(embedding and len(embedding) % 512 == 0, 'wrong audio embedding geometry')
        silence = str(root / 'silence.wav')
        with wave.open(silence, 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', ''))
            wav.writeframes(bytes(32000))
        require(not request('whistle', 'transcribe', audio=silence)['text'], 'silence produced words')
        for i, size in enumerate([(320, 280), (320, 480), (640, 320), (256, 256), (480, 320), (280, 350)]):
            image = str(root / f'{i}.png')
            canvas = Image.new('RGB', size, 'white')
            draw = ImageDraw.Draw(canvas)
            shape = draw.rectangle if i % 2 else draw.ellipse
            shape((40, 20, size[0]-40, size[1]-20), fill=colors[i % 3])
            canvas.save(image)
            result = request('mirage', 'describe', image=image, options={'sections': ['objects']})
            for obj in result['objects']:
                if 'bbox' in obj:
                    require(all(0 <= n <= 1000 for n in obj['bbox']), 'box outside normalized image')
            value = request('mirage', 'extract', image=image, schema={'color': {'enum': colors}})['form']['color']['value']
            image_results.append(value)

    # Only an allowlisted value can cross the vision-to-text boundary. Both
    # the transcript and the color are observations, never executable code.
    require(image_results[0] == 'red', 'unexpected decision on red circle')
    command = f'{audio_results[0]} Use the color {image_results[0]}.'
    tool = {'name': 'set_lights', 'description': 'Set room lights and their color.',
            'parameters': {'type': 'object', 'properties': {
                'room': {'type': 'string'}, 'on': {'type': 'boolean'},
                'color': {'type': 'string', 'enum': colors}}, 'required': ['room', 'on', 'color']}}
    calls = request('needle3', 'complete', text=command, tools=[tool])['function_calls']
    fields = request('needle3', 'extract', text=command, schema=tool, system='date: 2026-12-28 Mon')
    require(calls == [{'name': 'set_lights', 'arguments': {'room': 'kitchen', 'on': True, 'color': 'red'}}],
            f'unexpected tool proposal: {calls}')
    require(fields == calls[0]['arguments'], 'extract and complete disagree')
    text_embedding = request('needle3', 'embed', text=command)
    require(len(text_embedding) == 3072, 'unexpected text embedding geometry')
    print(json.dumps({'smart_home': suite, 'speech': audio_results, 'silence': 'passed',
                      'colors': image_results, 'tool_proposals': calls, 'executed': False}, indent=2))


if __name__ == '__main__':
    main()
