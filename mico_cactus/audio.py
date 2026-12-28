"""Local WAV input and offline, single-clip Whistle inference."""

import wave

import numpy as np
import torch


def load_pcm(path):
    try:
        with wave.open(str(path), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                raise ValueError('expected 16 kHz mono PCM16 WAV')
            n = wav.getnframes()
            if not 0 < n <= 30 * 16000:
                raise ValueError('expected a nonempty WAV of at most 30 seconds')
            buf = wav.readframes(n)
            if len(buf) != 2 * n:
                raise ValueError('truncated WAV')
    except (wave.Error, EOFError) as exc:
        raise ValueError(f'invalid WAV: {path}') from exc
    return torch.from_numpy(np.frombuffer(buf, '<i2').astype(np.float32)) / 32768


@torch.inference_mode()
def run_whistle(archive, audio, *, task='transcribe', language=None, max_new=64):
    from models.Whistle import WhistleEncoder
    from models.WhistleDecoder import WhistleDecoder

    pcm = load_pcm(audio)
    memory = WhistleEncoder.from_archive(archive).eval()(pcm)
    if task == 'embed':
        if language is not None:
            raise ValueError('language is only available for transcription')
        return memory.flatten().tolist()
    if task != 'transcribe':
        raise ValueError(f'unsupported Whistle task: {task}')
    decoder = WhistleDecoder.from_archive(archive).eval()
    if language is not None and language not in decoder.languages:
        raise ValueError(f'unknown language {language!r}')
    if not 1 <= max_new <= decoder.config.max_seq_len - 2:
        raise ValueError('invalid Whistle token budget')
    # Exact digital silence only. The raw greedy decoder can hallucinate speech
    # here. This is not the SDK's voice activity detector or its beam search.
    if not torch.count_nonzero(pcm):
        return {'text': '', 'language': '', 'tokens': [], 'truncated': False, 'digital_silence': True}
    ids = decoder.generate(memory, language=language, max_new_tokens=max_new)
    return {'text': decoder.tokenizer.decode(ids[1:]).strip(),
            'language': decoder.languages[ids[0] - decoder.text], 'tokens': ids,
            'truncated': ids[-1] != decoder.eos, 'digital_silence': False}
