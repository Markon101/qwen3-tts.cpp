"""Check cold, warm and damaged reference entries with a prepared NPU-Max runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('transcript')
    parser.add_argument('--size', choices=['0.6b', '1.7b'], default='0.6b')
    args = parser.parse_args()
    launcher = Path(__file__).resolve().parents[2] / 'npu-max.sh'

    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        cache = directory / 'entries'
        wav = directory / 'output.wav'

        def generate(label, speaker_source, mimi_source):
            env = dict(os.environ, QWEN_NPU_MAX_TRACE='off',
                       QWEN3_TTS_REFERENCE_CACHE_DIR='' if label == 'disabled' else str(cache))
            run = subprocess.run(
                ['sh', str(launcher), args.size, '--htp', '-r', str(args.reference),
                 '--ref-text', args.transcript, '-t', 'Hello there.', '--temperature', '0',
                 '--sub-temperature', '0', '--max-tokens', '20', '-o', str(wav)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if run.returncode or f'Mimi source={mimi_source}' not in run.stdout:
                raise RuntimeError(run.stdout)
            if speaker_source and f'speaker source={speaker_source}' not in run.stdout:
                raise RuntimeError(run.stdout)
            with wave.open(str(wav)) as stream:
                if not any(stream.readframes(stream.getnframes())):
                    raise RuntimeError(f'{label} generated empty or silent PCM')
            checksum = hashlib.sha256(wav.read_bytes()).hexdigest()
            wav.unlink()
            print(label, checksum, flush=True)
            return checksum

        control = generate('disabled', None, 'encoder')
        for label, speaker, mimi in [('cold', 'encoder', 'encoder'), ('warm', 'disk', 'disk'),
                                      ('damaged speaker', 'encoder', 'disk'),
                                      ('damaged Mimi', 'disk', 'encoder')]:
            if label.startswith('damaged'):
                suffix = label.split()[-1].lower()
                entry, = cache.glob(f'*.{suffix}')
                with entry.open('r+b') as f:
                    f.seek(-1, os.SEEK_END)
                    byte = f.read(1)[0]
                    f.seek(-1, os.SEEK_END)
                    f.write(bytes([byte ^ 1]))
            if generate(label, speaker, mimi) != control:
                raise RuntimeError(f'{label} differed from disabled-cache control')


if __name__ == '__main__':
    main()
