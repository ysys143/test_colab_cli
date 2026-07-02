"""02 - 디스크/메모리/기존 패키지 확인.
실행:  colab exec -s <SESS> -f scripts/02_probe_disk.py --timeout 60
목적:  vLLM 설치(수 GB) 전 디스크 여유, RAM, torch/transformers 버전, xformers/flash-attn 유무 확인.
"""
import subprocess
print('=== DISK ===')
print(subprocess.run(['df', '-h', '/'], capture_output=True, text=True).stdout)
print('=== free mem ===')
print(subprocess.run(['free', '-h'], capture_output=True, text=True).stdout)
print('=== pip vllm/torch/transformers ===')
print(subprocess.run(['pip', 'show', 'vllm', 'torch', 'transformers'],
                     capture_output=True, text=True).stdout[:800])
print('=== xformers/flash-attn present? ===')
for p in ('xformers', 'flash_attn'):
    try:
        m = __import__(p)
        print(p, getattr(m, '__version__', '?'))
    except Exception:
        print(p, 'MISSING')
