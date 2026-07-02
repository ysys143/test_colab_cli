"""01 - 세션 GPU/CUDA/torch/vllm 환경 실측.
실행:  colab exec -s <SESS> -f scripts/01_probe_env.py --timeout 120
목적:  T4 여부, compute capability, torch/CUDA 버전, vllm 설치 여부 확인.
"""
import subprocess, sys
print('=== GPU ===')
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,compute_cap',
                      '--format=csv'], capture_output=True, text=True).stdout)
print('=== Python ===')
print(sys.version)
try:
    import torch
    print('torch', torch.__version__, 'cuda', torch.version.cuda,
          'bf16_supported', torch.cuda.is_bf16_supported())
except Exception as e:
    print('no torch:', e)
print('=== vllm? ===')
try:
    import vllm
    print('vllm', vllm.__version__)
except Exception as e:
    print('no vllm:', e)
