"""05 - CUDA 13 런타임(libcudart.so.13) 위치 + 드라이버 CUDA 지원 진단.
실행:  colab exec -s <SESS> -f scripts/05_diag_cuda.py --timeout 90
배경:  vllm 0.24.0 import 시 `ImportError: libcudart.so.13`.
        pip가 nvidia-*-cu13 패키지를 site-packages에 깔았지만 링커 경로에 없어서 발생.
        이 스크립트로 (1) 드라이버가 CUDA 13을 지원하는지 (2) .so.13 실제 경로를 확인.
"""
import subprocess, glob, os
print('=== driver / max CUDA ===')
smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
print(smi.stdout.split('\n')[2] if smi.returncode == 0 else 'no smi')
print(subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout)
print('=== libcudart.so.13 locations ===')
for pat in ['/usr/local/lib/python3.12/dist-packages/nvidia/**/libcudart.so*',
            '/usr/local/lib/python3.12/dist-packages/**/libcudart.so*',
            '/usr/local/cuda*/lib64/libcudart.so*']:
    for f in glob.glob(pat, recursive=True):
        print(f)
print('=== all nvidia lib dirs ===')
dirs = set()
for f in glob.glob('/usr/local/lib/python3.12/dist-packages/nvidia/**/*.so*', recursive=True):
    dirs.add(os.path.dirname(f))
for d in sorted(dirs):
    print(d)
