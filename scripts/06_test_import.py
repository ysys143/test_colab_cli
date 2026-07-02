"""06 - cu13 LD_LIBRARY_PATH를 주입해 vllm import 성공 검증.
실행:  colab exec -s <SESS> -f scripts/06_test_import.py --timeout 200
해결책: LD_LIBRARY_PATH에 nvidia/cu13/lib 를 추가하면 libcudart.so.13 을 찾음.
        torch는 .so.12, vllm은 .so.13 으로 soname이 달라 충돌 없이 공존.
기대:  RC 0, "VLLM_OK 0.24.0".
"""
import subprocess, os, glob
CU13 = '/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib'
print('=== cu13 lib contents ===')
for f in sorted(glob.glob(CU13 + '/*.so*')):
    print(os.path.basename(f))
print('=== try import vllm with LD_LIBRARY_PATH=cu13 ===')
env = dict(os.environ)
env['LD_LIBRARY_PATH'] = CU13 + ':' + env.get('LD_LIBRARY_PATH', '')
r = subprocess.run(['python', '-c', 'import vllm; print("VLLM_OK", vllm.__version__)'],
                   capture_output=True, text=True, env=env, timeout=180)
print('RC', r.returncode)
print('STDOUT', r.stdout[-1500:])
print('STDERR', r.stderr[-1500:])
