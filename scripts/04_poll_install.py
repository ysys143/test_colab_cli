"""04 - vLLM 설치 진행 폴링.
실행:  colab exec -s <SESS> -f scripts/04_poll_install.py --timeout 200  (완료까지 반복)
목적:  pip 프로세스 생존 여부 + 로그 꼬리 확인. 종료되면 vllm/torch import로 성공 판정.
"""
import subprocess
LOG = '/content/vllm_install.log'
alive = subprocess.run(['pgrep', '-f', 'pip install'], capture_output=True, text=True).stdout.strip()
print('pip running:', bool(alive), alive)
print('--- log tail (20) ---')
print(subprocess.run(['tail', '-20', LOG], capture_output=True, text=True).stdout)
if not alive:
    print('=== install finished, checking vllm ===')
    r = subprocess.run(['python', '-c',
                        'import vllm,torch;print("vllm",vllm.__version__,"torch",torch.__version__)'],
                       capture_output=True, text=True)
    print('STDOUT:', r.stdout)
    print('STDERR:', r.stderr[-500:])
