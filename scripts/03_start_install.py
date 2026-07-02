"""03 - vLLM 설치를 세션 커널의 백그라운드 프로세스로 기동.
실행:  colab exec -s <SESS> -f scripts/03_start_install.py --timeout 60
목적:  colab exec의 짧은 타임아웃에 걸리지 않도록 nohup으로 pip를 띄우고 즉시 반환.
        진행은 04_poll_install.py 로 폴링.
"""
import subprocess
LOG = '/content/vllm_install.log'
existing = subprocess.run(['pgrep', '-f', 'pip install'], capture_output=True, text=True).stdout.strip()
if existing:
    print('install already running, pids:', existing)
else:
    with open(LOG, 'w') as f:
        f.write('=== starting vllm install ===\n')
    cmd = 'python -m pip install -U vllm >> ' + LOG + ' 2>&1'
    p = subprocess.Popen(['bash', '-lc', 'nohup ' + cmd + ' & echo $!'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    out, _ = p.communicate(timeout=20)
    print('launched, bg pid:', out.strip())
print('--- log tail ---')
print(subprocess.run(['tail', '-5', LOG], capture_output=True, text=True).stdout)
