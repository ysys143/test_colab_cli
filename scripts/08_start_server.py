"""08 - PaddleOCR-VL vLLM 서버를 백그라운드로 기동 (T4 fp16).
실행:  colab exec -s <SESS> -f scripts/08_start_server.py --timeout 60
핵심 플래그 (T4 대응):
  - LD_LIBRARY_PATH += cu13      : libcudart.so.13 해결
  - --dtype float16             : T4는 bf16 하드웨어 미지원 (vLLM이 bf16->fp16 자동 캐스팅)
  - --gpu-memory-utilization 0.85
  - --max-model-len 16384 --max-num-batched-tokens 16384  : Baidu 기본 131072는 T4 KV cache OOM
  - --enforce-eager             : torch.compile/CUDA graph 비활성 -> 첫 기동 안정화
진행은 09_poll_server.py 로 폴링.
"""
import subprocess
LOG = '/content/vllm_server.log'
CU13 = '/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib'
existing = subprocess.run(['pgrep', '-f', 'vllm serve'], capture_output=True, text=True).stdout.strip()
if existing:
    print('server already running pids:', existing)
else:
    with open(LOG, 'w') as f:
        f.write('=== starting vllm serve ===\n')
    serve = (
        'vllm serve PaddlePaddle/PaddleOCR-VL-1.6 '
        '--dtype float16 --trust-remote-code '
        '--gpu-memory-utilization 0.85 '
        '--max-model-len 16384 --max-num-batched-tokens 16384 '
        '--enforce-eager --port 8000'
    )
    envprefix = f'export LD_LIBRARY_PATH={CU13}:$LD_LIBRARY_PATH; '
    cmd = envprefix + 'nohup ' + serve + ' >> ' + LOG + ' 2>&1 & echo $!'
    p = subprocess.Popen(['bash', '-lc', cmd], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out, _ = p.communicate(timeout=25)
    print('launched, bg pid:', out.strip())
print('--- log tail ---')
print(subprocess.run(['tail', '-8', LOG], capture_output=True, text=True).stdout)
