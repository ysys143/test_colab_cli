"""09 - 서버 기동 로그/헬스 폴링.
실행:  colab exec -s <SESS> -f scripts/09_poll_server.py --timeout 120  (기동될 때까지 반복)
목적:  프로세스 생존 + GPU 사용량 + /v1/models 헬스체크 + 핵심 로그 라인만 필터링해 출력.
        health가 모델 목록 JSON을 반환하면 기동 완료.
기대 경로:  config 해석 -> 가중치 다운로드/로드 -> encoder cache 프로파일링 -> KV cache -> Uvicorn.
"""
import subprocess
LOG = '/content/vllm_server.log'
alive = subprocess.run(['pgrep', '-f', 'vllm serve'], capture_output=True, text=True).stdout.strip()
h = subprocess.run(['bash', '-lc', 'curl -s -m 3 http://127.0.0.1:8000/v1/models || echo NO_SERVER'],
                   capture_output=True, text=True).stdout
gpu = subprocess.run(['bash', '-lc', 'nvidia-smi --query-gpu=memory.used --format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
print('alive:', bool(alive), '| gpu_used:', gpu, '| health:', h[:200])
print('=== key log lines (rope 노이즈 제거) ===')
grep = ("grep -iE 'weights|loading|KV cache|GiB|attention|backend|Uvicorn|Application startup|"
        "Supported tasks|error|traceback|exception|OOM|init engine|took' " + LOG +
        " | grep -viE 'rope_parameters|modeling_rope|mrope_section|image_token_id|video_token_id|"
        "vision_start' | tail -25")
print(subprocess.run(['bash', '-lc', grep], capture_output=True, text=True).stdout)
