"""14 - 정리(teardown): 터널/서버 프로세스 종료 + 임시파일 삭제.
실행:  colab exec -s <SESS> -f scripts/14_cleanup.py --timeout 60
        이후 세션 자체 종료(쿼터 해제)는:  colab stop -s <SESS>
비고:  'after'에 뜨는 pid는 pgrep 명령 자신의 자기 매칭 오탐일 수 있음.
        진짜 종료 여부는 gpu_used가 idle 기준선(~100 MiB)으로 복귀했는지로 판정.
"""
import subprocess


def sh(c):
    return subprocess.run(['bash', '-lc', c], capture_output=True, text=True).stdout.strip()


print('before:',
      'tunnel=', sh("pgrep -f 'cloudflared tunnel' | tr '\\n' ' '"),
      '| vllm=', sh("pgrep -f 'vllm serve' | tr '\\n' ' '"))
sh("pkill -f 'cloudflared tunnel'")
sh("pkill -f 'vllm serve'")
sh("sleep 3")
print('after: ',
      'tunnel=', sh("pgrep -f 'cloudflared tunnel' | tr '\\n' ' '") or 'NONE',
      '| vllm=', sh("pgrep -f 'vllm serve' | tr '\\n' ' '") or 'NONE')
print('gpu_used:', sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader"))
sh("rm -f /content/cf_tunnel.log /content/vllm_server.log /content/vllm_install.log "
   "/content/cf_url.txt /content/cloudflared")
print('removed /content temp files. remaining:', sh("ls /content | tr '\\n' ' '"))
