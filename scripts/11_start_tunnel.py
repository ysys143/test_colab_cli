"""11 - cloudflared 다운로드 + Quick Tunnel 기동.
실행:  colab exec -s <SESS> -f scripts/11_start_tunnel.py --timeout 200
배경:  Colab VM은 인바운드 차단(공인 IP 없음). scp/포트개방 불가.
        cloudflared Quick Tunnel은 VM에서 '나가는' 연결로 터널을 뚫어 공개 URL을 발급 -> 방화벽 우회.
        가입/토큰/도메인 불필요, 완전 무료. URL은 재시작마다 바뀜.
진행/URL은 12_get_url.py 로 확인.
"""
import subprocess, os
BIN = '/content/cloudflared'
LOG = '/content/cf_tunnel.log'
if not os.path.exists(BIN):
    print('downloading cloudflared...')
    r = subprocess.run(['bash', '-lc',
                        'curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/'
                        'cloudflared-linux-amd64 -o ' + BIN + ' && chmod +x ' + BIN + ' && ' +
                        BIN + ' --version'],
                       capture_output=True, text=True, timeout=180)
    print('dl rc', r.returncode, r.stdout.strip(), r.stderr[-300:])
else:
    print('cloudflared already present')
existing = subprocess.run(['pgrep', '-f', 'cloudflared tunnel'], capture_output=True, text=True).stdout.strip()
if existing:
    print('tunnel already running pids:', existing)
else:
    with open(LOG, 'w') as f:
        f.write('=== starting cloudflared quick tunnel ===\n')
    cmd = BIN + ' tunnel --url http://localhost:8000 --no-autoupdate >> ' + LOG + ' 2>&1 & echo $!'
    p = subprocess.Popen(['bash', '-lc', 'nohup ' + cmd], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out, _ = p.communicate(timeout=20)
    print('tunnel launched pid:', out.strip())
print('--- log tail ---')
print(subprocess.run(['tail', '-6', LOG], capture_output=True, text=True).stdout)
