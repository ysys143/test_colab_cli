"""12 - 발급된 trycloudflare.com 공개 URL 추출.
실행:  colab exec -s <SESS> -f scripts/12_get_url.py --timeout 60  (URL 나올 때까지 반복)
동작:  cf_tunnel.log에서 https://*.trycloudflare.com 를 정규식으로 추출해
        /content/cf_url.txt 에 저장(13번 스크립트가 읽음) 후 출력.
"""
import subprocess, re
LOG = '/content/cf_tunnel.log'
URLFILE = '/content/cf_url.txt'
alive = subprocess.run(['pgrep', '-f', 'cloudflared tunnel'], capture_output=True, text=True).stdout.strip()
txt = open(LOG).read()
m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', txt)
print('tunnel alive:', bool(alive))
if m:
    url = m.group(0)
    with open(URLFILE, 'w') as f:
        f.write(url)
    print('PUBLIC_URL:', url)
    print('(saved to', URLFILE + ')')
else:
    print('PUBLIC_URL: NOT_YET')
    print('--- log tail ---')
    print(subprocess.run(['tail', '-15', LOG], capture_output=True, text=True).stdout)
