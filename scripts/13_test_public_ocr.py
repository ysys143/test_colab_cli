"""13 - 공개 URL(cloudflared)을 통한 OCR POST 왕복 검증.
실행:  colab exec -s <SESS> -f scripts/13_test_public_ocr.py --timeout 150
동작:  /content/cf_url.txt(12번이 저장)에서 공개 URL을 읽어 /v1/chat/completions 로 OCR.
        인터넷 -> Cloudflare 엣지 -> 터널 -> VM -> vLLM 전 경로가 왕복하는지 확인.
"""
import base64, io, json, glob, urllib.request, urllib.error
from PIL import Image, ImageDraw, ImageFont

URL = open('/content/cf_url.txt').read().strip() + '/v1/chat/completions'


def find_font(size):
    for c in (glob.glob('/usr/share/fonts/**/DejaVuSans.ttf', recursive=True) +
              glob.glob('/usr/local/lib/python3.12/dist-packages/matplotlib/**/DejaVuSans.ttf',
                        recursive=True)):
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            pass
    return ImageFont.load_default()


img = Image.new('RGB', (640, 140), 'white')
d = ImageDraw.Draw(img)
f = find_font(34)
lines = ["Receipt #A7-3391", "Total: EUR 59.90"]
y = 20
for ln in lines:
    d.text((28, y), ln, fill='black', font=f)
    y += 56
buf = io.BytesIO()
img.save(buf, 'PNG')
b64 = base64.b64encode(buf.getvalue()).decode()

payload = {"model": "PaddlePaddle/PaddleOCR-VL-1.6", "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    {"type": "text", "text": "OCR:"}]}], "max_tokens": 256, "temperature": 0.0}
req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"})
try:
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
    print('=== via PUBLIC tunnel OCR ===')
    print(resp["choices"][0]["message"]["content"])
    print('usage', resp.get("usage"))
except urllib.error.HTTPError as e:
    print('HTTP', e.code, e.read().decode()[:800])
