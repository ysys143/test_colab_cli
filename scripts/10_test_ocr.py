"""10 - 로컬(localhost:8000) OCR 왕복 검증.
실행:  colab exec -s <SESS> -f scripts/10_test_ocr.py --timeout 180
목적:  PIL로 텍스트 이미지를 생성 -> base64 data URI로 인라인 전송 -> OpenAI 호환
        /v1/chat/completions 로 OCR. 렌더한 텍스트와 결과가 일치하는지 확인.
비고:  temperature=0.0 (OCR은 결정적 전사라 샘플링 off가 정확).
"""
import base64, io, json, glob, urllib.request, urllib.error
from PIL import Image, ImageDraw, ImageFont


def find_font(size):
    cands = (glob.glob('/usr/share/fonts/**/DejaVuSans.ttf', recursive=True) +
             glob.glob('/usr/local/lib/python3.12/dist-packages/matplotlib/**/DejaVuSans.ttf',
                       recursive=True) +
             glob.glob('/usr/share/fonts/**/*.ttf', recursive=True))
    for c in cands:
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            pass
    return ImageFont.load_default()


font = find_font(34)
lines = ["Invoice No: 2026-0712", "Amount Due: $1,284.50", "Vendor: Acme Corp Ltd.", "Date: 2026-07-02"]
img = Image.new('RGB', (720, 300), 'white')
d = ImageDraw.Draw(img)
y = 24
for ln in lines:
    d.text((30, y), ln, fill='black', font=font)
    y += 64
buf = io.BytesIO()
img.save(buf, format='PNG')
b64 = base64.b64encode(buf.getvalue()).decode()
print('image bytes:', len(buf.getvalue()), '| text rendered:', lines)

payload = {
    "model": "PaddlePaddle/PaddleOCR-VL-1.6",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": "OCR:"}]}],
    "max_tokens": 512, "temperature": 0.0,
}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                            data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"})
try:
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
    print('=== OCR RESULT ===')
    print(resp["choices"][0]["message"]["content"])
    print('=== usage ===', resp.get("usage"))
except urllib.error.HTTPError as e:
    print('HTTP', e.code)
    print(e.read().decode()[:1500])
