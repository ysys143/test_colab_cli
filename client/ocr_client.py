#!/usr/bin/env python3
"""PaddleOCR-VL vLLM 서버용 재사용 OCR 클라이언트 (로컬 실행).

로컬 맥(또는 아무 기기)에서 vLLM OpenAI 호환 서버로 이미지를 보내 OCR 결과를 받는다.
서버는 로컬(localhost:8000)일 수도, cloudflared 공개 URL일 수도 있다.

의존성 없음(표준 라이브러리 urllib만 사용).

예시:
    # 공개 URL로
    python client/ocr_client.py --url https://xxxx.trycloudflare.com --image sample.png
    # 표 인식
    python client/ocr_client.py --url http://localhost:8000 --image table.png --task "Table Recognition:"
    # 수식 인식 + API 키
    python client/ocr_client.py --url ... --image eq.png --task "Formula Recognition:" --api-key SECRET
"""
import argparse
import base64
import json
import sys
import urllib.request
import urllib.error

MODEL = "PaddlePaddle/PaddleOCR-VL-1.6"


def run_ocr(base_url, image_path, task, api_key=None, max_tokens=1024, timeout=120):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    # 확장자로 MIME 추정 (png/jpg/webp 등 대부분 브라우저 호환 포맷 허용)
    ext = image_path.rsplit(".", 1)[-1].lower()
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp", "gif": "gif"}.get(ext, "png")
    payload = {
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64}"}},
            {"type": "text", "text": task},
        ]}],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers=headers)
    resp = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return resp["choices"][0]["message"]["content"], resp.get("usage")


def main():
    ap = argparse.ArgumentParser(description="PaddleOCR-VL OCR client")
    ap.add_argument("--url", required=True,
                    help="서버 베이스 URL (예: http://localhost:8000 또는 https://xxxx.trycloudflare.com)")
    ap.add_argument("--image", required=True, help="OCR할 이미지 파일 경로")
    ap.add_argument("--task", default="OCR:",
                    help="프롬프트/태스크. 'OCR:'(기본) | 'Table Recognition:' | 'Formula Recognition:'")
    ap.add_argument("--api-key", default=None, help="vllm --api-key 를 걸었을 경우의 키")
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    try:
        text, usage = run_ocr(args.url, args.image, args.task, args.api_key, args.max_tokens)
    except urllib.error.HTTPError as e:
        print(f"[HTTP {e.code}] {e.read().decode()[:800]}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"[연결 실패] {e}  (서버/터널이 살아있는지 확인)", file=sys.stderr)
        sys.exit(1)

    print(text)
    if usage:
        print(f"\n--- usage: {usage}", file=sys.stderr)


if __name__ == "__main__":
    main()
