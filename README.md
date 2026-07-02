# test_colab_cli — Colab T4에서 PaddleOCR-VL을 vLLM으로 서빙하기

`google-colab-cli`(`colab` CLI)로 무료 Colab **T4 GPU** 세션을 잡고, 그 위에서
[`PaddlePaddle/PaddleOCR-VL-1.6`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)
(약 1B VLM)을 **vLLM OpenAI 호환 서버**로 띄운 뒤, **cloudflared Quick Tunnel**로
인터넷에 공개하고 OCR 왕복까지 검증한 실험의 전 과정·스크립트·문서 모음.

- 실험일: 2026-07-02
- 세션: `e87c7c` (Tesla T4, 15GB, compute 7.5 / Turing)
- 결과: 로컬 OCR [OK] · 인터넷 GET [OK] · 공개 URL POST 왕복 [OK] · 전체 정리(teardown) [OK]

---

## TL;DR — 핵심 결론

| 항목 | 결론 |
|---|---|
| 모델 크기 | ~1B(ERNIE-4.5-0.3B + NaViT 비전 인코더), fp16 로드 **1.82 GiB** -> T4 16GB에 여유 |
| vLLM 지원 | 2025-11부터 메인라인 지원, 아키텍처 `PaddleOCRVLForConditionalGeneration` |
| 설치 버전 | `vllm==0.24.0` (torch 2.11+cu128 유지, stable-libtorch ABI라 torch 안 건드림) |
| **함정 1** | `ImportError: libcudart.so.13` -> `LD_LIBRARY_PATH`에 cu13 경로 추가로 해결 |
| **함정 2** | T4는 bf16 미지원 -> `--dtype float16` 필수 (vLLM이 자동 캐스팅) |
| **함정 3** | T4는 FlashAttention2 미지원 -> vLLM이 자동으로 비전=TORCH_SDPA / 디코더=TRITON_ATTN 선택 |
| Docker 경로 | Colab은 Docker 불가 -> 모델 카드의 Baidu Docker 이미지 대신 `pip install vllm` 직접 서빙 |
| 외부 노출 | Colab은 인바운드 차단 -> scp/포트개방 불가, **아웃바운드 터널**(cloudflared)로 우회 |

자세한 함정 분석은 [`docs/troubleshooting.md`](docs/troubleshooting.md) 참조.

---

## 디렉터리 구조

```
test_colab_cli/
├── README.md
├── scripts/                    # colab exec -s <sess> -f <file> 로 VM에서 실행한 순서대로
│   ├── 01_probe_env.py         # GPU/CUDA/torch/vllm 환경 실측
│   ├── 02_probe_disk.py        # 디스크/메모리/기존 패키지 확인
│   ├── 03_start_install.py     # pip install vllm 백그라운드 기동
│   ├── 04_poll_install.py      # 설치 로그 폴링
│   ├── 05_diag_cuda.py         # libcudart.so.13 위치 + 드라이버 CUDA 진단
│   ├── 06_test_import.py       # cu13 LD_LIBRARY_PATH로 vllm import 검증
│   ├── 07_check_repo.py        # HF repo id 존재 확인
│   ├── 08_start_server.py      # vllm serve (fp16, 안정 플래그) 백그라운드 기동
│   ├── 09_poll_server.py       # 서버 기동 로그/헬스 폴링
│   ├── 10_test_ocr.py          # 로컬 localhost:8000 OCR 검증
│   ├── 11_start_tunnel.py      # cloudflared 다운로드 + Quick Tunnel 기동
│   ├── 12_get_url.py           # trycloudflare.com 공개 URL 추출
│   ├── 13_test_public_ocr.py   # 공개 URL 통한 OCR POST 왕복 검증
│   └── 14_cleanup.py           # 터널/서버 종료 + 임시파일 정리
├── client/
│   └── ocr_client.py           # 재사용 OCR 클라이언트 (--url / --image / --task)
└── docs/
    └── troubleshooting.md      # T4 vLLM 함정 3종 심층 정리
```

> `scripts/*`는 **Colab VM 안에서** 도는 코드입니다(`/content`, `localhost:8000` 참조).
> 로컬 맥에서 `python`으로 직접 실행하는 용도가 아니라, `colab exec`로 원격 커널에 전달했습니다.
> 로컬에서 공개 URL로 호출할 때는 `client/ocr_client.py`를 쓰세요.

---

## 재현 방법 (처음부터)

### 0. 사전 준비
```bash
# google-colab-cli 설치 및 로그인은 완료되어 있다고 가정
colab new --gpu t4          # 새 T4 세션 생성 -> 세션 ID(예: e87c7c) 확보
colab sessions              # 활성 세션 확인
```
> `TooManyAssignmentsError`(HTTP 412)가 나면 이미 세션이 떠 있는 것.
> `colab stop -s <old>` 로 정리 후 다시 시도.

### 1. 환경 확인
```bash
colab exec -s <SESS> -f scripts/01_probe_env.py  --timeout 120
colab exec -s <SESS> -f scripts/02_probe_disk.py --timeout 60
```

### 2. vLLM 설치 (백그라운드 + 폴링)
```bash
colab exec -s <SESS> -f scripts/03_start_install.py --timeout 60
# 완료까지 반복:
colab exec -s <SESS> -f scripts/04_poll_install.py  --timeout 200
```

### 3. CUDA 13 런타임 문제 해결 확인
```bash
colab exec -s <SESS> -f scripts/05_diag_cuda.py   --timeout 90
colab exec -s <SESS> -f scripts/06_test_import.py --timeout 200   # -> VLLM_OK 0.24.0
```

### 4. 서버 기동
```bash
colab exec -s <SESS> -f scripts/07_check_repo.py   --timeout 90
colab exec -s <SESS> -f scripts/08_start_server.py --timeout 60
# "health"가 모델 목록을 반환할 때까지 반복:
colab exec -s <SESS> -f scripts/09_poll_server.py  --timeout 120
```

핵심 serve 명령 (08_start_server.py 내부):
```bash
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
vllm serve PaddlePaddle/PaddleOCR-VL-1.6 \
  --dtype float16 --trust-remote-code \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 --max-num-batched-tokens 16384 \
  --enforce-eager --port 8000
```

### 5. OCR 검증
```bash
colab exec -s <SESS> -f scripts/10_test_ocr.py --timeout 180    # 로컬
```

### 6. 인터넷 공개 (cloudflared, 무료·가입 불필요)
```bash
colab exec -s <SESS> -f scripts/11_start_tunnel.py --timeout 200
colab exec -s <SESS> -f scripts/12_get_url.py      --timeout 60   # -> https://xxxx.trycloudflare.com
```
발급된 URL로 로컬 맥에서:
```bash
python client/ocr_client.py --url https://xxxx.trycloudflare.com --image sample.png --task OCR
```

### 7. 정리 (teardown)
```bash
colab exec -s <SESS> -f scripts/14_cleanup.py --timeout 60   # 터널/서버 종료 + 임시파일 삭제
colab stop -s <SESS>                                         # 세션 종료 -> GPU 쿼터 해제
```

---

## 프롬프트로 태스크 전환

PaddleOCR-VL은 텍스트 프롬프트로 인식 종류를 바꾼다:

| 프롬프트 | 인식 대상 |
|---|---|
| `OCR:` | 일반 텍스트 |
| `Table Recognition:` | 표(HTML/구조화) |
| `Formula Recognition:` | 수식(LaTeX) |

---

## 주의사항

- **휘발성**: 서버·터널은 세션 커널의 백그라운드 프로세스. 세션 종료(유휴 90분 / 최대 12시간)와 함께 소멸.
- **공개 URL 보안**: Quick Tunnel URL은 **인증 없는 공개 엔드포인트**. 아는 사람이면 누구나 당신의 GPU로 추론 가능 -> 데모 후 반드시 터널 종료. 최소 방어가 필요하면 `vllm serve ... --api-key <KEY>`.
- **URL 비고정**: Quick Tunnel은 재시작마다 URL이 바뀜. 고정 주소가 필요하면 Cloudflare 계정+도메인(무료 티어) 기반 Named Tunnel 사용.
