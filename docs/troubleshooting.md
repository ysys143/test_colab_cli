# Troubleshooting — Colab T4에서 vLLM + PaddleOCR-VL

이 실험에서 실제로 부딪힌 문제와 해결책. Tesla T4(compute 7.5 / Turing), vLLM 0.24.0,
torch 2.11+cu128, 드라이버 580.82.07(CUDA 13.0) 기준.

---

## 0. TooManyAssignmentsError (HTTP 412) — 세션 생성 실패

```
TooManyAssignmentsError: Failed to issue request POST .../assign?...&variant=GPU&accelerator=T4:
Precondition Failed
```

- **원인**: 코드 버그가 아니라 **계정의 동시 세션 한도**. 이미 세션이 떠 있으면 새 배정이 412로 거부됨.
- **해결**:
  ```bash
  colab sessions              # 활성 세션 확인
  colab stop -s <OLD_SESS>    # 안 쓰는 세션 종료
  colab new --gpu t4
  ```
- **교훈**: IDLE 세션도 GPU 슬롯을 계속 점유한다. 작업이 끝나면 `colab stop` 습관화.

---

## 1. ImportError: libcudart.so.13 — vLLM import 실패

```
File ".../vllm/platforms/cuda.py", line 22, in <module>
    import vllm._C_stable_libtorch
ImportError: libcudart.so.13: cannot open shared object file: No such file or directory
```

- **원인**: vLLM 0.24.0은 `cp38-abi3` + `_C_stable_libtorch` 빌드(PyTorch **stable ABI**).
  그래서 torch를 안 건드리고 설치되지만(torch 2.11 유지), **CUDA 13 런타임(.so.13)**에 링크돼 있다.
  pip가 `nvidia-*-cu13` 패키지를 site-packages에 깔지만 동적 링커 경로엔 없어 dlopen 실패.
- **확인** (`scripts/05_diag_cuda.py`):
  - 드라이버 CUDA: `580.82.07 ... CUDA Version: 13.0` -> CUDA 13 지원 OK
  - `.so.13` 위치: `/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcudart.so.13`
- **해결**: 실행 전 `LD_LIBRARY_PATH`에 cu13 경로 추가.
  ```bash
  export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
  ```
- **왜 안전한가**: torch는 `libcudart.so.12`, vLLM은 `libcudart.so.13`으로 **soname이 달라**
  동시에 로드돼도 충돌하지 않는다. Python 프로세스 안에서 `os.environ`만 바꾸면 이미 시작된
  프로세스엔 안 먹으니, **서버 기동 bash 명령에서 export** 하거나 subprocess env로 넘겨야 한다.

---

## 2. bf16 미지원 — dtype 캐스팅

```
WARNING [model.py:2063] Casting torch.bfloat16 to torch.float16.
```

- **원인**: 모델 카드는 bf16 권장이지만 **T4(Turing)는 bf16 텐서코어가 없다**(Ampere sm80+ 필요).
  `torch.cuda.is_bf16_supported()`가 True를 반환해도(소프트웨어 지원) vLLM은 자체적으로 거부/캐스팅.
- **해결**: `vllm serve ... --dtype float16`. 명시하면 vLLM이 bf16 가중치를 fp16으로 캐스팅해 로드.
- **품질**: OCR(순전파만)에서는 fp16으로 인한 저하 사실상 없음. fp16은 정밀도(가수부 10bit)가
  높은 대신 표현 범위가 좁지만, 추론 전사 태스크엔 충분.

---

## 3. FlashAttention2 미지원 — 어텐션 백엔드 자동 폴백

```
ERROR [fa_utils.py:177] Cannot use FA version 2 ... FA2 is only supported on devices with
compute capability >= 8
INFO  [mm_encoder_attention.py:373] Using AttentionBackendEnum.TORCH_SDPA for MMEncoderAttention.
INFO  [cuda.py:480] Using TRITON_ATTN attention backend out of potential backends:
['TRITON_ATTN', 'FLEX_ATTENTION'].
WARNING [topk_topp_sampler.py:62] FlashInfer top-p/top-k sampling unavailable: unsupported
compute capability 7.5; falling back.
```

- **원인**: FlashAttention2, FlashInfer 샘플러 모두 sm80+ 요구. T4는 sm75.
- **해결**: **아무것도 안 해도 됨**. vLLM이 자동으로
  - 비전 인코더 -> `TORCH_SDPA`
  - LLM 디코더 -> `TRITON_ATTN`
  - 샘플러 -> 네이티브 폴백
  을 선택한다. 별도 `VLLM_ATTENTION_BACKEND` 지정 불필요. (xformers도 불필요/미설치 상태로 동작.)

---

## 4. KV cache OOM — max_num_batched_tokens

- **증상**(참고 사례): Baidu 기본값 `max_num_batched_tokens=131072`로 서버가
  `No available memory for the cache blocks`로 실패.
- **해결**: T4에선 `--max-num-batched-tokens 16384 --max-model-len 16384 --gpu-memory-utilization 0.85`.
  본 실험에선 KV cache 동시성 35.5x 확보, OOM 없음.
- **참고**: `--enforce-eager`로 torch.compile/CUDA graph를 끄면 컴파일 비용/메모리를 줄여 첫 기동이 안정적.

---

## 5. Docker 경로 불가 — 직접 서빙

- 모델 카드의 vLLM 공식 경로는 **Baidu 커스텀 Docker 이미지**
  (`paddleocr-genai-vllm-server`)를 쓰는데, **Colab은 Docker 데몬이 없어 불가**.
- 대신 메인라인 `pip install vllm`(0.24.0, 2025-11부터 PaddleOCR-VL 지원)으로 직접 `vllm serve`.
  아키텍처 `PaddleOCRVLForConditionalGeneration`으로 정상 인식됨.

---

## 6. 외부 접근 — scp/포트개방 대신 아웃바운드 터널

- Colab VM은 **공인 IP 없이 NAT/방화벽 뒤**. 인바운드가 원천 차단이라:
  - scp/ssh 접속: **불가**
  - 로컬 방화벽(iptables) 개방: **무의미**(막는 건 Google 엣지망, 통제 밖)
- **파일 전송**: `colab upload` / `colab download` (인증 터널 경유, scp 대체).
- **포트 공개**: cloudflared Quick Tunnel 등 **아웃바운드** 터널로 우회.
  VM이 먼저 밖으로 나가 파이프를 뚫고, 외부 요청이 역방향으로 들어온다.
  - 무료·가입 불필요, URL은 재시작마다 변경, 인증 없음(보안 주의).
  - 고정 URL 필요 시 Cloudflare 계정+도메인(무료 티어) 기반 Named Tunnel.

---

## 실측 타임라인 (참고)

| 단계 | 소요 |
|---|---|
| `pip install vllm` (다운로드+언팩, ~1.5GB 휠들) | 수 분 |
| 가중치 다운로드 (1.79 GiB) | 약 22초 |
| 가중치 로드 (GPU) | 1.82 GiB / 약 24초 |
| 엔진 초기화 (profile + KV cache + warmup) | 약 27초 |
| OCR 추론 (4줄 이미지) | 즉시, completion 49 tokens |
