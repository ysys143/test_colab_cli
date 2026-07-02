"""07 - HuggingFace repo id 존재 확인.
실행:  colab exec -s <SESS> -f scripts/07_check_repo.py --timeout 90
목적:  잘못된 repo id로 긴 모델 다운로드를 낭비하지 않도록 사전 검증.
비고:  HF_TOKEN 미설정 경고는 무해(public repo). PaddleOCR-VL-1.6 은 public.
"""
from huggingface_hub import model_info
for rid in ['PaddlePaddle/PaddleOCR-VL-1.6',
            'PaddlePaddle/PaddleOCR-VL',
            'PaddlePaddle/PaddleOCR-VL-1.5-0.9B']:
    try:
        mi = model_info(rid)
        print('OK  ', rid, '| siblings:', len(mi.siblings), '| sha:', mi.sha[:8])
    except Exception as e:
        print('FAIL', rid, '|', type(e).__name__, str(e)[:120])
