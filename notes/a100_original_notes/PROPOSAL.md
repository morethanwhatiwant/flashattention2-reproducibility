# FlashAttention-2 재현 프로젝트 Proposal

논문: Dao, T. (2023). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. arXiv:2307.08691
재현 대상 commit: `4f285b3` (tag `v2.0.0`, 2023-07-17)
하드웨어: NVIDIA A100-SXM4-80GB ×8 (페이퍼 Fig 4-6와 1:1 동일)
재현 기간: 2026-05 ~ 14주차

---

## 1. 목표

페이퍼의 핵심 주장 — "FA2는 A100에서 standard PyTorch attention 대비 약 2× 속도, peak FLOPs의 73% 달성"  — 을 **페이퍼와 동일한 GPU에서 독립적으로 재현·검증·일반화**.

가이드라인 평가 기준 맵핑:

| 항목 | 점수 | 우리 대응 |
|---|---|---|
| 재현 충실도 | 30 | Fig 5 (forward) 24점 + Fig 6 (backward) 24점, baseline 5종 (PyTorch math, FA1, xformers, Triton FA, FA2) 동일 비교 |
| 추가 실험·분석 | 25 | (a) toolchain drift 분석, (b) SDPA backend 함정, (c) hdim 192/256 일반화, (d) causal block-skip 1.7-1.8× 정밀 검증 |
| 보고서 | 20 | REPRODUCTION_LOG.md → 정식 PDF 보고서, 그래프 페이퍼 vs 우리 오버레이 |
| 코드 | 15 | GitHub 공개 fork, README, env.sh, requirements.txt, seed 고정, 결과 CSV/wandb |
| 발표 | 10 | 12분 발표자료 |

---

## 2. 재현 Scope

### 페이퍼 Figure 별 재현 여부

| Figure | 내용 | 재현 |
|---|---|---|
| Fig 1, 2 | 알고리즘 다이어그램 | 개념도 — 코드에서 검증 |
| Fig 3 | Warp partitioning (split-Q) | 개념도 — `csrc/flash_attn/src` 코드 검증 |
| **Fig 4** | fwd+bwd 속도, A100 | ✅ Fig 5 + Fig 6 합산 자동 도출 |
| **Fig 5** | **forward 속도, A100, 4 subplot × 6 seqlen × 5 구현** | ✅ **메인 타겟** |
| **Fig 6** | **backward 속도, A100** | ✅ |
| Fig 7 | fwd+bwd, H100 | ❌ A100 서버만 보유 |
| Table 1 | end-to-end GPT 학습 | ❌ 자원 한계 |

### 비교 대상 (Baselines)

페이퍼와 완전 동일 비교를 목표 — 5종 모두:

| 이름 | 패키지 | 설치 방법 | 비고 |
|---|---|---|---|
| **PyTorch (math)** | torch | 이미 깔림 | SDPA `enable_math=True` 강제, **eager attention 모드** |
| **FlashAttention-1** | flash-attn v1.0.x | 별도 venv | 페이퍼 baseline (FA1과의 비교) |
| **xformers** | xformers | uv pip install | Facebook 구현 |
| **FlashAttention Triton** | (FA 레포 안 `flash_attn_triton.py`) | 같은 venv | Phil Tillet 구현 |
| **FlashAttention-2** | flash-attn 2.0.0 | ✅ 이미 빌드됨 | 페이퍼 본 작품 |

### 측정 grid (Fig 5 기준)

- **seqlen**: 512, 1k, 2k, 4k, 8k, 16k
- **head dim**: 64, 128
- **causal**: True, False
- **dtype**: bf16 (페이퍼 기본). fp16 spot-check.
- **batch**: 16384 / seqlen (페이퍼와 동일 — 총 16k 토큰 유지)
- **heads**: 16 (hidden=2048 / hdim)
- 즉 6 × 2 × 2 = 24점 × 5 구현 = 120 측정 per figure
- Fig 5 + Fig 6 = 240 측정 + 추가 일반화 실험

---

## 3. Phase 단계별 계획

```
                          [현재 = 2주차 시작]
                                 │
                                 ▼
 Phase 0  ✅  환경 구축 (1주차)
              ├─ FA2 v2.0.0 빌드 완료
              ├─ Sanity check ✅
              └─ Fig 5(b) 1점 측정 ✅

 Phase 1  🔄  Baseline 정상화 (이번 주)
              ├─ PyTorch SDPA backend 검증 (어느 backend 선택되는지)
              ├─ math-only baseline 강제 측정
              ├─ FA1 / xformers / Triton FA 설치
              └─ 5개 baseline에서 같은 1점 (seqlen=2k, hdim=128, non-causal) 측정 비교

 Phase 2  ⏭  Fig 5 전체 재현 (2-3주차)
              ├─ benchmark_fwd.py 작성 — 24점 × 5구현 자동 sweep
              ├─ CSV 저장 + 페이퍼와 동일 layout으로 plotting
              └─ 페이퍼 값 vs 우리 값 overlay

 Phase 3  ⏭  Fig 6 (backward) 재현 (4주차)
              ├─ benchmark_bwd.py (backward 측정 — autograd 트리거)
              └─ 동일 24점 × 5구현 sweep

 Phase 4  ⏭  비판적 분석 (5-7주차)
              ├─ 페이퍼-우리 값 갭의 원인 분석
              ├─ Toolchain drift (driver/CUDA/PyTorch 버전 효과)
              ├─ SDPA backend 함정 자세히
              ├─ Compile arch contamination (SM80+SM90 동시 빌드 영향)
              └─ 측정 protocol (clock lock, iter, warmup) 효과

 Phase 5  ⏭  일반화 실험 (8-11주차)
              ├─ hdim 192, 256 — 페이퍼는 64/128만. 73% peak 유지되나?
              ├─ Causal speedup 정밀 검증 — seqlen별 1.7-1.8× ratio 변화
              ├─ MQA/GQA (Llama-style)
              └─ Sliding window (Mistral-style)

 Phase 6  ⏭  정리 (12-13주차)
              ├─ 그래프 최종 정리
              ├─ 보고서 작성
              └─ GitHub 정리 (README, requirements, seed, env.sh)

 Phase 7  ⏭  발표 (14주차)
              └─ 12분 + 3분 Q&A
```

---

## 4. 환경 분리 전략

5개 baseline이 충돌할 수 있으므로 venv를 나눔:

| venv | 들어가는 것 |
|---|---|
| `~/flash-attention/.venv` (현재) | PyTorch + FA2 v2.0.0 (메인) |
| `~/flash-attention-fa1/.venv` | PyTorch + FA1 v1.0.x (예정) |
| `~/flash-attention/.venv` (공유) | xformers, Triton FA — 같은 venv에 추가 설치 가능하면 |

각 venv 진입 스크립트 → `env_fa2.sh`, `env_fa1.sh` 등.

---

## 5. 측정 protocol (모든 실험 공통)

- GPU: `CUDA_VISIBLE_DEVICES=0` (VLLM 점유 중인 2, 7 회피)
- GPU clock lock: `sudo nvidia-smi -lgc <clock>` — 가능하면. 권한 없으면 noise 분석으로 대체
- Warmup: 5 iter
- 측정: 30 iter 평균, CUDA Event 기반
- Seed: `torch.manual_seed(0)` 고정
- 결과: `results/<phase>/<config>.csv` 형식으로 저장
- 측정 동안 다른 작업 금지

---

## 6. 리스크 & 우회

| 리스크 | 대응 |
|---|---|
| FA1 빌드 실패 (v1.0.x는 더 옛 코드, toolchain drift 더 심함) | 별도 venv + Docker fallback. 안 되면 보고서에 명시. |
| xformers 버전이 페이퍼 시점과 다름 | 2023년 7월 stable (xformers 0.0.20대) 핀. |
| Triton FA 구현 여러 버전 존재 (openai/triton vs FA repo `flash_attn_triton.py`) | 페이퍼가 명시한 `flash_attn_triton.py` (당시 commit) 사용 |
| Measurement noise | clock lock + iter 늘리기 + 다중 run 평균 |
| 일정 지연 | Phase 5 일부 (sliding window 등) 시간 부족 시 축소. Phase 2-4가 최우선. |

---

## 7. 현재 상태 (2026-05-11)

- Phase 0 ✅ 완료
- Phase 1 🔄 시작 직전

## 8. 다음 액션

Phase 1 — PyTorch SDPA backend 정체부터 파악.
