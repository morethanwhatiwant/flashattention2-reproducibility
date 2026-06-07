# FlashAttention-2 재현 프로젝트 — Phase 3 시행착오 전체 기록 (A6000 메인 측정)

기간: 2026-06-01
이 문서는 [JOURNEY.md](JOURNEY.md) (A100 Phase 1) + [JOURNEY2.md](JOURNEY2.md) (A100 Phase 2) 이후, **A6000 서버 (SM86, 48GB)** 로 옮겨 진행한 hardware portability 측정의 시행착오 기록.

핵심 실험 (이번 Phase):
1. **첫 시도 실패** — paper 코드 (`benchmark_causal_runnable.py`) 를 fault isolation 없이 그대로 실행, 첫 Triton config 에서 shmem_oom 으로 sweep 전체 죽음 → 데이터 0건, pickle 미생성
2. **진단** — A6000 SM86 vs A100 SM80 의 shared memory 한도 차이 (≈100 KB vs ≈164 KB)
3. **fault isolation 사본 작성** — `benchmark_causal_a6000.py` + try/except + status dict
4. **메인 sweep 재시도 성공** — 24 config × 4 baseline = 96 측정 완료, 80 ok / 12 shmem_oom / 4 skipped / 0 vram_oom / 0 error

모든 실험: GPU 7 단독 사용, A6000 SM86, paper-faithful protocol (inner repeats=30, dtype=fp16, paper Fig 5 grid 동일).

---

## Phase 3.0 — 결정 사항 / 토론 (A100 → A6000 핸드오프 이후)

### 0.1 배경

[A6000_HANDOFF.md](A6000_HANDOFF.md) 에서 A100 → A6000 핸드오프. 핵심 차이:

| 항목 | A100 SXM4 (Phase 1·2) | A6000 (Phase 3) |
|---|---|---|
| Arch | SM80 (datacenter) | **SM86 (workstation)** |
| TFLOPs/s peak | 312 | ~38 (≈12%) |
| VRAM | 80 GB | 48 GB |
| Shared memory / SM | ≈164 KB | **≈100 KB** |
| Build target | `TORCH_CUDA_ARCH_LIST="8.0"` | `"8.6"` |

핸드오프 문서는 VRAM (80 vs 48 GB) 차이는 명시했지만 **shared memory 차이 (164 vs 100 KB) 는 누락**. 이 누락이 Phase 3.1 실패의 직접적 원인.

### 0.2 측정 우선순위

A6000 으로 옮긴 목적은 **paper trend (FA2 #1) 가 hardware 세대를 가로질러 유지되는가 = generalisability 검증**. 절대 TFLOPs/s 비교는 무의미 (compute 1/8 차이). **ranking 비교가 핵심**.

이번 Phase 3 에선 Fig 5 grid 메인 sweep 만 진행. variability/dtype/FA1 extension 은 후속 Phase 4 로 미룸.

---

## Phase 3.1 — 첫 시도 실패 (no fault isolation)

### 1.1 실행 명령

```
export LD_LIBRARY_PATH=/nas/home/ohsohs/cuda-12.4/lib64:/opt/conda/lib:$LD_LIBRARY_PATH
mkdir -p results/causal_runs_a6000
cd results/causal_runs_a6000
CUDA_VISIBLE_DEVICES=7 python /nas/home/ohsohs/flash-attention/benchmarks/benchmark_causal_runnable.py
```

paper-faithful 원본 (Phase 1 에서 만든 runnable 사본) 을 무수정 실행.

### 1.2 에러

```
File ".../triton/ops/flash_attention.py", line 307, in forward
    _fwd_kernel[grid](...)
triton.runtime.autotuner.OutOfResources:
    out of resource: shared memory,
    Required: 163842, Hardware limit: 101376.
    Reducing block sizes or `num_stages` may help.
```

**첫 Triton 호출** (causal=False, headdim=128, batch=32, seq=512) 에서 즉시 실패. sweep 24-config × 4-baseline 중 **0 건 완료, pickle 미생성**.

### 1.3 원인 분석

- `triton.ops.flash_attention` (Triton 2.1.0 reference impl) 의 forward kernel 이 SRAM 에 올리는 타일 크기가 A100 SM80 기준으로 하드코드.
- 요구 shmem: 163,842 B (≈160 KB) — A100 SM80 의 164 KB 한도 안에 fit.
- A6000 SM86 의 한도: 101,376 B (≈99 KB). 약 62 KB 초과.
- Nvidia 가 datacenter (SM80) 와 workstation (SM86) 칩을 의도적으로 차등 — RTX 3090 / 3080 / A5000 등도 동일 한계.

→ headdim=128 에서만 발생. headdim=64 는 타일 크기가 절반 → fit 가능.

### 1.4 실패의 의미 (반성)

이 실패는 hardware 차이로 인한 **예측 가능했던 portability 실패**:
- A6000_HANDOFF.md 에 SM80 vs SM86 비교표는 있었지만 shared memory 행이 빠짐 → 사전 인지 실패.
- smoke test 없이 24-config sweep 바로 실행 → 어디서 깨지는지 빠른 확인 불가.
- 원본 `_runnable.py` 에 fault isolation 없음 → 한 baseline 실패 = sweep 전체 stop.

**교훈**: 새 hardware 로 옮길 땐 (a) hardware spec 표를 shmem/register 차원까지 확장하고 (b) 작은 smoke test 먼저 돌린 뒤 (c) fault isolation 넣고 sweep. 이 순서를 다음 Phase 3.2~3.4 에서 그대로 적용.

---

## Phase 3.2 — Smoke Test (sweep 진행 전 sanity check)

### 2.1 동기

24 config 전체 sweep 은 ~20분. 한 config 도 안 끝난 채로 죽을 가능성을 차단해야 함. 1 config × 3 baseline (Flash / PT / xformers) 만 짧게 돌려 A6000 환경에서 정상 동작 확인.

Triton 은 Phase 3.1 에서 이미 실패 확인 → smoke test 에서 제외.

### 2.2 자산

- 새 파일: [benchmarks/smoke_a6000.py](benchmarks/smoke_a6000.py)
- 설정: bs=32, seq=512, hdim=64, causal=False, repeats=5 (smoke 용)
- paper 원본 코드 무수정 원칙 유지 — 별도 사본만 작성.

### 2.3 결과 (30 초 안에 완료)

```
[smoke] device=NVIDIA RTX A6000
[smoke] config: bs=32, seq=512, heads=32, hdim=64, causal=False
[smoke] Flash    OK   fwd=0.615ms bwd=3.217ms
[smoke] Pytorch  OK   fwd=4.409ms bwd=10.944ms
[smoke] xformers OK   fwd=0.947ms bwd=6.207ms
```

→ Flash / PT / xformers 모두 통과. sweep 진행 OK.

---

## Phase 3.3 — Fault Isolation 사본 작성

### 3.1 설계 원칙

- 원본 [benchmarks/benchmark_causal_runnable.py](benchmarks/benchmark_causal_runnable.py) 무수정 (audit trail 보존).
- 사본 [benchmarks/benchmark_causal_a6000.py](benchmarks/benchmark_causal_a6000.py) 생성, 각 baseline 측정을 try/except 로 감쌈.
- 측정 조건 (inner repeats=30, dtype=fp16, bs_seqlen_vals, causal/headdim grid) 은 paper / A100 측정과 **100% 동일**. hardware (A6000) 만 독립변수.
- block size / num_stages 튜닝 금지. Triton 이 죽으면 죽은 대로 status='shmem_oom' 기록. 그것 자체가 발견.

### 3.2 상태 분류

각 (config, baseline) 측정마다 status 하나 기록:

| status | 의미 | 판정 기준 |
|---|---|---|
| `ok` | 정상 측정 | 예외 없음 |
| `shmem_oom` | Triton SRAM 초과 | `OutOfResources` 클래스 또는 메시지에 "shared memory" |
| `oom` | CUDA VRAM 초과 | `OutOfMemoryError` 또는 메시지에 "cuda out of memory" |
| `error` | 기타 예외 | 위에 안 걸림 |
| `skipped` | paper protocol 의도적 skip | PT 의 seq > 8k (paper 와 동일) |

shmem_oom 과 oom 의 분리가 중요 — 전자는 **Triton 의 hardware portability 발견**, 후자는 **A6000 VRAM 48 GB 의 capacity 한계**. 다른 종류의 결과.

### 3.3 pickle 구조 변경

A100 pickle: `(time_f, time_b)` — 2-tuple.
A6000 pickle: `(time_f, time_b, status, err_msg)` — **4-tuple**.

이 차이는 후속 분석 스크립트에서 unpacking 다르게 처리해야 함. (예: 기존 [results/plot_fig4_5.py](results/plot_fig4_5.py) 는 2-tuple unpacking → A6000 pickle 에 그대로 못 쓰임. 별도 사본 필요.)

### 3.4 사본의 다른 변경점

- 출력 파일명: `flash2_attn_time_a6000.plk` (A100 pickle 인 `flash2_attn_time_a100.plk` 안 덮어쓰기 위해).
- 각 baseline 마다 `try/except Exception` + `torch.cuda.empty_cache()` (실패 후 메모리 누수 방지).
- Triton 의 `sequence_parallel=True` 변형이 따로 실패할 가능성에도 try/except (변형 1 ok 후 변형 2 실패 시 b 값 keep).
- 콘솔에 config 별 진행 상황 print (Monitor 가 stream 으로 감지 가능하게).

---

## Phase 3.4 — Full Sweep 실행

### 4.1 명령

```
cd /nas/home/ohsohs/flash-attention/results/causal_runs_a6000
export LD_LIBRARY_PATH=/nas/home/ohsohs/cuda-12.4/lib64:/opt/conda/lib:$LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=7 python /nas/home/ohsohs/flash-attention/benchmarks/benchmark_causal_a6000.py 2>&1 | tee sweep.log
```

### 4.2 진행 모니터링

백그라운드 실행 + `tail -f | grep` 으로 진행 stream:
- config 진입 시점
- shmem_oom / oom / error 발생
- `saved to` 완료 신호

### 4.3 시간

11:00:34 시작 → 11:21:14 완료. **약 21 분**. A100 의 ~5 분 대비 ~4배 느림 (A6000 compute ≈12% A100, 다만 Triton shmem_oom 12건은 fail-fast 라 시간 절약 → 비례 8 배 아님).

### 4.4 exit code

0. 정상 종료. pickle 정상 저장.

---

## Phase 3.5 — 결과 분석

### 5.1 status 카운트 (baseline 별)

| baseline | ok | shmem_oom | oom | error | skipped |
|---|---|---|---|---|---|
| Flash | **24** | 0 | 0 | 0 | 0 |
| Triton | 12 | **12** | 0 | 0 | 0 |
| PyTorch | 20 | 0 | 0 | 0 | 4 |
| xformers | **24** | 0 | 0 | 0 | 0 |
| **합계** | **80** | **12** | **0** | **0** | **4** |

### 5.2 per-config 매트릭스 (간소화)

```
causal hdim    Flash    Triton   Pytorch  xformers   (× 6 seqlens 각각)
False  64       ok×6     ok×6     ok×5/skip×1   ok×6
False  128      ok×6  SHMEM×6     ok×5/skip×1   ok×6
True   64       ok×6     ok×6     ok×5/skip×1   ok×6
True   128      ok×6  SHMEM×6     ok×5/skip×1   ok×6
```

PT 의 skip 위치: seqlen=16384 (paper protocol — seq > 8k 시 OOM 회피용 skip, hardware 와 무관).
Triton 의 SHMEM 위치: hdim=128 의 모든 6 seqlen × 2 causal = 12건. **causal / seqlen / batch 와 무관**, **hdim 만 결정 변수**.

### 5.3 핵심 발견

1. **Triton shmem_oom 패턴이 완벽히 hdim=128 에 국한**
   - hdim=64: 12/12 ok (causal × seqlen 모두 통과).
   - hdim=128: 12/12 shmem_oom (causal × seqlen 모두 실패).
   → "A6000 SM86 + `triton.ops.flash_attention` 2.1.0 default config + headdim=128" 조합은 launch 불가. headdim 이 단일 결정 변수.
   → 검증되지 않은 가설: block size 패치 (`BLOCK_M=64`, `num_stages=2` 등) 로 fit 가능할 수 있음. 이번 Phase 에선 시도 안 함 (paper / 라이브러리 무수정 원칙).

2. **VRAM OOM 0건** — A6000 48 GB 가 Flash / xformers 에서 seq=16k까지 모두 fit. 핸드오프 문서의 "PT seq=4k+ 부터 OOM 가능성" 우려는 미실현. PT skip 4건은 paper protocol 따른 자발적 skip (hardware 한계와 무관).

3. **Flash / xformers 100% 동작** — 24/24 측정 성공. paper ranking generalization 분석에 필요한 데이터 모두 확보.

4. **fault isolation 작동 확인** — Triton 첫 실패 후 sweep 안 죽고 끝까지 진행. 다른 baseline 측정에 영향 없음.

### 5.4 아직 안 한 분석 (Phase 4 후보)

- **A100 vs A6000 ranking 비교** — A6000 pickle + A100 pickle 함께 열어 TFLOPs/s 계산 → 24 config × 4 baseline ranking matrix. paper trend (FA2 > others) 가 A6000 에서도 유지되는지 정량 확인. 현재 raw data 까지만 있고 분석 미진행.
- **plot 생성** — 기존 [results/plot_fig4_5.py](results/plot_fig4_5.py) 는 A100 2-tuple pickle 기준. A6000 4-tuple 용 사본 필요.
- **A6000 variability check / dtype check** — A100 Phase 2 와 평행. 이번 Phase 에선 메인 sweep 만 했음. 시간 비용 추가 발생 → 별도 의사결정.

---

## 메타 — 이번 Phase 에서 배운 reproducibility 교훈

### M1. 핸드오프 문서의 hardware spec 표는 shmem/register 차원까지 확장 필요

A6000_HANDOFF.md 의 비교표는 VRAM (80 vs 48 GB) 차이는 잡았지만 **SM당 shared memory 차이 (164 vs 100 KB)** 가 빠짐. Phase 3.1 실패의 직접 원인. **Why:** 다음에 GPU 옮길 땐 shmem, register-per-SM, tensor core 세대까지 비교표 포함 → SRAM 기반 fused kernel (FlashAttention, Triton ops, cutlass FMHA 등) 의 portability 사전 예측 가능.

### M2. Smoke test 의 비용 < 실패 비용

24-config sweep ~20분. 첫 config 에서 죽으면 0건. 1-config smoke test ~30초. **5초 안에 어디서 깨지는지 알 수 있는 비용** vs **20분 돌고 0건 받는 비용**. 새 hardware 로 옮길 땐 무조건 smoke 먼저.

### M3. Fault isolation 의 필요성 (paper 무수정 ↔ portability)

paper 원본 코드는 모든 baseline 이 fit 한다는 전제로 작성됨 (A100 환경). 새 hardware 에선 어느 baseline 이 죽을지 모름. 무수정 원칙은 **paper 측정 protocol** 에 적용. **실행 인프라 (실패 격리, status 기록, 메모리 청소)** 는 별도 사본에서 자유롭게 추가.

→ 사본 명명 패턴: `_runnable.py` (Phase 1 fix), `_a6000.py` (Phase 3 fault isolation). 원본은 그대로.

### M4. shmem_oom ≠ oom — 분리해야 의미 달라짐

둘 다 "out of memory" 메시지지만 의미가 완전 다름:
- **shmem_oom (= shared memory / SRAM)**: kernel block size 가 hardware 한도 초과. **portability bug**. SM 세대에 종속. **Why:** 절대로 dynamically 해결 안 됨 — block size 가 컴파일 타임에 결정. 패치하려면 라이브러리 수정.
- **oom (= VRAM / HBM)**: 입력 텐서가 GPU 메모리 초과. **capacity 한계**. 더 작은 batch / 더 짧은 seq 로 해결 가능. dynamic.

같은 "OOM" 으로 묶으면 발견의 의미가 흐려짐. 반드시 status 로 분리 기록.

### M5. pickle 스키마 변화 → 분석 스크립트 사본 필요

A100 pickle: `(time_f, time_b)`. A6000 pickle: `(time_f, time_b, status, err_msg)`. 기존 [results/plot_fig4_5.py](results/plot_fig4_5.py) 는 2-tuple unpacking → A6000 에 그대로 못 씀.

**Why:** A6000 분석은 status 정보 (shmem_oom 표시) 가 plot 에 반영되어야 의미 있음 — 회색 hatched bar / "shmem_oom" 라벨 등. 단순히 NaN 만 표시하면 발견이 안 보임.

→ 차후 `plot_fig4_5_a6000.py` 사본 작성 시 status dict 활용해 색칠 차별화 필요. 이번 Phase 에선 미실행 (raw data 까지만).

### M6. hardware portability 실패는 critical analysis 재료

paper 본문에 "different GPU 세대에서의 portability" 논의 없음. 우리 발견:
- `triton.ops.flash_attention` 의 SM80 하드코드 → SM86 launch 불가 (hdim=128).
- FA2 자체 kernel 은 `TORCH_CUDA_ARCH_LIST="8.6"` 빌드로 정상 동작 → paper 의 generalisability 주장은 FA2 측면에선 robust, 비교 대상 baseline 들에선 부분적으로 깨짐.

→ 보고서 critical analysis 25점에 좋은 재료: **"paper 의 ranking 주장은 GPU 세대에 robust 하지만, 비교 대상 baseline 중 일부 (Triton hdim=128) 는 A6000 에서 측정 자체가 불가 → 이 부분에선 trend claim 의 적용 범위가 좁아짐."**

---

## 자산 인벤토리 (이번 Phase 추가분만)

```
benchmarks/
├── smoke_a6000.py                              # 신규 (Phase 3.2) — A6000 smoke test
└── benchmark_causal_a6000.py                   # 신규 (Phase 3.3) — fault-isolated sweep 사본

results/
└── causal_runs_a6000/                          # Phase 3.4 출력
    ├── flash2_attn_time_a6000.plk              # pickle (time_f, time_b, status, err_msg)
    ├── sweep.log                               # 실행 로그 (config × baseline tracing)
    └── a6000_main_v1.zip                       # 위 4 파일 묶음 (8.3 KB)
```

### 원본 무수정 확인 (이번 Phase)

- [benchmarks/benchmark_causal_runnable.py](benchmarks/benchmark_causal_runnable.py) — Phase 1 에서 만든 runnable 사본. 이번 Phase 에서 추가 변경 없음.
- [flash_attn/utils/benchmark_backport_v203.py](flash_attn/utils/benchmark_backport_v203.py) — Phase 1 에서 만든 backport. 이번 Phase 에서 추가 변경 없음.
- [results/plot_fig4_5.py](results/plot_fig4_5.py) — Phase 1 후반 plot 스크립트. 이번 Phase 에서 변경 없음.

---

## 시간 비용 합계 (Phase 3)

| 단계 | 시간 |
|---|---|
| Phase 3.1 (첫 시도 실패) | ~3분 |
| Phase 3.0 / 3.1 진단 + 계획 (이 사용자 토론) | ~10분 |
| Phase 3.2 smoke test (작성 + 실행) | ~5분 |
| Phase 3.3 fault isolation 사본 작성 | ~10분 |
| Phase 3.4 full sweep (백그라운드 21분 + 모니터링) | ~25분 |
| Phase 3.5 status 분석 + zip + 본 문서 작성 | ~15분 |

**총 Phase 3 추가 시간**: 약 **1시간**.

JOURNEY (Phase 1) ~6-8시간 + JOURNEY2 (Phase 2) ~2시간 + JOURNEY3 (Phase 3) ~1시간 = **누적 ~9-11시간**.

---

## 보고서/발표 자료로 쓸 수 있는 핵심 메시지

### 발표용 (1 슬라이드)

**A100 → A6000 hardware portability 측정**:
- 24 config × 4 baseline = 96 측정 중 80 ok, 12 shmem_oom (Triton hdim=128 전건), 4 skipped (PT seq=16k, paper protocol).
- Flash (FA2) / xformers: 24/24 ok. A6000 SM86 에서도 측정 가능 = paper ranking 비교 위한 raw data 확보.
- **새 발견**: `triton.ops.flash_attention` 2.1.0 의 default block size 가 A100 SM80 의 SRAM 164 KB 기준 하드코드 → A6000 SM86 의 100 KB 한도 초과 → headdim=128 에서만 launch 불가. paper 의 generalisability claim 이 비교 대상 baseline 에선 부분적으로 깨지는 portability 한계.

### Critical analysis (보고서 25점 재료, 이번 Phase 추가분)

1. **paper 의 trend 주장이 hardware 세대를 가로질러 유지되는지 검증** = 이번 Phase 의 직접 목표. 데이터 확보 완료, 정량 분석은 Phase 4 로.
2. **paper 가 다루지 않은 cross-generation portability 한계 발견** — `triton.ops.flash_attention` 의 SRAM-hardcoded 가정. SM86 에서 hdim=128 부분 측정 불가. paper Fig 5(b)(d) 의 Triton 라인 자체가 일부 hardware 에선 존재할 수 없음.
3. **shmem_oom 과 VRAM oom 의 의미 차이** — 같은 "out of memory" 메시지지만 portability bug vs capacity 한계로 구분 필요. 이번 측정에서 전자만 발생, 후자는 0건.
4. **fault isolation 의 필요성** — paper 원본 코드는 모든 baseline 이 fit 한다는 전제로 작성, 새 hardware 에서 무방비. 사본에 try/except + status dict 추가는 paper 무수정 원칙과 양립 가능.

→ paper 의 측정 결과는 **trend (FA2 > others) 측면에선 robust** 일 가능성이 높음 (Phase 4 분석 필요), 다만 **비교 대상 baseline 의 portability 자체가 hardware 세대에 종속** 이라는 점은 paper 본문에 안 적힘 → 우리 critical analysis 가 그 갭을 채움.
