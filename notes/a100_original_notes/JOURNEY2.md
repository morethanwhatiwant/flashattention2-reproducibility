# FlashAttention-2 재현 프로젝트 — Phase 2 시행착오 전체 기록 (보조 실험들)

기간: 2026-05-11 ~ 2026-05-31
이 문서는 [JOURNEY.md](JOURNEY.md) (Day 0~1, 초기 reproduction 완료) 이후 진행한 **4개 보조 실험**의 시행착오를 기록.

핵심 보조 실험:
1. **Variability check v1** (GPU 0) — single run 우연성 검증, 3 outer runs
2. **Variability check v2 / GPU 7** — GPU 0 contention 우려 해소, clean GPU 재측정
3. **Dtype generalisation** (FP16 vs BF16) — paper trend 의 dtype 일반화 검증
4. **FA1 extension** — FA1 의 variability + dtype 측정 (이전 보조 실험에서 누락된 baseline 보완)

모든 실험: paper 코드 무수정, 새 폴더에 격리, GPU 7 단독 사용 (variability v1 만 GPU 0 사용).

---

## Phase 2.0 — 결정 사항 / 토론 (5-baseline plot 이후)

### 0.1 추가 실험 후보 정리

[JOURNEY.md](JOURNEY.md) 의 마지막에서 paper Fig 4/5/6 v1 + v2 그래프 6장 완성. 이후 사용자가 추가 실험 후보 검토:

- **v3 — paper 시점 Triton 2.0.0 으로 재측정**: paper Fig 5 의 Triton 라인 (paper 149 vs 우리 178, +20%) 갭이 Triton 패키지 자체 진화 때문인지 확인. 위험: triton 2.0.0 의 `triton.ops.flash_attention` API 호환성, torch 2.1.2 와 ABI 충돌 가능.
- **v4 — inner repeats 30 → 100**: 측정 안정성 강화. 단 paper deviation.
- **A6000 generalization** — paper 와 다른 GPU 에서 trend 유지되는지 확인.
- **Table 1 (GPT end-to-end 학습)** — 사용자가 며칠 학습 OK 라고 명시.

### 0.2 우선순위 변경

사용자가 v3 / v4 / A6000 / Table 1 모두 후보로 두되 우선순위를 다음으로 결정:
1. **Variability check** (단순/안전, 발표 narrative 보강)
2. 그 뒤에 v3/v4/A6000/Table 1 결정

### 0.3 Variability check 의 의미

paper 측정 protocol = outer 1 × inner 30 (paper-faithful). 이 단일 측정값이 우연인지 검증 = **run-to-run noise 측정**. 4 대표 config × 4 baseline (FA1 제외 — 별도 venv 필요해서 핵심 질문 흐림) × 3 outer = 48 측정.

특히 paper Fig 5(a) 의 seq=512 단점 (FA2/Triton 격차 작음) 이 noise 인지 systematic 인지 확인.

---

## Phase 2.1 — Variability Check v1 (GPU 0, 첫 시도)

### 1.1 셋업

새 파일들 (paper 코드 무수정):
- `benchmarks/benchmark_variability_selected.py`: 4 config × 4 baseline 측정, JSON 출력. `attention_pytorch` (paper-author code) verbatim 복사 + `benchmark_fwd_bwd` (v2.0.3 backport) import.
- `results/variability_check_v1/run_variability_check.sh`: 3 outer runs + env_info 자동 기록.
- `results/variability_check_v1/analyze_variability.py`: JSON 집계 → CSV/MD/plot.

### 1.2 4개 대표 config 선정

| 이름 | causal | hdim | batch | seqlen | 선정 이유 |
|---|---|---|---|---|---|
| `noncausal_d64_seq512` | False | 64 | 32 | 512 | Fig 5(a) variability hotspot |
| `noncausal_d64_seq2048` | False | 64 | 8 | 2048 | paper anchor 점 |
| `causal_d64_seq16384` | True | 64 | 1 | 16384 | long seq + causal |
| `causal_d128_seq16384` | True | 128 | 1 | 16384 | long seq + hdim=128 |

### 1.3 실행 (CUDA_VISIBLE_DEVICES=0)

- 3 runs × 4 configs × 4 baselines × inner 30 = **3 × 16 × 30 = 1,440 measurements**
- 각 run ~1분, 총 ~3분

### 1.4 결과 — ranking 안정

**4 config 모두 3 run 에서 ranking 동일** (변경 0건):

| Config | Ranking (fwd+bwd) |
|---|---|
| seq=512 noncausal | Flash > Triton > xformers > Pytorch |
| seq=2k noncausal | Flash > Triton > xformers > Pytorch |
| seq=16k d64 causal | Flash > Triton > xformers (PT OOM) |
| seq=16k d128 causal | **Flash > xformers > Triton** (PT OOM) — d128 만 xformers > Triton |

### 1.5 결과 — CV (Coefficient of Variation, fwd+bwd)

| Config | Pytorch | Flash | Triton | xformers |
|---|---|---|---|---|
| seq=512 | 0.21% | 4.07% | **18.58%** ⚠️ | 8.71% |
| seq=2048 | 0.13% | 0.52% | 0.37% | 0.32% |
| seq=16k d64 | N/A | 0.08% | 0.10% | 0.16% |
| seq=16k d128 | N/A | 0.34% | 0.06% | 0.27% |

→ 핵심 발견 2가지:
1. **long seq 모두 CV < 1%** — 매우 안정. paper Fig 5(b/c/d) 신뢰 가능.
2. **short seq (seq=512) Triton 만 CV 18.58%** — Run 3 에서 57.4 TFLOPs/s 로 1·2 run 의 ~80 대비 30% 급락. JIT autotuning / heuristic 선택 variance.

→ paper Fig 5(a) 의 seq=512 영역은 단일 run 으로 신뢰 어려움. error bar 표시 필요.

---

## Phase 2.2 — GPU 0 Contention 우려 + GPU 7 재측정

### 2.1 우려 제기

사용자: "v1 측정 당시 lab 의 다른 사용자가 GPU 0 에 큰 메모리 점유 프로세스를 띄웠을 가능성. lab 협의 결과 **GPU 7 만 사용**하기로 정리됨."

실제 측정 직전 nvidia-smi 결과:
- GPU 0: 68 GB 사용 (다른 process)
- GPU 1-5: 41-69 GB 사용
- GPU 7: **0 MiB, 0%, 30°C** (완전 clean)

v1 측정 당시에도 GPU 0 에 다른 process 가 활동했을 가능성 시사. 발표용 clean data 가 필요.

### 2.2 v2 (GPU 7) 새 셋업

새 폴더 `results/variability_check_gpu7_v2/` + 새 스크립트 (v1 파일 보존):
- `run_variability_check_gpu7.sh`: GPU 7 사전 점검 (메모리 / 프로세스 확인), busy 면 abort. CUDA_VISIBLE_DEVICES=7 사용.
- `analyze_variability.py`: v1 의 분석 스크립트와 같지만 raw 폴더 구조 다름 (`raw/run_NN/result.json` per-run subdir 형식).

### 2.3 v2 결과 — v1 와 거의 동일

| Config | Backend | v1 (GPU 0) | v2 (GPU 7) | 차이 |
|---|---|---|---|---|
| seq=2048 | Flash | 157.27 (CV 0.52%) | 155.46 (CV 0.11%) | -1.2% |
| seq=2048 | Triton | 96.92 | 97.71 | +0.8% |
| seq=16k d64 | Flash | 169.75 | 168.28 | -0.9% |
| seq=16k d128 | Flash | 185.29 | 184.48 | -0.4% |

→ mean 값 차이 ±1% 이내. **GPU 0 contention 우려가 실제로는 결과에 영향 미미**. 단 발표 데이터로는 v2 (clean GPU 7) 가 더 적합.

### 2.4 v2 의 신규 발견

`causal_d128_seq16384` 의 xformers CV: v1 (0.27%) vs **v2 (5.15%)**.
- v2 Run 1 의 xformers fwd+bwd = 80.1 TFLOPs/s, Run 2·3 = ~87.7 → 9% 차이.
- 원인 추정: **first-run cold start effect** (cuBLAS workspace init, xformers autotuner first-call cost).
- v1 에서는 이 효과 없었음 (다른 process 가 이미 GPU 0 warm 시켜놨을 가능성?).

→ 또 하나의 reproducibility 한계: 첫 실행의 cold start sensitivity. 발표시 명시.

### 2.5 ranking 안정성 결론 (v1 + v2 통합)

| Config | v1 ranking | v2 ranking | 일관성 |
|---|---|---|---|
| seq=512 | Flash > Triton > xformers > Pytorch | 동일 | ✅ |
| seq=2k | 동일 | 동일 | ✅ |
| seq=16k d64 | Flash > Triton > xformers | 동일 | ✅ |
| seq=16k d128 | Flash > xformers > Triton | 동일 | ✅ |

→ **GPU / 시점 모두 무관하게 ranking 안정**. paper "FA2 > others" claim robust.

---

## Phase 2.3 — Dtype Generalisation (FP16 vs BF16)

### 3.1 동기

paper §3.3: "Datatype fp16 and bf16". paper Fig 5 가 어느 dtype 인지 명시 안 됨. **paper trend (FA2 > others) 가 두 dtype 모두 유지되는가** 확인.

FP32 는 제외 — FlashAttention kernel 의 주 최적화 대상 fp16/bf16 (Tensor Core), fp32 는 별도 path 라 backend 별 지원 불일치.

### 3.2 셋업

- 새 폴더 `results/dtype_generalisation_bf16_v1/`
- 새 파일 `benchmarks/benchmark_dtype_selected.py`: `--dtype {fp16, bf16, both}` 인자. `both` 면 같은 process 안 FP16+BF16 순차 측정 (cold start drift 최소화).
- `run_dtype_check.sh`: GPU 7 사전 점검 + 1 outer run (충분), `NUM_RUNS` 환경변수로 3회 옵션.
- `analyze_dtype_generalisation.py`: dtype_summary.md / bf16_fp16_ratio.md / dtype_ranking.md / 4-panel plot.

### 3.3 unsupported / error 대응 디자인

각 backend × dtype 측정마다 status 기록:
- `ok` (정상)
- `oom` (out of memory)
- `unsupported` (dtype/api 미지원 — 보통 RuntimeError 의 "bfloat" / "dtype" 키워드로 판별)
- `skipped` (paper protocol 대로 의도적 skip — 예: PT seq > 8k)
- `error` (기타)

### 3.4 결과 — ranking 동일 (4/4)

| Config | FP16 ranking | BF16 ranking | 변화 |
|---|---|---|---|
| seq=512 | Flash > Triton > xformers > Pytorch | 동일 | ✅ |
| seq=2k | 동일 | 동일 | ✅ |
| seq=16k d64 | Flash > Triton > xformers (PT OOM) | 동일 | ✅ |
| seq=16k d128 | Flash > xformers > Triton (PT OOM) | 동일 | ✅ |

→ **8/8 = 4 config × 2 dtype 조합 모두 FA2 가 #1**. dtype generalisation 성공.

### 3.5 결과 — BF16/FP16 ratio (fwd+bwd)

| Config | Pytorch | Flash | Triton | xformers |
|---|---|---|---|---|
| seq=512 | 1.014 | **1.001** | 0.921 | 0.996 |
| seq=2k | 0.995 | **1.009** | 0.956 | 0.997 |
| seq=16k d64 | N/A | **1.011** | 0.983 | 0.998 |
| seq=16k d128 | N/A | **1.009** | 0.963 | **1.089** |

→ 핵심:
- **Flash (FA2)**: 모든 config 에서 ratio ≈ 1.00 ± 0.01. paper §3.3 "fp16 and bf16 동등 지원" 정확 확인.
- **Triton**: 일관 2-8% 저하. autotuning 이 BF16 에서 다른 kernel config 선택. paper era trtion 의 BF16 path 가 덜 최적화돼 있었거나, 우리 환경의 triton 2.1.0 BF16 path 의 특성.
- **xformers seq=16k d128 bwd**: ratio 1.112 (BF16 가 11% 빠름). cutlass kernel 의 BF16 path 가 hdim=128 long seq 에서 더 효율적이거나, single run noise.

### 3.6 unsupported / error 발견

| 항목 | 발생 여부 |
|---|---|
| unsupported dtype error | **없음** (모든 4 backend × 2 dtype 측정 성공) |
| OOM | PT 의 seq=16k 2 config (paper protocol 대로 skip) |
| 기타 runtime error | 없음 |

---

## Phase 2.4 — FA1 Extension (이전 누락된 baseline 보완)

### 4.1 동기

variability check (v1, v2) + dtype check 모두 **FA1 미포함** — 별도 venv 필요해서 핵심 질문 흐리지 않으려고 처음에 제외. 하지만:
- paper Fig 5 의 5 라인 (PT/FA1/xformers/Triton/FA2) 중 FA1 빠짐 → 보조 실험 narrative 불완전.
- FA1 의 run-to-run variability (mean±std) 패턴이 다른 baseline 과 같은지 미확인.
- FA1 의 BF16 지원 여부 — 이전 대화에서 .cu 파일명만 보고 "fp16 only" 라고 단정. 검증 필요.

### 4.2 셋업

- 새 폴더 `results/fa1_extension_v1/`
- 새 파일 `benchmarks/benchmark_fa1_selected.py`: FA1 venv 용. `flash_attn_unpadded_qkvpacked_func` 호출 (FA1 paper-author 함수). `--dtype {fp16, bf16}` 인자. `--run-idx` 인자.
- **inline 한 helper**: FA1 v1.0.9 의 `flash_attn/utils/benchmark.py` 에 `benchmark_fwd_bwd` 없음 (v2.0.3 부터 추가). 같은 함수 정의를 스크립트 내 inline (Tri Dao 작성 2줄 helper). FA1 release 파일 무수정.
- `run_fa1_extension.sh`: FA1 venv 활성화 + GPU 7 사전 점검 + FP16 ×3 + BF16 ×1.
- `analyze_fa1_extension.py`: JSON 집계 → MD/CSV/plot.

### 4.3 실행 + 큰 surprise — FA1 BF16 작동

| dtype | 실행 결과 |
|---|---|
| FA1 FP16 ×3 outer runs | 모두 ok |
| FA1 BF16 ×1 run | **모두 ok** (예상은 unsupported error 였음) |

### 4.4 이전 잘못된 주장 정정

이전에 ".cu 파일명 보고 FA1 = fp16 only" 라고 주장했었음:
```
fmha_block_dgrad_fp16_kernel_loop.sm80.cu      ← fp16 in name
fmha_block_fprop_fp16_kernel.sm80.cu           ← fp16 in name
fmha_bwd_hdim*.cu                              ← no dtype suffix
fmha_fwd_hdim*.cu                              ← no dtype suffix
```

실제 코드 (`fmha_fwd_hdim64.cu`) 확인:
```cpp
void run_fmha_fwd_hdim64(Launch_params<FMHA_fprop_params> &launch_params) {
    FP16_SWITCH(launch_params.params.is_bf16, ([&] {     // ← BF16 분기
        using Kernel_traits = FMHA_kernel_traits<128, 64, 16, 1, 4, 0x08u, elem_type>;
        run_fmha_fwd_loop<Kernel_traits>(launch_params);
        ...
    }));
}
```

→ `FP16_SWITCH` 매크로가 `is_bf16` 플래그로 **fp16/bf16 kernel 분기**. `elem_type` 이 컴파일 시 fp16 또는 bf16 으로 instantiation.

`grep -c "bf16\|bfloat\|nv_bfloat" csrc/flash_attn/src/*.cu` 결과 모든 main hdim kernel 파일에 bf16 reference 1개 이상. 6개 fmha_*_hdim*.cu 모두 BF16 지원.

내가 본 fp16-only 파일들 (`fmha_block_*_fp16_*.sm80.cu`) 은 **block-sparse 전용 변형 path**, main kernel 아님.

→ **FA1 v1.0.9 도 paper §3.3 의 fp16 and bf16 둘 다 지원**. paper 의 "fp16 and bf16" claim 이 FA1 부터 적용됨이 정량 확인.

### 4.5 FA1 결과 — FP16 mean ± std

| Config | fwd (TFLOPs/s) | bwd | fwd+bwd | CV% |
|---|---|---|---|---|
| seq=512 noncausal | 78.2 ± 0.01 | 71.0 ± 4.71 | **72.9 ± 3.52** | **4.82%** |
| seq=2048 noncausal | 95.0 ± 0.83 | 100.4 ± 0.13 | **98.8 ± 0.22** | 0.23% |
| seq=16k d64 causal | 91.4 ± 0.13 | 97.7 ± 0.02 | **95.8 ± 0.03** | 0.03% |
| seq=16k d128 causal | 70.8 ± 0.23 | 87.3 ± 0.23 | **81.9 ± 0.22** | 0.27% |

→ 패턴 일관: long seq CV < 1%, seq=512 만 CV ~5%. 다른 backend (Triton 18%, xformers 9%) 와 같은 short-seq variability hotspot.

### 4.6 FA1 결과 — FP16 vs BF16 ratio

| Config | FP16 (mean) | BF16 (1 run) | BF16/FP16 |
|---|---|---|---|
| seq=512 | 72.90 | 71.08 | **0.975** |
| seq=2k | 98.84 | 97.19 | **0.983** |
| seq=16k d64 | 95.84 | 96.06 | **1.002** |
| seq=16k d128 | 81.88 | 82.42 | **1.007** |

→ FA1 BF16 = FP16 ± 3%. paper §3.3 "fp16/bf16 동등" 확인.

### 4.7 5 baseline 통합 ranking (FA1 + variability_check_gpu7_v2)

| Config | Pytorch | FA1 | xformers | Triton | Flash |
|---|---|---|---|---|---|
| seq=512 | 33.5 | 72.9 | 58.7 | 75.1 | 98.5 |
| seq=2k | 41.9 | 98.8 | 73.3 | 97.7 | 155.5 |
| seq=16k d64 | N/A | 95.8 | 66.3 | 81.8 | 168.3 |
| seq=16k d128 | N/A | 81.9 | 85.2 | 80.3 | 184.5 |

5 baseline 통합 ranking (fwd+bwd):
- seq=512: Flash > Triton > FA1 > xformers > Pytorch
- seq=2k: Flash > **FA1** > Triton > xformers > Pytorch (FA1 2위)
- seq=16k d64: Flash > **FA1** > Triton > xformers (FA1 2위)
- seq=16k d128: Flash > **xformers** > FA1 > Triton (FA1 3위)

→ Flash (FA2) 항상 1위. FA1 은 대부분 2위. "FA2 > FA1" paper claim 모든 config 에서 안정 재현.

---

## 메타 — 이번 Phase 에서 배운 reproducibility 교훈

### M1. 파일명 휴리스틱 위험

처음 ".cu 파일명 보고 FA1=fp16 only" 단정 → 실제 코드 검증 시 `FP16_SWITCH` 매크로 발견 → 잘못된 단정 발견. **휴리스틱은 빠른 답을 주지만, 보고서에 박기 전 반드시 source 확인 필요**.

### M2. between-run vs within-run noise 의 차이

- **within-run noise**: 같은 process 안 30 inner reps 평균으로 줄어듬. CV < 1% (long seq) 의 출처.
- **between-run noise**: 다른 process / 시점 측정 시 발생. inner reps 늘려도 안 줄어듬. xformers 첫 별도 측정에서 1.58 ms (다른 시점) vs 0.78 ms (4 baseline 함께) 의 2x 차이 = 이 noise.

→ paper Fig 5 의 측정 신뢰도는 **단일 outer run 만으로는 평가 불가**. variability check 같은 추가 측정 없으면 single-run noise 가 결과를 ±20% 흔들 수 있음.

### M3. same-time 측정의 중요성

여러 baseline 을 비교 막대그래프로 그릴 때, **같은 process 안 같은 시점 측정**이 fair 비교 보장. JOURNEY.md 의 [Phase 2.6 [§6.10]](JOURNEY.md) 에서 이미 정리.

이번 보조 실험에서 추가로 확인: dtype generalisation 측정 시 `--dtype both` 옵션이 FP16+BF16 을 같은 Python process 안 순차 실행 → cold start drift 회피.

### M4. AI 가 사용자 claim 을 무조건 받아들이지 말 것

JOURNEY.md 의 사용자 검증 에피소드 (IQR/median claim, exit(0) claim) 와 이번 Phase 의 "FA1 BF16 unsupported" claim 모두 **AI 가 evidence 없이 단정 → 코드 직접 확인하면 틀린 케이스**. AI 가 짚어낸 잘못된 정보든, 사용자 던진 잘못된 정보든, **모든 claim 은 source 검증 후 보고서에 박기**.

### M5. clean GPU 환경의 가치

variability_check_v1 (GPU 0, 다른 process 가 있을 수 있는 환경) vs v2 (GPU 7, 완전 free) 결과 차이 ±1% 미만. **GPU 0 contention 우려가 실제로 큰 영향은 아니었음**. 하지만 발표 데이터의 신뢰성을 위해 clean GPU 사용 가치는 여전. 사전 점검 (사용 메모리, 프로세스 수) 자동화로 안전 보장.

### M6. paper §3.3 의 dual-dtype claim 의 정확한 의미

paper 본문: "Datatype fp16 and bf16". 우리가 확인한 사실:
- FA1 v1.0.9: fp16 + bf16 둘 다 지원 (FP16_SWITCH 매크로)
- FA2 v2.0.0: fp16 + bf16 + 모든 head_dim 에 대해 명시 별도 .cu 파일
- xformers cutlass: fp16 + bf16 (성능 거의 동등, 일부 config 에서 BF16 가 약간 빠름)
- Triton (`triton.ops.flash_attention`): fp16 + bf16 (단 BF16 path 가 2-8% 일관 저하)
- PT (attention_pytorch): dtype agnostic (baddbmm + softmax 가 dtype-aware)

→ paper §3.3 의 "fp16 and bf16" 는 단순한 "둘 다 지원" 이상의 의미. 각 backend 의 BF16 path 가 별개로 최적화/구현됐는지 차이 있음.

---

## 자산 인벤토리 (이번 Phase 추가분만)

```
benchmarks/
├── benchmark_variability_selected.py            # 신규 (Phase 2.1)
├── benchmark_dtype_selected.py                  # 신규 (Phase 2.3)
└── benchmark_fa1_selected.py                    # 신규 (Phase 2.4)

results/
├── variability_check_v1/                         # Phase 2.1 (GPU 0, audit trail)
│   ├── env_info.txt
│   ├── run_variability_check.sh
│   ├── analyze_variability.py
│   ├── raw/run_NN.json + .stdout.txt (×3)
│   ├── variability_summary.csv + .md
│   ├── ranking_stability.md
│   ├── variability_fwd_bwd_mean_std.png
│   └── README.md
├── variability_check_gpu7_v2/                    # Phase 2.2 (GPU 7, clean)
│   ├── env_info.txt
│   ├── run_variability_check_gpu7.sh
│   ├── analyze_variability.py
│   ├── raw/run_NN/result.json + stdout.txt (×3)
│   ├── variability_summary.csv + .md
│   ├── ranking_stability.md
│   ├── variability_fwd_bwd_mean_std.png
│   └── README.md
├── dtype_generalisation_bf16_v1/                 # Phase 2.3
│   ├── env_info.txt
│   ├── run_dtype_check.sh
│   ├── analyze_dtype_generalisation.py
│   ├── raw/{fp16,bf16}_results.json + stdout
│   ├── dtype_summary.csv + .md
│   ├── bf16_fp16_ratio.csv + .md
│   ├── dtype_ranking.md
│   ├── dtype_fwd_bwd_comparison.png
│   └── README.md
└── fa1_extension_v1/                              # Phase 2.4
    ├── env_info.txt
    ├── run_fa1_extension.sh
    ├── analyze_fa1_extension.py
    ├── raw/fa1_fp16_run0{1,2,3}.json + stdout
    ├── raw/fa1_bf16.json + stdout
    ├── fa1_summary.csv + .md
    ├── fa1_fp16_bf16_comparison.png
    └── README.md
```

### 원본 무수정 확인 (이번 Phase)

- `flash_attn/utils/benchmark.py` (FA1, FA2 양쪽) — clean
- `benchmarks/benchmark_causal.py`, `benchmark_flash_attention.py` (FA1, FA2 양쪽) — clean
- `benchmark_backport_v203.py` (Phase 1 에서 만든 backport) — clean
- `benchmark_causal_runnable.py` (Phase 1 에서 만든 runnable copy) — clean (이번 Phase 에서 마지막 사용 후 추가 변경 없음)

---

## 시간 비용 합계 (Phase 2 만)

| 단계 | 시간 |
|---|---|
| Variability v1 (GPU 0) — 실험 + 분석 + README | ~30분 |
| Variability v2 (GPU 7) — 재실험 + 분석 | ~20분 |
| Dtype check (FP16+BF16) — 실험 + 분석 | ~25분 |
| FA1 extension (FP16 ×3 + BF16) — 실험 + 분석 + 잘못된 주장 정정 | ~25분 |
| 메타 토론 + 결정 (between-run vs within-run, same-time, GPU 선택 등) | 분산 |

**총 Phase 2 추가 시간**: 약 **2시간**

JOURNEY.md (Phase 1) 의 ~6-8시간 + Phase 2 ~2시간 = **총 누적 ~8-10시간**.

---

## 보고서/발표 자료로 사용 가능한 핵심 메시지

### 발표용 (4 슬라이드 정도)

1. **paper Fig 4/5/6 재현 (Phase 1, JOURNEY.md)**: 5 baseline × 24 config 모두 측정. paper-faithful methodology (outer 1 × inner 30). PT/FA2/xformers ±5%, Triton +20% (자체 최적화), FA1 -25% (sweep 코드 release 안 됨 한계).

2. **paper claim 의 run-to-run robustness 검증 (Phase 2.1+2.2)**: 4 config × 3 outer runs × 4 baseline = 48 측정. **ranking 변경 0 건**. paper "FA2 > others" robust. short-seq Triton 만 CV ~18% (single run 신뢰 어려움).

3. **paper claim 의 dtype generalisation 검증 (Phase 2.3)**: FP16 / BF16 모두에서 FA2 가 #1. 8/8 (4 config × 2 dtype) 동일 ranking. Triton 만 BF16 일관 2-8% 저하.

4. **FA1 완전 baseline 추가 (Phase 2.4)**: FA1 의 FP16 mean±std + BF16 측정. FA1 BF16 지원 확인 (`FP16_SWITCH` 매크로). 5 baseline 통합 ranking 에서 FA1 이 대부분 #2. "FA2 > FA1" paper claim 모든 config 안정 재현.

### Critical analysis (보고서 25점)

이번 Phase 에서 추가 발견된 reproducibility 한계:
1. paper 본문 측정 protocol 미명시 (outer run 횟수, std, CV 정보 없음) — 우리 variability check 가 그 신뢰구간 정량화 기여.
2. between-run noise 가 inner reps 늘리면 안 줄어듬 — paper 의 single-run 측정의 본질적 한계.
3. cold start sensitivity — first run 의 측정값이 후속 run 과 9% 차이 가능 (xformers seq=16k d128 d2 case).
4. backend 별 BF16 path 가 별개로 구현됨 — paper §3.3 "fp16 and bf16" 의 의미는 단순 "둘 다 동작" 이상.

→ paper 의 측정 결과는 **trend (FA2 > others) 측면에서는 매우 robust**, 하지만 **absolute 값은 단일 측정 noise 에 ±20% 흔들릴 수 있음**. paper Fig 5 막대 그래프의 신뢰 구간이 paper 본문엔 미명시 → 우리가 그 갭을 채움.
