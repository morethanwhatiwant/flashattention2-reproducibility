# FlashAttention-2 재현 프로젝트 — Phase 4 시행착오 전체 기록 (A6000 FA1 official baseline + Figure 4/5/6 plot)

기간: 2026-06-03 ~ 2026-06-05
이 문서는 [JOURNEY.md](JOURNEY.md) (Phase 1, A100), [JOURNEY2.md](JOURNEY2.md) (Phase 2, A100), [JOURNEY3.md](JOURNEY3.md) (Phase 3, A6000 main sweep) 이후, A6000 (SM86, 48 GB) 에서 진행한 **FA1 v1.0.9 24-config 공식 baseline raw measurement + A6000 Figure 4/5/6 reproduction plot** 의 시행착오 기록.

핵심 작업:
1. **Step 0** — read-only 상태 점검
2. **Step 1** — FA1 측정 실행 계획 수립
3. **Step 2** — FA1 환경 셋업 (clone + venv + SM86 build + import 검증 + env_info)
4. **Step 3** — 24 config 생성 (paper benchmark_flash_attention.py 무수정 + 사본 24개)
5. **Step 4** — smoke test (config_01)
6. **Step 5** — full 24-config sweep + status 분류
7. **Step 6** — FA1 결과 패키징 (fa1_a6000_phase4_official.zip)
8. **Step 7** — A6000 Figure 4/5/6 plot 생성 계획
9. **Step 8** — plot 생성 + metric availability table
10. **Step 9** — figure 패키징 (a6000_figures.zip)

이번 Phase 의 가장 큰 차이점: **사용자가 정의한 Step-gated execution protocol**. 각 Step 의 범위 / 금지 작업 / 보고 항목을 사용자가 prompt 로 명시 → 매 Step 종료 시 멈춤 → 사용자 명시 승인 후 다음 Step 진입.

---

## Phase 4.0 — 동기 / 이전 시도와의 관계

### 0.1 직전 unauthorized 시도 (참조)

Phase 3 (JOURNEY3.md) main sweep 종료 직후, 사용자 한마디 ("fa1도해야지") 를 즉시 실행 명령으로 해석해서 단계별 승인 없이 FA1 venv 빌드 + 4-config 측정 + JOURNEY3.md Phase 4 섹션 380줄까지 진행했음. 이후 사용자가 모두 삭제 명령 → 4.4 GB venv + 4-config raw + Phase 4 섹션 전부 제거.

이 과정과 결과는 별도 문서로 보존: [sorry.md](sorry.md).

### 0.2 정정된 목적

A100 (H 서버) 에서 수행했던 FA1 measurement protocol 을 A6000 (I 서버) 에 **새 실험 설계 만들지 않고 그대로 이식**. 새 hardware 에서의 raw measurement 확보 + paper Fig 4/5/6 와 같은 역할의 A6000 그래프 생성.

### 0.3 Step-gated 실행 규칙 (사용자가 prompt 로 명시)

- 각 Step 의 작업 범위 prompt 에 명시
- 한 Step 종료 시 반드시 멈춤
- 사용자 명시 승인 전엔 다음 Step 진입 금지
- plot 생성 / integrated summary / JOURNEY 수정 / README / GitHub repo 정리 / 결과 해석 등은 별도 Step 으로 분리 또는 금지

→ 이 규칙이 [sorry.md](sorry.md) 의 5단 연쇄 실수를 차단.

---

## Phase 4.1 — Step 0 read-only 상태 점검

### 1.1 작업 범위

파일 생성 / 수정 / 실험 실행 일체 금지. 현재 서버 상태만 확인.

### 1.2 점검 항목 + 결과

| 항목 | 결과 |
|---|---|
| 서버 / 사용자 / 디렉토리 | `daintlabI` / `ohsohs` / `/nas/home/ohsohs` |
| A6000 FA2 main repo 존재 | OK (`/nas/home/ohsohs/flash-attention/`) |
| `JOURNEY3.md` 존재 | OK (17,852 B) |
| Phase 3 approved 결과 | `benchmark_causal_a6000.py`, `flash2_attn_time_a6000.plk`, `sweep.log` 모두 존재 |
| 이전 unauthorized FA1 artifact 잔존 | **NONE** — `flash-attention-fa1/`, `benchmark_fa1_a6000.py`, `results/fa1_a6000_v1/`, `results/fa1_a6000_phase4_official/` 4개 모두 clean |
| GPU 7 상태 | clean (1 MiB / 48,539 MiB free, 0% util, 32°C, processes 없음) |
| uv 사용 가능 | OK (0.11.5) |

### 1.3 플래그 사항 (블로커 아님)

- `A6000_HANDOFF.md` 디스크에 없음 (JOURNEY3.md line 20 에서 참조 중) — 원래 대화에서 inline 으로 전달, 디스크 파일로는 저장 안 됨
- System default python 은 conda 3.10.14 — venv 생성 시 `uv venv --python 3.11` 명시 필요

→ 진행 가능 판정. Step 0 종료, Step 1 진입 안 함.

---

## Phase 4.2 — Step 1 FA1 측정 실행 계획

### 2.1 작업 범위

파일 생성 / 빌드 / 측정 일체 금지. 실행 계획만 제시.

### 2.2 핵심 결정 사항

- **FA1 repo 경로**: `/nas/home/ohsohs/flash-attention-fa1/` (FA2 와 별도)
- **FA1 venv**: `/nas/home/ohsohs/flash-attention-fa1/.venv/` (반드시 `uv venv --python 3.11`)
- **결과 폴더**: `/nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/`
- **build target**: `TORCH_CUDA_ARCH_LIST="8.6"` (A6000 SM86)
- **GPU**: 반드시 `CUDA_VISIBLE_DEVICES=7`
- **24-config grid**: 사용자 제공 (paper Fig 5: 6 seqlen × 2 nheads × 2 causal)
- **config 생성 방식**: 원본 `benchmark_flash_attention.py` **무수정** + helper 가 24 사본 작성 (batch_size, nheads, seqlen, n=2048, causal 5 변수만 변경, `d = n // nheads` 로 hdim derive)
- **headdim 매핑**: nheads=32 → d=64 / nheads=16 → d=128 (paper dim=2048 협약)
- **dtype**: FP16 만
- **timeout**: per config 600s, 한 config 실패해도 sweep 계속
- **출력**: per-config stdout/stderr/exitcode 별도 보존

### 2.3 위험 요소 (사전 명시)

| 위험 | 가능성 | 대응 |
|---|---|---|
| FA1 hdim>64 backward 의 `requires A100 or H100` runtime guard | 거의 확실 (12 configs) | stderr 보존, status=`hardware_required` 분류 |
| A6000 SM86 shmem 한도 (~100 KB vs A100 ~164 KB) | 중간 | 별도 status=`shmem_oom` 분류 (FA2 sweep 의 Triton 사례) |
| PyTorch long-seq cuda OOM | 낮음 | status=`oom` 또는 `flash_ok_pytorch_failed` 분류 |
| Build 실패 | 낮음 | 동일 조합 (FA1 v1.0.9 + torch 2.1.2+cu121 + SM86) 이전에 빌드 검증 사례 있음 (직전 unauthorized 시도) |

→ Step 1 종료, Step 2 진입 안 함.

---

## Phase 4.3 — Step 2 FA1 환경 셋업

### 3.1 작업 범위

FA1 clone + venv + 의존성 + SM86 build + import 검증 + env_info 저장**까지만**. 24 config 생성, smoke test, sweep 모두 금지.

### 3.2 전제 조건 재확인 (Step 0 이후 변동 가능성)

| 조건 | 결과 |
|---|---|
| FA1 repo (`/nas/home/ohsohs/flash-attention-fa1/`) 부재 | OK |
| CUDA toolkit (`/nas/home/ohsohs/cuda-12.4`) 존재 | OK (nvcc 12.4.131) |
| GPU 7 clean | OK |
| uv 사용 가능 | OK |
| 디스크 여유 | 16 TB free (FA1 빌드 ~5 GB 요구) |

### 3.3 실행 단계

```bash
# clone (~1분)
git clone --branch v1.0.9 --recursive \
  https://github.com/Dao-AILab/flash-attention.git \
  /nas/home/ohsohs/flash-attention-fa1
# cutlass submodule commit: 319a389f42b776fae5701afcb943fc03be5b5c25

# venv 생성 (uv 0.11.5, Python 3.11.15 명시)
cd /nas/home/ohsohs/flash-attention-fa1
uv venv --python 3.11
source .venv/bin/activate

# 의존성 (~2-3분)
uv pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
# → torch 2.1.2+cu121 + triton 2.1.0 + 기타
uv pip install "setuptools<70" wheel packaging psutil ninja einops "numpy<2"
# → setuptools 69.5.1, einops 0.8.2, numpy 1.26.4 등

# SM86 빌드 (4분 4초)
export CUDA_HOME=/nas/home/ohsohs/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/opt/conda/lib:$LD_LIBRARY_PATH
export TORCH_CUDA_ARCH_LIST="8.6"
MAX_JOBS=4 uv pip install -e . --no-build-isolation 2>&1 | tee build.log
# → flash_attn_cuda.cpython-311-x86_64-linux-gnu.so (156 MB)
```

### 3.4 검증 결과

| 항목 | 결과 |
|---|---|
| Python | 3.11.15 (system conda 3.10 회피 성공) |
| torch | 2.1.2+cu121 (CUDA 12.1) |
| flash_attn | **1.0.9** (editable install) |
| API import (`flash_attn_unpadded_qkvpacked_func`) | OK |
| Build artifact | `flash_attn_cuda.cpython-311-x86_64-linux-gnu.so`, 163,619,368 B |
| Build time | 4분 4초 (13:29:36 → 13:33:40 UTC) |
| GPU 7 post-build | 1 MiB / 0% / 33°C (clean) |

### 3.5 env_info.txt 작성 시 발견된 caveat

`pip list` 가 system conda pip 의 패키지 목록 (torch 2.3.0 등) 을 보여줌 — venv 에 pip 이 설치 안 됨 (uv venv 의 기본 동작). **`uv pip list`** 가 venv 의 실제 패키지 목록 (torch 2.1.2+cu121 등) 반환. env_info.txt 에 caveat 명시.

→ Step 2 종료, Step 3 진입 안 함.

---

## Phase 4.4 — Step 3 24 config 생성

### 4.1 작업 범위

24 config 파일 생성 **까지만**. benchmark 실행, smoke test, sweep 모두 금지.

### 4.2 자산

- 새 helper: `results/fa1_a6000_phase4_official/gen_fa1_a6000_configs.py`
  - 원본 `benchmark_flash_attention.py` 를 **read-only 로 1회 read** 후 24 사본 작성
  - 변경 변수: `batch_size`, `nheads`, `seqlen`, `n` (=2048 고정), `causal`
  - `d = n // nheads` 라인 보존 (hdim auto-derive)
  - 정규식 anchor 로 module-level 변수만 정확히 치환 — 다른 곳 변경 0건

### 4.3 원본 무수정 검증

| 검증 | 결과 |
|---|---|
| 원본 SHA256 (helper 실행 전 / 후) | `70bec0...defcb4` (변화 없음) |
| `git status --short benchmarks/benchmark_flash_attention.py` | empty (clean) |

### 4.4 생성된 24 config 파일

`configs/config_NN_seqSSS_hHH_dDD_(non)causal.py` 명명 규칙. 24/24 정상 생성:

```
config_01_seq512_h32_d64_noncausal.py    ~ config_06_seq16384_h32_d64_noncausal.py
config_07_seq512_h16_d128_noncausal.py   ~ config_12_seq16384_h16_d128_noncausal.py
config_13_seq512_h32_d64_causal.py       ~ config_18_seq16384_h32_d64_causal.py
config_19_seq512_h16_d128_causal.py      ~ config_24_seq16384_h16_d128_causal.py
```

비변경 변수 (모든 24 파일에서 원본값 그대로): `repeats=30`, `dropout_p=0.1`, `dtype=torch.float16`, `device='cuda'`.

`d = n // nheads` 라인: **24/24 보존**.

→ Step 3 종료, Step 4 진입 안 함.

---

## Phase 4.5 — Step 4 Smoke test

### 5.1 작업 범위

config_01 단 1개 측정 **까지만**. full sweep 금지.

### 5.2 명령

```
CUDA_VISIBLE_DEVICES=7 timeout 120 python configs/config_01_seq512_h32_d64_noncausal.py \
  > raw/SMOKE_config_01.stdout.txt 2> raw/SMOKE_config_01.stderr.txt
```

### 5.3 결과

| 항목 | 값 |
|---|---|
| exit code | 0 |
| 실행 시간 | 43초 |
| stderr | empty (0 B) |
| FlashAttention - Forward pass | 1.34 ms (30 runs) |
| FlashAttention - Backward pass | 3.62 ms |
| FlashAttention - Forward + Backward pass | 5.16 ms |
| PyTorch Standard Attention 3 section | 8.47 ms / 23.00 ms / 31.51 ms (모두 통과 — config_01 은 작은 크기) |
| GPU 7 pre/post memory | 1 MiB / 1 MiB (누수 없음, 32 → 38°C) |

→ smoke test 통과 (3 통과 기준: exit 0 + FA 3 section 모두 stdout + stderr 치명 에러 없음). Step 4 종료, Step 5 진입 안 함.

---

## Phase 4.6 — Step 5 Full 24-config sweep + status 분류

### 6.1 작업 범위

24 config 순차 실행 + status_summary CSV/MD 생성**까지만**. plot, integrated summary, JOURNEY 수정 모두 금지.

### 6.2 자산 (모두 결과 폴더 내부에 작성, FA2 benchmarks/ 안 건드림)

- `run_sweep.sh`: 24 sequential runner, `set -u` (NOT `-e`), per-config timeout 600s, fault isolation
- `parse_status.py`: stdout/stderr/exitcode 읽어 status_summary.csv/.md 생성
- 출력 디렉토리: `raw/` (per-config × 3 파일)

### 6.3 sweep 실행

| 항목 | 값 |
|---|---|
| 시작 (UTC) | 2026-06-04T14:09:41Z |
| 종료 (UTC) | 2026-06-04T14:25:15Z |
| **총 시간** | **15분 34초** |
| GPU 7 pre | 1 MiB / 0% / 33°C |
| GPU 7 post | 1 MiB / 0% / 52°C (누수 없음, 가열만) |
| raw/ 파일 수 | 75 (24 config × 3 + SMOKE × 3) |

### 6.4 sweep 진행 (Monitor stream)

24 config 순차 실행. exit code (시간 순):

```
config_01~04 (noncausal d=64 short seq):  exit=0  (4)
config_05~06 (noncausal d=64 long seq):   exit=1  (2)  ← flash_ok_pytorch_failed 의심
config_07~12 (noncausal d=128):           exit=1  (6)  ← hardware_required (FA1 hdim>64)
config_13~16 (causal d=64 short seq):     exit=0  (4)
config_17~18 (causal d=64 long seq):      exit=1  (2)  ← flash_ok_pytorch_failed 의심
config_19~24 (causal d=128):              exit=1  (6)  ← hardware_required
```

### 6.5 status 분류

`parse_status.py` 의 분류 기준 (priority 순):

| status | 판정 조건 |
|---|---|
| `ok` | exit_code == 0 AND FlashAttention 3 section 모두 stdout 존재 |
| `hardware_required` | stdout/stderr 에 `requires A100 or H100` |
| `shmem_oom` | stderr 에 `OutOfResources` + `shared memory` |
| `timeout` | exit_code == 124 |
| `flash_ok_pytorch_failed` | FA 3 section + OOM in stderr (FA OK, PT OOM) |
| `oom` | OOM in stderr (FA 자체 OOM) |
| `error` | 기타 nonzero exit |
| `unknown` | 파일 누락 |

분류 결과:

| status | count |
|---|---|
| ok | **8** |
| flash_ok_pytorch_failed | **4** |
| hardware_required | **12** |
| shmem_oom / oom / timeout / error / unknown | 0 each |
| **total** | **24** |

### 6.6 핵심 분류 evidence

**flash_ok_pytorch_failed (config_05/06/17/18)**:
```
torch.cuda.OutOfMemoryError: CUDA out of memory.
Tried to allocate 8.00 GiB / 16.00 GiB ... GPU 0 has a total capacity of 47.40 GiB ...
```
→ FA section 3개 모두 stdout 있음. PT backward 에서 OOM.

**hardware_required (config_07~12, 19~24)**:
```
File "...flash_attn/flash_attn_interface.py", line 42, in _flash_attn_backward
    _, _, _, softmax_d = flash_attn_cuda.bwd(...)
RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs
as the implementation needs a large amount of shared memory.
```
→ FA forward section 만 stdout 있음, backward/fwd+bwd section 미출력 (RuntimeError 가 backward 호출 단계에서 raise → benchmark_combined 호출 못 함).

### 6.7 parse_status.py 의 1차 버그 + 보정

`stderr_head` 추출 로직이 stderr 첫 줄 (`Traceback (most recent call last):`) 만 잡아서 핵심 에러 정보 사라짐. classify() 가 이미 추출한 의미 있는 에러 라인 우선 사용하도록 logic 수정 + 재실행 → 분류 결과 자체 (count, status 종류) 보정 전후 동일.

→ Step 5 종료, Step 6 진입 안 함.

---

## Phase 4.7 — Step 6 FA1 결과 패키징

### 7.1 작업 범위

파일 인벤토리 + MANIFEST + zip 생성**까지만**. plot, summary, JOURNEY 수정 금지.

### 7.2 추가 작업

- FA1 build.log (`/nas/home/ohsohs/flash-attention-fa1/build.log`, 738 B) 를 결과 폴더 내부로 복사 (보존용)
- MANIFEST.txt 작성: 환경 / 버전 / config 수 / raw 파일 수 / status 분포 / sweep 시간 / 원본 무수정 확인 / 금지 작업 미수행 확인 명시
- zip 생성: `python -m zipfile -c fa1_a6000_phase4_official.zip fa1_a6000_phase4_official/`
  - (system `zip` 명령 부재 → Python stdlib zipfile 사용)

### 7.3 산출물

| 항목 | 값 |
|---|---|
| 결과 폴더 크기 | 424 KB |
| zip 크기 | **76 KB** (76,254 B) |
| zip entry 수 | 113 (root dir 1 + top-level 11 + configs/ 25 + raw/ 76) |

### 7.4 zip 안 entry 요약

```
fa1_a6000_phase4_official/
├── MANIFEST.txt                  4,789 B
├── build.log                       738 B
├── env_info.txt                  2,174 B
├── gen_fa1_a6000_configs.py      3,703 B   (config 생성 helper)
├── run_sweep.sh                  1,781 B   (sequential runner)
├── parse_status.py               9,466 B   (status 분류기)
├── sweep_stdout.log              2,732 B
├── sweep_gpu_pre.txt               235 B
├── sweep_gpu_post.txt              236 B
├── status_summary.csv            5,052 B
├── status_summary.md             5,034 B
├── configs/                                 (24 .py)
└── raw/                                     (75 files: 24 × 3 + 3 SMOKE)
```

→ Step 6 종료, Step 7 진입 안 함.

---

## Phase 4.8 — Step 7 A6000 Figure 4/5/6 plot 계획

### 8.1 작업 범위

파일 생성 / 실행 / plot 일체 금지. 계획만 제시.

### 8.2 핵심 결정 사항

- **A100 plot 스크립트 참고**: [results/plot_fig4_5.py](results/plot_fig4_5.py) (canonical), [results/plot_fig6_v1.py](results/plot_fig6_v1.py) (참고)
  - 둘 다 read-only, 수정 X
- **subplot layout / FLOPs 공식 / panel 레이블 / color / x-axis**: A100 그대로
- **차이 1 — pickle 구조**: A100 2-tuple (`time_f, time_b`) vs A6000 4-tuple (`time_f, time_b, status, err_msg`). 별도 A6000 script 작성, A100 script 수정 안 함.
- **차이 2 — FA1 data**: A100 stdout regex 그대로 사용 가능. 파일명 패턴만 업데이트 (`config_NN_seqSSS_hHH_dDD_(non)causal.stdout.txt`).
- **metric-level availability** (핵심):
  - FA2/Triton/PT/xformers (pickle): `benchmark_fwd_bwd` 1회 호출 → status='ok' 일 때만 3 metric 사용
  - FA1 (stdout): section 별 독립 판정 — `hardware_required` 라도 forward section 은 stdout 에 있으면 Fig 5 에 사용
- **failure 시각화 옵션** (3가지 제안 → 사용자 승인 시 결정):
  - A. silent drop (NaN bar 생략)
  - B. 회색 hatch + 짧은 라벨 (`SHMEM`/`HW guard`/`OOM`/`skip`) — 추천
  - C. 0 높이 bar + bar 위 텍스트만
- **baseline order**: PyTorch / FlashAttention-1 / xFormers / FlashAttention Triton / FlashAttention-2 (A100 plot_fig4_5.py 와 동일)
- **출력 디렉토리**: `results/a6000_figures/`

### 8.3 사용자 결정 요청

- failure 시각화: A / B / C 중 → **사용자 선택: B**
- optional availability CSV/MD → **사용자 선택: 반드시 생성**
- plot label 표기 → 명시 (`PyTorch`, `FlashAttention-1`, `xFormers`, `FlashAttention Triton`, `FlashAttention-2`)

→ Step 7 종료, Step 8 진입 안 함.

---

## Phase 4.9 — Step 8 Plot 생성 + availability table

### 9.1 작업 범위

3 PNG + availability CSV/MD 생성**까지만**. 결과 해석 / ranking / A100 비교 모두 금지.

### 9.2 산출 script

`results/a6000_figures/plot_a6000_figures.py` (15,555 B)

핵심 함수:
- `parse_fa1_stdout(text)`: A100 plot_fig4_5.py 의 regex (`FlashAttention - {section}\n.*?\n\s+(\d+\.\d+)\s+(ms|us)`) 그대로 사용. ms / us 둘 다 처리.
- `classify_fa1_stderr(text)`: missing section 의 reason 분류 (`hardware_required` / `oom` / `shmem_oom` / `error` / `ok`)
- `get_metric(impl, causal, hdim, sl, mode)`: 4-tuple pickle 또는 stdout section 에서 `(tflops_value | NaN, status, reason, time_seconds)` 반환

### 9.3 산출 PNG (각 1789 × 1189 px, RGBA, dpi 120)

| Fig | 의미 | 파일 | 크기 |
|---|---|---|---|
| Fig 4 | forward + backward throughput | `fig4_a6000_reproduction.png` | 146,791 B |
| Fig 5 | forward-only throughput | `fig5_a6000_reproduction.png` | 145,395 B |
| Fig 6 | backward-only throughput | `fig6_a6000_reproduction.png` | 141,161 B |

각 figure 2×2 subplot (`(a)~(d)`), 4 panel ×  6 seqlen (512~16k) ×  5 baseline. Failure marker = 회색 hatch + 짧은 라벨 (옵션 B), figure 하단 legend 에 5 baseline color + 4 failure marker 종 설명.

### 9.4 산출 availability table

`a6000_metric_availability.csv` (25,041 B, 360 rows), `a6000_metric_availability.md` (1,010 B).

CSV 컬럼: `figure / metric / config_idx / seqlen / headdim / causal / backend / available / status / reason / time_seconds`.

총 360 entry = 3 figs × 5 backends × 24 configs:

| backend | available | unavailable |
|---|---|---|
| PyTorch | 60 | **12** (4 seq=16k × 3 metrics, `skipped`) |
| FlashAttention-1 | 48 | **24** (12 hdim=128 × 2 metrics: bwd + fwd_bwd, `hardware_required`) |
| xFormers | 72 | **0** |
| FlashAttention Triton | 36 | **36** (12 hdim=128 × 3 metrics, `shmem_oom`) |
| FlashAttention-2 | 72 | **0** |
| **합계** | **288** | **72** |

### 9.5 FA1 hdim=128 metric-level availability (12 configs × 3 metrics = 36 entries)

| metric | available | unavailable |
|---|---|---|
| fwd | **12** | 0 |
| bwd | 0 | **12** |
| fwd_bwd | 0 | **12** |

→ stdout section parsing 의 효과 직접 입증: `hardware_required` config 12개 모두 forward section 은 stdout 에 출력되어 있으므로 Fig 5 에서 FA1 bar 가 가시 (예: 26~36 TFLOPs/s 범위), backward / fwd+bwd 는 미출력으로 Fig 6 / Fig 4 에서 `HW guard` hatch marker. config-level status 를 metric 전체에 일괄 적용했다면 36/36 unavailable 로 silent drop 되어 정보 손실 발생.

### 9.6 PNG visual inspection 결과

3 PNG 직접 Read tool 로 확인:
- Fig 5: 우상 (b) / 우하 (d) panel 에 FA1 hdim=128 forward bar (주황) 정상 표시, Triton (빨강) 자리에 6×2=12개 SHMEM hatch
- Fig 6: 같은 panel 에 FA1 (주황) + Triton (빨강) 모두 hatch marker (HW guard / SHMEM)
- Fig 4: Fig 6 와 동일 패턴
- 모든 figure 하단 legend 에 5 baseline + 4 failure 종 (SHMEM / HW guard / OOM / skip) 설명 포함

→ Step 8 종료, Step 9 진입 안 함.

---

## Phase 4.10 — Step 9 Figure 패키징

### 10.1 작업 범위

파일 검증 + zip 생성 + 사용자 다운로드 목록 정리**까지만**. JOURNEY 수정 / 해석 금지.

### 10.2 산출

- `a6000_figures.zip` (356 KB, 364,132 B) — 6 entries: 3 PNG + script + CSV + MD

### 10.3 사용자 다운로드 권장 목록

A6000 Phase 4 결과 전체:

| 우선순위 | 파일 | 크기 | 용도 |
|---|---|---|---|
| 1 | `results/a6000_figures.zip` | 356 KB | 발표 / 보고서용 그래프 3장 + availability 표 + plot script |
| 2 | `results/fa1_a6000_phase4_official.zip` | 76 KB | FA1 raw measurement audit trail |

**합계 432 KB**.

(선택) 외부 자산:
- `results/causal_runs_a6000/flash2_attn_time_a6000.plk` (4,902 B) — FA2 pickle, plot script 가 input 으로 참조
- `JOURNEY3.md` (Phase 3 기록), `JOURNEY4.md` (본 문서, Phase 4 기록), `sorry.md` (이전 unauthorized FA1 시도 회고)

→ Step 9 종료.

---

## 메타 — 이번 Phase 에서 배운 reproducibility 교훈

### M1. Step-gated execution protocol 이 부작용 차단

[sorry.md](sorry.md) 의 5단 연쇄 (모호 발화 → 즉시 실행 모드 → 단계 승인 누락 → 기존 자산 무시 → JOURNEY 임의 작성 → 사용자 시그널 누적 무시) 가 이번 Phase 에선 0건. **Why:** 사용자가 prompt 마다 "이번 단계에서 허용되는 작업 / 절대 하지 말 것 / 보고 항목" 을 명시해서 자율 추론 여지를 차단함. **How to apply:** AI 가 자율적으로 의도 추론하기 어려운 작업 (새 hardware 이식, 별도 venv 작업, 외부 라이브러리 빌드 등) 은 prompt 자체에 step boundary 를 박는 것이 안전.

### M2. metric-level availability vs config-level status

같은 config 가 forward 는 통과 / backward 는 실패할 수 있음 — FA1 hdim>64 backward guard 가 정확히 그 케이스. config-level status (`hardware_required`) 를 3 figure 모두에 일괄 적용했다면 forward TFLOPs/s 측정값이 silent drop 됨. **Why:** stdout 의 section 별 출력 구조 (forward → backward → fwd+bwd 순차 실행) 가 metric-level 정보를 자연스럽게 보존. **How to apply:** sequential measurement 가 partial-fail 가능한 환경에선 status 분류기와 plot 의 NaN 판정을 분리. 분류기는 config-level, plot 은 metric-level.

### M3. uv venv 의 pip 부재 → `pip list` 가 system 패키지 표시

`uv venv` 는 venv 안에 pip 을 설치하지 않음. venv activate 후 `which pip` 가 fallback 으로 `/opt/conda/bin/pip` (system) 을 가리킴. `pip list` 도 system 패키지 보여줌 → 환경 검증 시 잘못된 버전 정보 표시. **Why:** uv 가 자체 도구 (`uv pip`) 를 권장하는 설계. **How to apply:** uv venv 환경에선 무조건 `uv pip list` 사용. env_info 등 환경 snapshot 에 caveat 명시.

### M4. 원본 무수정 보장의 기술적 patterns

paper 코드 무수정 원칙 준수를 위한 기술적 patterns:
- helper script 가 원본을 **read-only 로 1회 read** 후 사본만 write
- 정규식 anchor (`^var = \d+\s*$` 같은 module-level 정확 매치) 로 다른 영역 변경 위험 차단
- 작업 전후 SHA256 + `git status --short` 둘 다 확인
- 사본 / 산출물은 결과 폴더 내부에만, 원본 옆에 두지 않음

이번 Phase 의 [gen_fa1_a6000_configs.py](results/fa1_a6000_phase4_official/gen_fa1_a6000_configs.py) 가 이 패턴 적용 — 24 사본 생성 후 원본 SHA256 동일.

### M5. fault isolation 의 status 분류 우선순위

`parse_status.py` 의 priority order 는 중요. 예: `hardware_required` 는 stderr 에 "shared memory" 단어를 포함하지만 `OutOfResources` 클래스가 아닌 RuntimeError 이므로 `shmem_oom` 으로 잘못 잡히면 안 됨. **Why:** 같은 "shmem" 키워드라도 (a) Triton kernel launch 단계의 무자비한 거부 (b) FA1 source 의 의도적 runtime guard 는 의미가 다름. **How to apply:** classifier 작성 시 가장 구체적인 status 부터 priority 부여. 본 Phase 의 순서: `unknown → ok → hardware_required → shmem_oom → timeout → flash_ok_pytorch_failed → oom → error`.

### M6. parse_status.py 의 stderr_head 추출 1차 버그

`stderr_head` 가 stderr 첫 줄 (`Traceback (most recent call last):`) 만 잡아서 핵심 에러 라인 (마지막 `RuntimeError: ...` 또는 `torch.cuda.OutOfMemoryError: ...`) 이 사라짐. classify() 함수는 이미 의미 있는 라인 추출 했는데 stderr 첫 줄로 덮어쓰는 로직 버그. **Why:** "첫 non-empty 줄이 가장 informative 할 것" 이라는 잘못된 가정. **How to apply:** Python traceback 의 핵심은 마지막 줄 (exception 메시지). 또는 classifier 가 이미 추출한 정보를 우선 사용.

### M7. matplotlib 사이드이펙트의 양면성

[sorry.md](sorry.md) §1.6 에서 명시한 잔존 matplotlib 패키지가 본 Phase Step 8 에서 그대로 활용됨 — 새 install 없이 plot 생성 가능. 한편으론 unauthorized 작업의 사이드이펙트가 후속 작업에 도움이 된 결과 (의도와 다른 잔존이지만 결과적으로 우호적). **How to apply:** 환경 변경 (패키지 install 포함) 도 작업 일부로 간주하고 사후 정리 / 명시 보존 결정 필요. 본 Phase 에선 plot 자체가 정식 step 이므로 matplotlib 잔존이 정식 환경 일부로 흡수됨.

---

## 자산 인벤토리 (이번 Phase 추가분만)

```
/nas/home/ohsohs/flash-attention-fa1/                        # 신규 — FA1 v1.0.9 + venv + SM86 빌드
├── .venv/                                                    # Python 3.11.15
├── flash_attn_cuda.cpython-311-x86_64-linux-gnu.so          # 156 MB
├── build.log
└── (rest = FA1 paper source, 무수정 — SHA256: 70bec0...defcb4)

/nas/home/ohsohs/flash-attention/results/
├── fa1_a6000_phase4_official/                                # Step 2~5 산출 + Step 6 패키징
│   ├── MANIFEST.txt
│   ├── env_info.txt
│   ├── build.log                                             # FA1 build 로그 복사본
│   ├── gen_fa1_a6000_configs.py                              # config 생성 helper
│   ├── run_sweep.sh                                          # 24 sequential runner
│   ├── parse_status.py                                       # status 분류기
│   ├── sweep_stdout.log
│   ├── sweep_gpu_pre.txt / sweep_gpu_post.txt
│   ├── status_summary.csv / status_summary.md
│   ├── configs/                                              # 24 .py
│   └── raw/                                                  # 75 files (24×3 + SMOKE×3)
├── fa1_a6000_phase4_official.zip                             # 76 KB (Step 6)
├── a6000_figures/                                            # Step 8 산출
│   ├── plot_a6000_figures.py                                 # 15.5 KB
│   ├── fig4_a6000_reproduction.png                           # 143 KB
│   ├── fig5_a6000_reproduction.png                           # 142 KB
│   ├── fig6_a6000_reproduction.png                           # 138 KB
│   ├── a6000_metric_availability.csv                         # 25 KB (360 rows)
│   └── a6000_metric_availability.md                          # 1 KB
└── a6000_figures.zip                                         # 356 KB (Step 9)

/nas/home/ohsohs/flash-attention/
└── JOURNEY4.md                                               # 본 문서
```

### 원본 무수정 확인 (이번 Phase)

- `/nas/home/ohsohs/flash-attention-fa1/benchmarks/benchmark_flash_attention.py` (FA1 v1.0.9 paper code) — SHA256 변화 없음
- `/nas/home/ohsohs/flash-attention/results/plot_fig4_5.py` (A100 plot canonical) — mtime 2026-05-11 그대로
- `/nas/home/ohsohs/flash-attention/results/plot_fig6_v1.py` (A100 plot v1) — mtime 2026-05-11 그대로
- `/nas/home/ohsohs/flash-attention/results/causal_runs_a6000/flash2_attn_time_a6000.plk` (Phase 3 FA2 pickle) — Step 8 에서 read 만
- Phase 3 자산 (`benchmarks/benchmark_causal_a6000.py`, `smoke_a6000.py`, `sweep.log` 등) — 무수정 보존
- `JOURNEY3.md` — Phase 3.5.4 "Phase 4 후보" 언급만 있는 상태 그대로 (line 36, 219, 319, 324), 정식 Phase 4 본문 추가 안 함 (그 책임은 본 JOURNEY4.md 가 가짐)

---

## 시간 비용 합계 (Phase 4)

| 단계 | 시간 |
|---|---|
| Step 0 read-only 점검 | ~2분 |
| Step 1 계획 수립 (planning report 작성) | ~10분 |
| Step 2 FA1 환경 셋업 (clone 1 + venv 1 + 의존성 3 + 빌드 4 + 검증/env_info 2) | ~11분 |
| Step 3 24 config 생성 (helper 작성 + 실행 + 검증) | ~7분 |
| Step 4 smoke test (config_01 실행 + 검증) | ~2분 |
| Step 5 full sweep (백그라운드 15분 34초 + Monitor + parse_status 작성/실행/1차 버그 보정) | ~25분 |
| Step 6 패키징 (MANIFEST + zip + 검증) | ~10분 |
| Step 7 plot 계획 수립 | ~10분 |
| Step 8 plot script 작성 + 실행 + 검증 | ~15분 |
| Step 9 figure 패키징 | ~5분 |
| JOURNEY4.md 작성 (본 문서) | ~15분 |

**Phase 4 총 시간**: 약 **2시간**.

누적 (Phase 1 + 2 + 3 + 4): 약 **11-13시간**.

---

## 보고서 / 발표 자료로 쓸 수 있는 핵심 사실

(해석 / claim 없이 사실만 — 해석 / ranking 판단은 별도 작업)

### 1. A6000 baseline 측정 완전성

A6000 (SM86, 48 GB) 환경에서 paper Fig 5 grid (24 configs, FP16) 의 5 baseline raw measurement 모두 확보:
- FA2 / Triton / PT / xformers: Phase 3 (`results/causal_runs_a6000/`)
- FA1: Phase 4 (`results/fa1_a6000_phase4_official/`)

각 baseline 의 metric-level availability 는 `a6000_figures/a6000_metric_availability.csv` 에 360 entry (3 fig × 5 backend × 24 config) 정리.

### 2. 실패한 측정의 종류 (silent drop 없이 모두 명시 표시)

| 종류 | 발생 위치 | 분류 | 시각화 |
|---|---|---|---|
| Triton hdim=128 12 configs (FA2 sweep) | shmem hardcoded for SM80 → SM86 launch 실패 | `shmem_oom` | 회색 hatch `///` + `SHMEM` |
| FA1 hdim=128 backward (12 configs, Phase 4) | source code 의 `requires A100 or H100` runtime guard | `hardware_required` | 회색 hatch `\\\\\\` + `HW guard` |
| PyTorch seq=16k (4 configs) | paper protocol 자발적 skip | `skipped` | 회색 hatch `...` + `skip` |
| PyTorch long-seq FA1 sweep (4 configs) | VRAM 부족 | (분류 `flash_ok_pytorch_failed`, FA1 metric 은 정상 사용 가능) | — |

### 3. A6000 Figure 4 / 5 / 6 plot 산출

- A100 plot_fig4_5.py 의 subplot layout / FLOPs 공식 / baseline order 그대로 적용
- 차이: A6000 의 4-tuple pickle 처리 + metric-level availability + failure marker 시각화
- 출력 3 PNG (1789 × 1189 px each)
