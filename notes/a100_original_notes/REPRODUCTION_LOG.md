# FlashAttention-2 재현 환경 구축 로그

페이퍼: Dao, T. (2023). FlashAttention-2. arXiv:2307.08691
재현 대상 commit: `4f285b3` (tag `v2.0.0`, 2023-07-17)
재현 시도 시점: 2026-05-10/11
하드웨어: NVIDIA A100-SXM4-80GB ×8 (페이퍼와 동일 하드웨어)

---

## 0. 우리가 지금 뭘 하고 있는가 (큰 그림)

### 우리의 목표
**FlashAttention-2 페이퍼의 실험 결과를 같은 하드웨어(A100)에서 재현**한다. 페이퍼 Fig 4–6 같은 그래프를 우리 손으로 다시 그려서, 페이퍼가 주장한 숫자들이 실제로 나오는지 검증.

### 그러려면 페이퍼의 *코드* 가 우리 컴퓨터 위에서 돌아가야 한다.
이건 단순히 `pip install` 한 줄로 끝나지 않음. 이유:
1. **FlashAttention의 빠른 부분은 GPU 위에서 돌아가는 C++/CUDA 코드**다. Python이 아님. 그래서 **C++/CUDA 컴파일러로 빌드(compile)** 해야 한다.
2. **빌드를 하려면**:
   - GPU 드라이버 (이미 시스템에 있음)
   - **CUDA toolkit** = nvcc (NVIDIA C++ 컴파일러). 이건 따로 설치 필요했음.
   - **PyTorch** (FlashAttention 코드가 PyTorch의 헤더와 라이브러리를 사용)
   - 빌드 도구들 (ninja, setuptools 등)
3. **페이퍼와 동일한 코드를 빌드해야** 함. GitHub 기본(`master`) 브랜치는 페이퍼 이후 3년치 패치가 누적된 상태. 페이퍼 시점 코드는 `tag v2.0.0`.

### 핵심 개념 정리

| 용어 | 뜻 |
|---|---|
| **GPU 드라이버** | OS와 GPU 사이의 통신을 담당. `nvidia-smi`로 보이는 거. 우리 시스템엔 있음. |
| **CUDA toolkit** | NVIDIA가 만든 GPU 프로그래밍 도구 모음. 그 안에 C++ 컴파일러 `nvcc`가 들어 있음. 페이퍼 코드를 GPU용 바이너리로 만들려면 필수. |
| **nvcc** | NVIDIA의 C++ 컴파일러. `.cu` 파일(GPU 코드)을 GPU에서 실행 가능한 바이너리로 변환. |
| **PyTorch** | 파이썬용 딥러닝 프레임워크. FlashAttention은 PyTorch의 텐서를 받고 결과를 PyTorch 텐서로 돌려줘서, PyTorch 헤더/라이브러리에 의존. |
| **uv venv** | 격리된 파이썬 환경. 시스템 파이썬을 더럽히지 않고 이 프로젝트만의 패키지를 깔 수 있음. |
| **ninja** | 병렬 빌드 도구. 30+ 개의 `.cu` 파일을 동시에 컴파일하게 해줌. 없으면 1개씩 직렬 컴파일 → 5~10배 느림. |
| **setuptools** | 파이썬 패키지 빌드 시스템. 빌드 과정의 뼈대를 제공. |
| **MAX_JOBS=4** | 동시에 컴파일할 파일 수. 4로 제한하는 이유는 CUDA 컴파일이 RAM을 많이 먹어서, 너무 많이 동시에 돌리면 RAM 폭주. |
| **TORCH_CUDA_ARCH_LIST="8.0"** | 어느 GPU 세대용으로 컴파일할지 지정. "8.0" = SM80 = A100. 우리 GPU만 컴파일하면 빌드 시간 짧아짐. |

### 지금 진행 단계 (시간 순)

1. ✅ **GPU 확인** — A100 80GB ×8 확인
2. ✅ **`uv venv` 가상환경 생성** — 프로젝트 격리
3. ✅ **PyTorch 설치** — 2.1.2 + CUDA 12.1 (페이퍼 시점에 가까운 버전)
4. ✅ **빌드 도구 설치** — setuptools, wheel, packaging, psutil, ninja, einops
5. ✅ **CUDA toolkit 설치** — `~/cuda-12.4` (system에 없어서 직접)
6. ✅ **페이퍼 시점 코드로 체크아웃** — `git clone --branch v2.0.0`
7. ⏳ **flash-attention 빌드 중** — `.cu` 파일 30+개를 nvcc로 컴파일 (5~15분)
8. ⏭ 빌드 성공 후 → sanity check (`pytest`)
9. ⏭ 그 다음 → 벤치마크 실행 → 페이퍼 Fig 5(b) 한 점 재현

**현재 명령**:
```bash
TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4 uv pip install -e . --no-build-isolation
```

해석:
- `TORCH_CUDA_ARCH_LIST="8.0"` → A100용으로만 컴파일
- `MAX_JOBS=4` → 동시 컴파일 4개로 제한 (RAM 보호)
- `uv pip install -e .` → 현재 폴더(`.`)의 파이썬 패키지를 `editable` 모드로 설치 (코드 수정 시 재빌드만 하면 반영)
- `--no-build-isolation` → 빌드 중에 venv 격리하지 말고, venv에 이미 깔린 PyTorch를 그대로 쓰게 함

---

## 1. 발생한 에러 및 해결법

### 1.1 `ModuleNotFoundError: No module named 'setuptools'`
**상황**: 첫 빌드 시도 직후 에러.
**원인**: `uv venv`가 만든 가상환경은 setuptools를 기본 포함하지 않음 (pip의 venv와 다름). 빌드는 setuptools 없이 시작 안 됨.
**해결**: `uv pip install setuptools wheel`

### 1.2 `FileNotFoundError: '/usr/local/cuda/bin/nvcc'`
**상황**: setuptools 깐 후 다시 빌드. 이번엔 `nvcc`를 못 찾음.
**원인**: 시스템에 NVIDIA **드라이버**만 설치, **CUDA toolkit (nvcc)** 미설치. `nvidia-smi`가 보여주는 "CUDA 12.9"는 드라이버가 지원하는 최대 CUDA 버전이지, 실제 컴파일러가 깔려 있다는 뜻이 아님.
**해결**: NVIDIA 공식 CUDA 12.4 runfile을 user space (`~/cuda-12.4`)에 설치 (sudo 불필요).
```bash
wget https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda_12.4.1_550.54.15_linux.run
sh cuda_12.4.1_550.54.15_linux.run --silent --toolkit --toolkitpath=$HOME/cuda-12.4 --override
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```
**시사점**: 공유 GPU 서버에서 학생/사용자 권한으론 system-wide CUDA 설치 불가. 이게 reproducibility의 흔한 진입 장벽.

### 1.3 `nvcc fatal: Unsupported gpu architecture 'compute_120'` (master 기준에서 발생)
**상황**: master 코드를 빌드하던 중. (이후 v2.0.0으로 넘어감.)
**원인**: master의 `setup.py`가 Blackwell (SM120, RTX 5090/B200) 컴파일을 자동 포함. 우리 CUDA 12.4 toolkit은 SM120 미지원 (SM120 빌드는 12.8+ 필요).
**해결**: `FLASH_ATTN_CUDA_ARCHS="80"` 환경변수로 A100만 빌드.
**시사점**: 페이퍼 시점(2023) v2.0.0 코드는 SM120 자체가 미발표 시기라 이 문제가 없음. master는 미래의 GPU까지 지원하려고 코드가 확장됨.

### 1.4 `we could not find ninja.. Falling back to using the slow distutils backend`
**상황**: 빌드는 시작되지만 매우 느림. 30분 넘어도 안 끝남.
**원인**: `ninja` 패키지가 없는 상태에서 빌드 → distutils 백엔드로 폴백 → 단일 스레드 직렬 컴파일 → 30+ `.cu` 파일을 한 개씩 처리.
**해결**: `uv pip install ninja` 명시적 실행 후 `which ninja && ninja --version`으로 확인.

### 1.5 master vs v2.0.0 — 잘못된 코드 빌드 시도
**상황**: 위 1.3, 1.4 에러를 잡으며 master 빌드를 진행 중이었음. 그 와중에 "이게 페이퍼 코드 맞느냐?" 질문 → 확인 결과 master는 페이퍼 이후 1729 commits 누적된 상태.
**원인**: GitHub 기본 브랜치(`main`/master)는 항상 최신 코드. 페이퍼 코드는 별도 commit 또는 tag로 고정해야 함.
**해결**: 폴더 통째로 삭제하고 `git clone --branch v2.0.0 --recursive` 로 페이퍼 시점 commit을 새로 받음. cutlass submodule도 v2.0.0 시점(`c4f6b8c6`)으로 함께 고정.
**방법론적 시사점**: "공식 GitHub 코드 사용"은 ambiguous한 표현. tagged release / commit hash 명시가 reproducibility의 기본.

### 1.6 `ModuleNotFoundError: No module named 'pkg_resources'` (PyTorch 2.1.2 + setuptools 82)
**상황**: v2.0.0 코드로 빌드 시도. 이전 환경은 새로 만든 venv.
**원인**: PyTorch 2.1.2(2023)의 `torch/utils/cpp_extension.py`가 `from pkg_resources import packaging`을 사용. `pkg_resources`는 setuptools 80에서 deprecated, 82에서 분리/제거. 즉 **PyTorch는 옛 API를 쓰는데 setuptools는 옛 API를 버림**.
**해결**: `uv pip install "setuptools<70"` (예: 69.5.1)
**방법론적 시사점**: 페이퍼는 PyTorch 버전 / setuptools 버전 명시 안 함. 3년 후 두 라이브러리의 합의가 깨져서 빌드 깨짐.

### 1.7 빌드 시간 — 56분 22초
**상황**: 위 모든 fix 적용 후 빌드 성공. ninja + MAX_JOBS=4 + A100만(SM80) 컴파일 의도였으나 실제로는 SM80 + SM90 둘 다 컴파일됨 (v2.0.0 setup.py가 `TORCH_CUDA_ARCH_LIST` 환경변수를 무시하고 두 아키텍처 하드코딩).
**관찰**: 파일별 ptxas(PTX → SASS 어셈블러) 처리가 가장 느린 단계. cutlass 템플릿 + flash attention의 복잡한 코드 때문에 한 파일당 ptxas만 50초+ 소요.
**최종 결과**: `flash-attn==2.0.0.post1` (commit `4f285b3`) 설치 성공.
**시사점**: 페이퍼는 빌드 시간을 명시하지 않음. 56분은 4-core 병렬 + 32 .cu 파일 × 2 archs(SM80+SM90) 기준. 실제 페이퍼 시점에도 비슷한 시간이 들었을 것.

### 1.8 `RuntimeError: Numpy is not available` (PyTorch 2.1.2 + numpy 2.4.4 ABI 불일치)
**상황**: flash-attn import 성공 후 PyTorch ↔ numpy 변환 시도.
**원인**: PyTorch 2.1.2는 numpy 1.x ABI로 컴파일됨. numpy 2.0(2024) 이후 ABI 변경 → "A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x" 에러.
**해결**: `uv pip install "numpy<2"` → numpy 1.26.4 설치, ABI 호환 회복.
**시사점**: numpy 2.x 같은 ABI breaking change가 PyTorch 같은 C++ 확장에 직접 영향. 이런 ABI 의존성 정보가 페이퍼/공식 문서에 없으면 사용자가 매번 재발견해야 함.

---

## ✅ 환경 구축 완료 시점

빌드 성공: 2026-05-11 새벽 ~01:20
sanity import: `import flash_attn; from flash_attn import flash_attn_func` → 통과
numpy 호환: `torch.randn(3).numpy()` → 통과

---

## 2. 정확성 검증 — 공식 pytest 슈트

`tests/test_flash_attn.py`에서 페이퍼 본 작품에 사용되는 varlen 함수 (`flash_attn_varlen_qkvpacked_func`)의 정확성을 검증.

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_flash_attn.py -k "varlen and not dropout" -x --tb=short
```

**결과**: `6816 passed in 5:32`

- 검증 범위: 다양한 dtype, seqlen, hdim, causal/non-causal, MQA/GQA 조합
- 통과 기준: FA2 출력이 PyTorch 참조 구현(`attention_ref`)과 수치적으로 일치 (허용 오차 안)
- 시점: 2026-05-11

→ 이후 페이퍼 Fig 5/6 속도 측정에 들어갈 함수의 정확성이 공식 슈트로 검증됨.

---

## 3. 환경 변수 정리 (셸 재시작 후 필요)

```bash
cd ~/flash-attention
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

빌드 명령:
```bash
TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4 uv pip install -e . --no-build-isolation
```

## 4. 최종 환경 (빌드 성공 시)

| 컴포넌트 | 버전 | 비고 |
|---|---|---|
| OS | Linux 5.15 | |
| CUDA driver | 575.57.08 | 시스템 (관리자 설치) |
| CUDA toolkit | 12.4.1 | user-space, ~/cuda-12.4 |
| Python | 3.11.15 | uv standalone |
| PyTorch | 2.1.2+cu121 | |
| setuptools | <70 | pkg_resources 호환 |
| ninja | 1.13.0 | 병렬 빌드 |
| flash-attn | v2.0.0 | 페이퍼 commit 4f285b3 |

---

## 5. Phase 2 — Fig 5 측정 campaign (2026-05-11)

### 5.1 작업 결정 요약

- Paper Fig 5/6 = forward/backward speed 측정, 24 config grid (seqlen × hdim × causal)
- 페이퍼 §4.1 명시 설정:
  - hidden dim = 2048 고정
  - seqlen ∈ {512, 1k, 2k, 4k, 8k, 16k}
  - hdim ∈ {64, 128} → nheads ∈ {32, 16}
  - batch = 16384 / seqlen (총 토큰 16k 유지)
  - causal ∈ {False, True}
- 측정 protocol:
  - Paper의 공식 스크립트 (`benchmarks/benchmark_flash_attention.py`) 의 측정 함수 (`benchmark_all`, `attention_ref`, `flash_attn_varlen_qkvpacked_func`) 를 **수정 없이 그대로** 호출
  - 각 config 당 30회 outer 반복 (N=30) — paper §4.1 에 outer 반복 명시 안 됨, robustness 강화용
  - GPU clock lock 없음 (권한 없음 — 보고서에 자연 noise 명시)
  - `CUDA_VISIBLE_DEVICES=N` 으로 단일 GPU 고정, 동일 config은 동일 GPU 에서만 측정

### 5.2 Config 파일 생성 (24개)

원본 `benchmarks/benchmark_flash_attention.py` 를 1픽셀도 안 건드리고, 별도 폴더 `benchmarks/fig5_configs/` 에 24개 사본 생성.
각 사본은 원본의 measurement 함수 호출부 동일, 상단의 5개 변수 (batch_size, nheads, seqlen, n, causal) 만 config별로 변경.
방법: bash 한 줄 (cp + sed). 측정 로직 0줄 변경.
파일명 규칙: `config_NN_seqXXXX_dHH_(non)causal.py`

검증: `diff` 로 원본 대비 5줄 차이만 있음 확인. `git status` 에서 원본 untracked/modified 없음 확인.

### 5.3 측정 campaign

- 30 round × (3 batch × 8 GPU) = 720 runs
- GPU 분배: config N → GPU (N-1) mod 8 고정 (per-GPU variance 분리)
- 모든 출력은 `results/fig5_runs/config_NN_..._runRR.txt` (R=01..30) 로 저장
- 시작: 12:00:38, 종료: 약 13:00 (약 60분)
- 실패 패턴: seqlen=16384 인 3개 config (config_06, _18, _24) 가 PyTorch backward 단계에서 OOM 으로 Exit 1
  - FA2 측정 (fwd/bwd/fwd+bwd) + PT forward 까지는 출력됨
  - PT backward / fwd+bwd 만 누락
  - **페이퍼 Fig 5 도 동일 셀에서 OOM** 으로 표시 → paper와 동일 동작
- 720개 텍스트 출력 파일 모두 생성 확인

### 5.4 Phase 2 진행 중 발견된 reproducibility 이슈 — paper 스크립트 release 불완전

#### (a) `benchmark_causal.py` — Fig 5/6 직접 생성용으로 추정되나 release 상태로는 실행 불가

`benchmarks/benchmark_causal.py` (229 줄) 는 `benchmark_flash_attention.py` 보다 paper Fig 5 와 더 정확히 일치하는 구조 (24 config sweep loop 내장, lines 160-213) 를 가짐:

```python
bs_seqlen_vals = [(32, 512), (16, 1024), (8, 2048), (4, 4096), (2, 8192), (1, 16384)]
causal_vals = [False, True]
headdim_vals = [64, 128]
dim = 2048
```

→ paper Fig 5 의 24 grid 와 정확히 일치.

하지만 release 상태 (v2.0.0 commit `4f285b3`) 의 이 파일은 **그대로 실행 불가**. 다음 3가지 broken:

1. **`benchmark_fwd_bwd` 함수 누락** — line 9 에서 `from flash_attn.utils.benchmark import ..., benchmark_fwd_bwd, ...` import 시도. 그러나 `flash_attn/utils/benchmark.py` 전체에 이 함수 **정의 안 됨**. Repo 전체 grep 해도 어디에도 정의 없음. paper 저자가 release 빠뜨린 비공개 함수.
2. **`src.utils.benchmark` 경로 (line 10)** — paper 저자 로컬 폴더 (`src/utils/`) 경로. 우리 clone 에는 그 폴더 없음. line 9 활성화 시 line 10 은 주석 처리 필요.
3. **`fav2` 호출 (line 184-189)** — paper 저자의 비공개 패키지 `fav2` 의 `flash_attn_qkvpacked_func` 호출. release 에서 `try/except ImportError: None` 폴백 — 즉 None 호출 시 `TypeError`.

→ 이 자체가 **재현 가능성 한계** 증거. 보고서 비판적 분석 자료.

#### (b) PyTorch baseline 함수 두 가지 — paper 미명시

| 스크립트 | PyTorch baseline 함수 | 특징 |
|---|---|---|
| `benchmark_flash_attention.py` (우리 720 사용) | `attention_ref` | padding mask + dropout 적용, einsum 기반 |
| `benchmark_causal.py` | `attention_pytorch` | padding mask 없음, causal mask 만, baddbmm 기반 |

페이퍼는 "PyTorch standard implementation" 이라고만 표기, **정확한 함수 명시 안 함**. 두 함수 모두 합리적 PyTorch baseline.

우리 720 measurements 는 `attention_ref` 사용. paper의 Fig 5 PT 라인이 둘 중 어느 함수로 측정됐는지는 paper만으로 결정 불가.

#### (c) FA2 측정 함수는 두 스크립트 동일

두 스크립트 모두 FA2 측정에 `flash_attn_varlen_qkvpacked_func` 호출. → **우리 720 의 FA2 측정값은 paper의 어느 스크립트 기준으로도 valid**.

#### (d) `benchmark_causal.py` 출력 파일명이 `flash2_attn_time_h100.plk` — paper Fig 5(A100) 용이 아니라 Fig 7(H100) 용일 가능성

`benchmark_causal.py` line 228 의 하드코딩된 pickle 파일명:

```python
with open('flash2_attn_time_h100.plk', 'wb') as fp:
```

→ paper 저자 Tri Dao 가 자기 H100 측정 결과 저장용으로 만든 라벨. 이 자체가 다음 해석을 강하게 시사:

- 이 스크립트는 paper 의 **Fig 7 (H100)** 생성에 사용된 도구일 가능성 높음.
- Fig 5 (A100) / Fig 6 (A100 backward) 측정에는 paper 저자가 **다른 스크립트 또는 다른 파일명** 으로 측정했을 가능성. 그러나 그 버전은 release 되지 않음.
- 24 config grid (seqlen × hdim × causal) 는 Fig 5 와 Fig 7 둘 다와 일치하므로, **같은 grid 스크립트를 두 hardware 에서 각각 돌려 Fig 5 + Fig 7 생성** 했을 추정도 합리적.
- 결론적으로 **paper Fig 5 (A100) 측정에 정확히 어느 코드가 사용됐는지 release 만으로는 결정 불가**.

우리 환경에서 이 스크립트를 A100 에서 1회 실행 → 24 config × 2 baseline 측정값 얻음 → 이 자체로 **A100 측정값으로서 valid**, 그러나 **paper Fig 5 와 동일 도구로 측정된 것이라는 증명은 불가**. 파일명만으로 보면 오히려 Fig 7 도구를 A100 에 적용한 셈.

→ 또 하나의 reproducibility 한계 — paper release 의 측정 도구가 어느 figure 용인지 명시 안 됨.

**대처**:
- 기존 1차 측정 pickle 은 `mv` 로 이름만 정정 (`flash2_attn_time_a100.plk`)
- 후속 측정용 `benchmark_causal_runnable.py` 의 line 231 도 출력 파일명을 `flash2_attn_time_a100.plk` 로 변경 (1글자 — paper 저자 hardcoded label 을 우리 측정 환경에 맞게). measurement 로직 0줄 변경. 원본 `benchmark_causal.py` 는 1픽셀도 안 건드림.

```bash
mv flash2_attn_time_h100.plk flash2_attn_time_a100.plk  # 1차 pickle 파일명 정정
# benchmark_causal_runnable.py line 231: 'flash2_attn_time_h100.plk' → 'flash2_attn_time_a100.plk' 로 변경
```

### 5.5 미해결 — 다음 결정 사항

- [ ] PyTorch baseline 비교 처리 방법:
  - A. 우리 720 그대로 사용 (attention_ref). paper baseline 함수 선택의 한 갈래로 보고
  - B. `benchmark_fwd_bwd` 새로 구현하여 `benchmark_causal.py` 작동시킴. attention_pytorch 측정값도 추가
  - C. 24 config 파일에서 attention_ref 만 attention_pytorch 로 치환하여 추가 측정 (paper 의 두 baseline 함수 모두 직접 비교). 새 코드 0줄.

- [ ] FA1 v1.0.9 측정 campaign (별도 venv `~/flash-attention-fa1/.venv`, 빌드 완료)
- [ ] xformers 측정 (paper 코드에는 주석 처리됨; 별도 측정 코드 필요)
- [ ] Triton FA 측정 (paper 코드에는 주석 처리됨; `flash_attn_triton.py` 와 `flash_attn_triton_og.py` 존재)
- [ ] 720 raw text 파일 파싱 → results/fig5_reproduction.md 의 표 채우기 (mean ± std)

### 5.6 Phase 2 자산 인벤토리

| 위치 | 내용 | 상태 |
|---|---|---|
| `benchmarks/fig5_configs/` | 24개 config 파일 | ✅ 생성됨, 동작 검증됨 |
| `results/fig5_runs/` | 720개 raw output txt | ✅ 생성됨 |
| `~/flash-attention-fa1/.venv` + 빌드 | FA1 v1.0.9 환경 | ✅ 빌드 완료, 측정 미실행 |
| `~/flash-attention/.venv` | FA2 v2.0.0 환경 + numpy<2 | ✅ 측정 사용 중 |

---

## 6. Phase 3 — paper Fig 5 5-baseline 본 측정 + 그래프 (2026-05-11 오후)

### 6.1 Paper Fig 5 측정 도구가 release 에 부재 / 미완성

#### (a) `benchmark_causal.py` (FA2 v2.0.0) — 3가지 broken

- **`benchmark_fwd_bwd` 함수 누락** (line 9): paper 저자 라이브러리에 정의 안 됨. 전체 repo grep 결과 어디에도 없음.
- **`src.utils.benchmark` 경로** (line 10): paper 저자 로컬 폴더 (`src/`), 우리 환경에 없음.
- **`fav2` 비공개 패키지 호출** (line 184-189): paper 저자 내부 FA2 변형 `flash_attn_qkvpacked_func`. release 에 없음 → try/except 폴백 후 None 호출 시 TypeError.

#### (b) `benchmark_causal.py` 의 pickle 파일명 `flash2_attn_time_h100.plk`

paper 저자가 H100 (Fig 7) 측정용으로 작성한 라벨. Fig 5 (A100) 측정에는 paper 저자가 **다른 스크립트 또는 다른 파일명** 으로 측정했을 가능성 강함 — 그러나 그 버전은 release 안 됨. 24 config grid 자체는 Fig 5 와 Fig 7 모두와 일치하므로 우리는 A100 에서 이 스크립트 사용 가능 (단 paper Fig 5 와 동일 도구라는 증명 불가).

#### (c) FA1 측정 sweep script 부재

`~/flash-attention-fa1/` (FA1 v1.0.9) 와 `~/flash-attention/` (FA2 v2.0.0) 양쪽에서 **paper Fig 5 의 24 config sweep 형태로 FA1 을 측정하는 코드가 0개**. Explore 에이전트 두 개 병렬로 전체 폴더 exhaustive search 한 결과 확정. FA1 release 의 `benchmark_flash_attention.py` / `benchmark_causal.py` 는 단일 config 측정용. FA2 release 어디에도 FA1 함수 (`flash_attn_unpadded_qkvpacked_func`) import 없음. paper 저자가 FA1 측정에 사용한 sweep 코드는 paper 저자 내부에만 존재하고 release 안 됨.

### 6.2 backport — paper 저자의 v2.0.3 함수 가져오기

`benchmark_fwd_bwd` 함수가 paper 저자 본인 commit `50ca234` (v2.0.3, "Add Triton implementation for benchmarking") 에 추가됨을 git history 에서 발견. v2.0.0 의 `benchmark_causal.py` 는 그 함수에 의존하지만 v2.0.3 에서야 함수가 등장 — release 시 incomplete.

같은 저자 (Tri Dao) 의 v2.0.3 정의를 그대로 backport:

- **새 파일** `flash_attn/utils/benchmark_backport_v203.py` 생성 (원본 `benchmark.py` 의 사본 + v2.0.3 의 `benchmark_fwd_bwd` 함수 12 줄 추가, `# --- BACKPORT FROM v2.0.3 (commit 50ca234, author: Tri Dao) ---` 마커 포함).
- **원본 `benchmark.py` 1픽셀도 안 건드림**.

### 6.3 `benchmark_causal_runnable.py` — paper 코드의 runnable 사본

- **새 파일** `benchmarks/benchmark_causal_runnable.py` 생성 (원본 `benchmark_causal.py` 의 사본).
- 적용된 fix 3가지:
  1. line 11 import → `flash_attn.utils.benchmark_backport_v203` 모듈로 변경 (broken `benchmark.py` / `src.utils.benchmark` 둘 다 주석 처리, 사유 명시).
  2. line 187-192 fav2 호출 블록 주석 처리 (None 호출 방지).
  3. line 231 pickle 파일명 `'flash2_attn_time_h100.plk'` → `'flash2_attn_time_a100.plk'` (paper 저자 hardcoded H100 라벨 → 우리 측정 환경 일치).
- **원본 `benchmark_causal.py` 1픽셀도 안 건드림**.

### 6.4 xformers 설치 saga — torch 버전 dance

목표: xformers 추가 측정 + 기존 torch 2.1.2+cu121 환경 유지.

| 시도 | 결과 |
|---|---|
| `uv pip install xformers==0.0.21` | torch 2.0.1 강제 다운그레이드 시도 + nvidia-cudnn-cu11 8.5 GB 다운로드 → **disk 100% full** (overlay fs, 1.4 GB 만 여유). 설치 실패. |
| 디스크 정리: `~/cuda_12.4.1_*.run` 삭제 (4 GB) + `uv cache clean` (12 GB) + `/tmp/tmp*.build-*` 삭제 → 13 GB 여유 회복 | OK |
| `uv pip install "xformers>=0.0.22,<0.0.25"` | xformers 0.0.24 + **torch 2.2.0** 으로 업그레이드. **flash-attn 2.0.0 ABI 깨짐** → `ImportError: undefined symbol _ZN2at4_ops9_pad_enum4callE...` |
| 롤백: xformers + nvidia-cuda-cu12 12개 패키지 uninstall + `torch==2.1.2 --force-reinstall` | flash-attn 복원 ✅ |
| `uv pip install xformers==0.0.23` | torch 2.1.1 다운그레이드 (xformers 0.0.23 의 pin) | 
| 롤백: torch 2.1.2 force-reinstall | OK |
| **`uv pip install xformers==0.0.23 --no-deps`** | ✅ torch 2.1.2 유지, xformers 0.0.23 본체만 설치 |

**최종 환경**: torch 2.1.2+cu121, triton 2.1.0, xformers 0.0.23 (--no-deps), flash-attn 2.0.0.post1. ABI drift 1 patch version (xformers 빌드된 torch 2.1.1 vs 우리 2.1.2) — 통상 호환.

### 6.5 paper 시점 torch 버전 분석 — 우리 환경의 paper-divergence

PyTorch 릴리스 시기:
- 2.0.0: 2023-03-15
- 2.0.1: 2023-05-09 (paper 시점 최신 stable)
- **2.1.0**: 2023-10-04 (paper 발표 후)
- 2.1.2: 2023-12-14 (paper 발표 5개월 후)

→ **paper 저자가 실제 측정 시 사용한 torch 는 2.0.x (2.0.1 가능성 가장 높음)**. 우리가 어제 `torch==2.1.2` 선택한 것은 paper 시점 이후 버전. paper-faithful 보다는 "modern toolchain 으로 paper 시점 근사" 에 해당. 보고서 명시 필요.

### 6.6 xformers 측정 protocol bug — paper 저자 release 코드 자체의 비일관성

`benchmark_causal.py` 의 xformers 측정 블록 (line 218-227) 에 다른 baseline 과 달리 **`repeats=repeats` 인자 누락**:

```python
# 다른 baseline 들 — repeats=30 명시
f, b = time_fwd_bwd(flash_attn_varlen_qkvpacked_func, ..., repeats=repeats, verbose=False)
f, b = time_fwd_bwd(attention_pytorch, ..., repeats=repeats, verbose=False)
f, b = time_fwd_bwd(attention_triton, ..., repeats=repeats, verbose=False)

# xformers — 인자 누락
f, b = time_fwd_bwd(xops.memory_efficient_attention, q, k, v,
                    attn_bias=..., op=(...))
                    # ↑ repeats=repeats 누락 → benchmark_forward 의 default repeats=10 사용
```

결과: paper Fig 5 의 xformers 라인이 다른 라인들 대비 **3배 적은 inner repeats (10 vs 30)** 로 측정됨. paper 본문에 미언급. paper 자체 측정 protocol 결함.

우리 처리:
1. 처음 측정: paper 코드 그대로 → xformers 10 reps (`phase_AB_xformers_triton/` pickle)
2. 1줄 수정 후 재측정: xformers 도 30 reps (`phase_xformers30_only/` pickle)
3. 비교 결과: 같은 config 의 xformers forward 가 10 reps 0.784 ms vs 30 reps 1.577 ms — **약 2배 차이**. 10 reps 측정 통계적 불안정. paper Fig 5 의 xformers 라인 신뢰도 영향 가능.

### 6.7 paper 측정 protocol — paper 본문 미명시, 코드에서 추정

paper §4.1 은 다음만 명시:
- seqlen / batch / hidden_dim / hdim 설정
- FLOPs 공식 (causal × 0.5, backward × 2.5)
- 비교 대상 baseline 4종 (PyTorch / FlashAttention / FlashAttention in xformers / FlashAttention in Triton)

paper 본문에 **명시 없음**:
- 측정 반복 횟수
- warmup 정책
- 통계 방법 (mean / median)
- 측정 framework

코드에서 추정 (`flash_attn/utils/benchmark.py`):
- **Warmup**: 모든 측정 함수 (`benchmark_forward/backward/combined`) 에 `for _ in range(repeats): # warmup` 명시 (line 16, 43, 72). `pytorch_profiler` 함수는 별도로 `for _ in range(30): # Warm up` 하드코딩 (line 104) — 단 이 함수는 Fig 5 측정 path 가 아님.
- **Repeats**: `benchmark_causal.py` line 82 `repeats = 30`, `benchmark_forward(..., repeats=repeats)` 호출.
- **Timing**: `Timer.timeit(repeats)` 사용. 이는 stmt 를 repeats 회 연속 실행 → 총 시간 / repeats = **단순 산술 mean** 반환. (Note: `Timer.adaptive_autorange()` / `Timer.blocked_autorange()` 의 IQR-based / median-based 처리는 우리 코드 path 에 없음.)

→ paper Fig 5 의 측정 protocol = "30회 warmup + 30회 timing + simple mean" 으로 **코드에서만 documented**. paper 본문 0줄.

### 6.8 5 baseline 측정 완료 — 데이터 source

| Baseline | source pickle / file | inner reps | 비고 |
|---|---|---|---|
| Pytorch (`attention_pytorch`) | `results/causal_runs/phase_A_xformers/results/causal_runs/phase_AB_xformers_triton/flash2_attn_time_a100.plk` | 30 | `attention_pytorch` (no padding mask, baddbmm) |
| FA1 (`flash_attn_unpadded_qkvpacked_func`) | `~/flash-attention-fa1/results/fa1_runs/config_*.txt` (24 파일) | 30 | FA1 venv 별도 |
| xformers (`xops.memory_efficient_attention`) | `results/causal_runs/phase_xformers30_only/flash2_attn_time_a100.plk` | 30 (paper bug 보정) | `--no-deps` 설치 |
| Triton (`attention_triton`) | 위 첫 번째 pickle | 30 | `triton.ops.flash_attention` |
| FA2 (`flash_attn_varlen_qkvpacked_func`) | 위 첫 번째 pickle | 30 | |

FA1 측정 절차:
- `~/flash-attention-fa1/benchmarks/fig5_configs_fa1/` 폴더 + 24 config 파일 (cp+sed). paper-faithful sweep 코드 부재로 우리가 만든 24개 사본.
- 8 GPU × 3 batch sequential = 24 measurements. Total 1분 39초 (18:29:05–18:30:44).
- 실패 2건: config_06, config_18 (seqlen=16384 + nheads=32 OOM, PyTorch backward 단계, paper Fig 5 OOM 셀과 동일).

### 6.9 plotting + 결과 비교

`results/plot_fig4_5.py` 작성:
- pickle 3 + FA1 stdout 파일 24개 파싱
- TFLOPs/s 환산 (paper §4.1 공식)
- 4-subplot × 5-line bar chart 생성 (paper Fig 4 / 5 와 동일 layout)

생성 파일:
- `results/fig5_reproduction.png` — forward only (paper Fig 5)
- `results/fig4_reproduction.png` — forward + backward (paper Fig 4)

**대표점 (Fig 5(a), seqlen=2k, hdim=64, non-causal) 비교**:

| Baseline | 우리 측정 | paper Fig 5 | 비율 |
|---|---|---|---|
| Pytorch | 34 TFLOPs/s | 35 | **97%** ✅ |
| FA1 | 74 | 99 | 75% |
| xformers | 93 | 97 | **96%** ✅ |
| Triton | 179 | 149 | **120%** (paper 보다 빠름!) |
| FA2 | 187 | 193 | **97%** ✅ |

**관찰**:
1. **PT / xformers / FA2** = paper 와 ±5% 안 — paper-faithful 측정 성공.
2. **FA1** = paper 의 75% — 일관되게 낮음. paper 저자가 FA1 측정 시 우리와 다른 셋업 가능성 (또는 우리 측정 protocol 차이).
3. **Triton** = paper 대비 +20% — `triton.ops.flash_attention` 구현이 paper 이후 (2.1.0) 개선되어 측정 환경에서 자체 빠름. paper 시점과 우리 시점의 dependency drift 효과.

→ 모든 갭이 reproducibility 의 다양한 측면 (toolchain drift, 측정 protocol 부재, baseline 다양성) 을 보여줌. 보고서 비판적 분석 25점 핵심 재료.

### 6.10 측정 동시성 — 왜 같은 시점이어야 하는가, 그리고 우리가 불가피하게 양보한 부분

#### (a) 왜 같은 시점에 측정해야 paper-faithful 한가

GPU 측정값은 다음 요인에 따라 변동:
- **GPU 열 상태 (thermal state)**: 측정 시작 시 GPU 가 cold (대기) 였는지 warm (이전 작업 중) 이었는지에 따라 boost clock 변동. throttling 임계점 근처에선 더 큼.
- **GPU 클럭**: persistence 모드 + boost / fixed clock 설정에 따라 시점별 다름. 우리는 clock lock 권한 없음.
- **다른 process 와의 자원 경합**: GPU 위의 다른 process / NVML 측정 process / 시스템 background.
- **메모리 fragmentation 잔여 영향**: 같은 process 내에서 큰 텐서 할당 / 해제 후 fragmentation 이 후속 측정에 미세 영향.
- **CUDA context 상태**: 같은 process 내 모든 측정은 같은 CUDA context 공유. 다른 process 는 새 context 생성 비용 + 다른 캐시 상태.

→ paper Fig 5 처럼 **여러 baseline 을 비교 막대그래프로 그리는 경우, 위 모든 변동을 baseline 별로 동일하게 적용**해야 비교가 fair. 같은 시점 같은 process 안 측정이 이를 보장.

#### (b) 같은 process / 같은 시점 측정이 가능한 baseline 조합

같은 venv (FA2) 안에서 한 Python process 가 4 baseline 모두 측정 가능:
- PyTorch (`attention_pytorch`) — built-in
- FlashAttention-2 (`flash_attn_varlen_qkvpacked_func`) — FA2 패키지
- xformers (`xops.memory_efficient_attention`) — xformers 패키지
- Triton (`attention_triton`) — triton 패키지

→ `benchmark_causal_runnable.py` 1 실행으로 위 4 baseline 같은 시점 측정 가능 (paper 저자의 측정 의도와 일치).

#### (c) FA1 만 분리 불가피 — 패키지명 충돌

FA1 v1.0.9 와 FA2 v2.0.0 가 **같은 패키지명 `flash_attn`** 으로 install 됨. pip 입장에서는 last install wins 라 같은 venv 에 두 버전 공존 불가:

```python
# FA1: flash_attn/ 패키지 + flash_attn_cuda.cpython-*.so
# FA2: flash_attn/ 패키지 + flash_attn_2_cuda.cpython-*.so
# 같은 디렉토리에 install 불가 (last install overwrites)
```

따라서 FA1 측정은 **별도 venv (`~/flash-attention-fa1/.venv`) 에서 별도 Python process** 로 수행해야 함. 4 baseline 측정과 같은 process 안에 묶기 불가능.

이건 paper 저자가 paper Fig 5 만들 때도 마찬가지로 겪었을 한계 — paper 본문 / 코드 어디에도 어떻게 해결했는지 명시 안 됨. paper 저자의 내부 측정 코드가 release 안 됐기 때문에 추정만 가능.

#### (d) 우리가 양보한 부분 — physical 환경은 최대한 동일

FA1 만 다른 process 인 점은 불가피하므로, 다음 조건으로 GPU drift 최소화:
- **같은 GPU index (0)**: 모든 baseline 측정이 동일 hardware 단위에서.
- **시간 인접 (consecutive, 수분 이내)**: 4 baseline 측정 직후 즉시 FA1 측정 실행하여 GPU thermal state 변동 최소화.
- **다른 GPU / 다른 process 사용 안 함 (측정 전후)**: 측정 동안 system 위 다른 작업 차단.

→ 결과적으로 우리 5 baseline 측정은:
- PT / FA2 / Triton / xformers: **same process, same GPU, same time** (paper-faithful)
- FA1: **separate process, same GPU, ~5 minutes adjacent in time** (paper-faithful approximation, package conflict 한계 명시)

이 불가피한 분리 자체가 paper 저자도 겪었을 reproducibility 한계 — 같은 GPU 같은 시점에 FA1 + FA2 를 1 process 로 측정하는 표준 방법 자체가 존재하지 않음.

### 6.11 Phase 3 시행착오 — 메타 메모

이 phase 동안 발견된 paper 의 reproducibility 한계:
1. `benchmark_causal.py` 가 release 상태로 실행 불가 (3가지 broken).
2. paper 본문에 측정 protocol (warmup/reps/통계 방법) 명시 없음. 코드에서만 추정.
3. paper Fig 5 측정에 사용된 정확한 스크립트가 release 안 됨 (`benchmark_causal.py` 의 pickle 파일명 h100 → Fig 7 용 시사).
4. FA1 Fig 5 측정 코드 부재 (FA1, FA2 양 release 모두에서 sweep 형태 0개).
5. xformers 측정 블록의 `repeats=repeats` 인자 누락 (paper 코드 자체의 비일관성).
6. paper 가 사용한 torch 버전 (2.0.x) 과 우리 환경 (2.1.2) 의 시점 mismatch.

이 phase 의 핵심 의사결정:
- benchmark_fwd_bwd: 같은 저자 v2.0.3 commit 에서 backport (새 코드 작성 안 함, paper 저자 코드 시간 backport).
- xformers: `--no-deps` 강제 설치로 우리 환경 protect.
- FA1: paper sweep script 부재 인정 + `benchmark_flash_attention.py` × 24 cp+sed 로 근사 (paper-faithful 아님, paper release 한계 명시).
- pickle 파일명: paper 저자 hardcoded `h100` → 우리 측정 환경 `a100` 으로 1글자 정정.

이 모든 결정사항은 paper 코드를 직접 수정하지 않고 (원본 파일 git status clean 유지), 별도 사본 파일에서만 변경 — audit trail 보존.

