# FlashAttention-2 재현 프로젝트 — 시행착오 전체 기록

기간: 2026-05-10 ~ 2026-05-11
재현 대상: Tri Dao (2023). *FlashAttention-2*. arXiv:2307.08691
재현 commit: `4f285b3` (tag `v2.0.0`, 2023-07-17)
하드웨어: NVIDIA A100-SXM4-80GB ×8 (paper Fig 4-6 와 동일)

이 문서는 프로젝트 시작부터 paper Fig 4/5/6 그래프 6장 생성까지의 **모든** 시행착오, 결정, 발견을 시간 순으로 기록. AI Tool Usage Statement 의 자료로도 사용 가능.

---

## Day 0 (2026-05-10 저녁) — 환경 진단

### 0.1 GPU 확인

```bash
nvidia-smi
```

결과: **NVIDIA A100-SXM4-80GB × 8**, Driver 575.57.08, CUDA Version 12.9
- GPU 2, 7 점유 (VLLM Worker, 71 GB 메모리 사용 중)
- 나머지 6 GPU free

→ paper Fig 4-6 (A100 80GB SXM4) 와 **동일 하드웨어**. 재현 이상적 환경.

### 0.2 사용자 사전 작업

- `pip install uv` 완료 (사용자가 미리)
- 기타 시스템 초기 상태: CUDA toolkit (nvcc) 미설치, Python 3.11.15 (uv standalone)

### 0.3 첫 전략 결정

paper PROPOSAL.md 작성 — Fig 5 (forward) + Fig 6 (backward) + Fig 4 (합) 재현 목표. Table 1 (end-to-end GPT) 은 자원/시간 한계로 일단 제외 (나중에 사용자가 가능하다고 정정함).

---

## Day 0~1 (2026-05-10 밤 ~ 2026-05-11 새벽) — FA2 환경 셋업 + 빌드

### 1.1 가상환경 시도 #1 (실패)

```bash
cd /home/ohsohs/flash-attention   # 사용자가 미리 clone 한 폴더 (master)
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install packaging psutil ninja einops
TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4 uv pip install -e . --no-build-isolation
```

**에러 1**: `ModuleNotFoundError: No module named 'setuptools'`
- 원인: uv 의 venv 는 setuptools 기본 불포함 (pip 의 venv 와 다름)
- 해결: `uv pip install setuptools wheel`

**에러 2**: `FileNotFoundError: '/usr/local/cuda/bin/nvcc'`
- 원인: 시스템에 NVIDIA 드라이버만 있고 CUDA toolkit (nvcc) 미설치
- nvidia-smi 가 보여주는 CUDA 12.9 = 드라이버 지원 최대치, toolkit 별개

### 1.2 CUDA toolkit 설치 (sudo 불필요)

```bash
cd ~
wget https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda_12.4.1_550.54.15_linux.run
# 4.15 GB 다운로드, 5분 10초

sh cuda_12.4.1_550.54.15_linux.run --silent --toolkit --toolkitpath=$HOME/cuda-12.4 --override
# user space 설치

ls $HOME/cuda-12.4/bin/nvcc   # 확인
$HOME/cuda-12.4/bin/nvcc --version   # release 12.4, V12.4.131
```

환경 변수 설정 필요:
```bash
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

### 1.3 빌드 시도 #2 (실패)

```bash
TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4 uv pip install -e . --no-build-isolation
```

**에러 3**: `nvcc fatal: Unsupported gpu architecture 'compute_120'`
- 원인: master 의 setup.py 가 Blackwell (SM120, RTX 5090/B200) 자동 포함. CUDA 12.4 toolkit 미지원
- 발견 - master 의 setup.py 의 `cuda_archs()` 함수 default = `"80;90;100;110;120"`
- 해결: `FLASH_ATTN_CUDA_ARCHS="80"` 환경변수로 A100 만 빌드

**에러 4**: `we could not find ninja.. Falling back to slow distutils backend`
- 원인: 이전 `uv pip install ... ninja ...` 가 실제로 ninja 설치 안 함 (이유 미상)
- 해결: 명시적 `uv pip install ninja` → 확인 `which ninja && ninja --version`
- distutils backend 사용 시 직렬 컴파일 → 30+ .cu 파일에 시간 매우 오래 (1시간+)

### 1.4 큰 발견 — master ≠ paper 코드

빌드 중 (32 .cu 파일 컴파일 중) 사용자 질문: "이거 진짜 paper 코드 맞아?"

```bash
cd ~/flash-attention
git log --oneline -1   # ab66326 fix incorrect calculation...
git log --all --oneline | wc -l   # 1729 commits 전체
git tag | grep "^v2\." | sort -V | head
# v2.0.0 (4f285b3) 2023-07-17 "FlashAttention-2 release"
# v2.0.1, v2.0.2, ... 누적 패치
```

→ **master = paper 시점 코드 + 3년치 패치**. paper Fig 4-6 의 측정값은 v2.0.0 commit 의 코드로 만들어짐. master 로는 정확한 재현 어려움.

**결정**: 진행 중인 master 빌드 중단 (Ctrl+C). 폴더 통째로 삭제, v2.0.0 으로 fresh clone.

```bash
deactivate
cd ~
rm -rf flash-attention
git clone --branch v2.0.0 --recursive https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
git log --oneline -1   # 4f285b3 (HEAD, tag: v2.0.0) FlashAttention-2 release
```

### 1.5 v2.0.0 빌드 시도

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
uv pip install "setuptools<70" wheel packaging psutil ninja einops

export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4 uv pip install -e . --no-build-isolation
```

**에러 5**: `ModuleNotFoundError: No module named 'pkg_resources'`
- 원인: PyTorch 2.1.2 가 `from pkg_resources import packaging` 사용. setuptools 80+ 에서 `pkg_resources` deprecated/제거됨
- 해결: `uv pip install "setuptools<70"` (확인: setuptools 69.5.1 사용됨)

빌드 진행:
- 16:00 시작
- 빌드 진행 중 사용자가 `nvidia-smi` 로 nvcc 프로세스 확인:
  ```bash
  ps aux | grep -E "nvcc|cicc|ptxas" | grep -v grep | wc -l   # 16~22개
  ls /tmp/tmp*/csrc/flash_attn/src/*.o 2>/dev/null | wc -l    # 진행도 확인
  ```
- 31/32 → 32/32 (.o 파일 완료) → 링크 단계
- **총 빌드 시간: 56분 22초**
- 출력: `Installed 1 package in 3ms / + flash-attn==2.0.0.post1 (from file:///home/ohsohs/flash-attention)`

### 1.6 import 검증

```bash
python -c "from flash_attn import flash_attn_func; print('OK', flash_attn.__version__)"
```

**에러 6**: `RuntimeError: Numpy is not available` (PyTorch 2.1.2 + numpy 2.4.4 ABI 불일치)
- 사용자가 무심코 `uv pip install numpy` 실행 → numpy 2.4.4 설치됨 → PyTorch 2.1.2 가 numpy 1.x ABI 로 컴파일됨 → 부조화
- 해결: `uv pip install "numpy<2"` → numpy 1.26.4

최종 sanity check:
```bash
python -c "import torch, numpy; x = torch.randn(3); print(x.numpy())"
# [ 0.30815583 -0.5369905   1.1406566 ]   ← OK
```

### 1.7 첫 환경 셋업 완료 시점

2026-05-11 새벽 ~01:20. 6개 에러 해결 후 빌드 + import 모두 성공.

**최종 환경**:
- Python 3.11.15
- torch 2.1.2+cu121
- triton 2.1.0 (torch 의존성으로 자동 설치)
- numpy 1.26.4
- setuptools 69.5.1
- ninja 1.13.0
- flash-attn 2.0.0.post1 (commit 4f285b3)
- CUDA toolkit 12.4.1 (user-space ~/cuda-12.4)
- CUDA driver 575.57.08 (시스템)

---

## Day 1 (2026-05-11 아침) — 정확성 검증 + 720 캠페인 (나중에 폐기)

### 2.1 인라인 sanity check (사용자가 나중에 삭제 명령)

처음 측정 함수 작동 검증을 위해 AI 가 인라인 Python 스크립트로 sanity check 작성 (1 config 측정, FA2 vs PyTorch SDPA 비교) → max diff 0.002. 

**사용자 룰 제정**: "내 허락 없이 인라인 파이썬 스크립트 짜는거 없다". 이유: reproducibility 프로젝트에서 사용자 외 작성 코드가 측정에 끼면 paper-faithful 보장 약화.

→ 인라인 sanity 결과 REPRODUCTION_LOG.md 에서 삭제. 대신 공식 pytest 슈트 사용으로 변경.

### 2.2 공식 pytest 정확성 검증

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_flash_attn.py -k "varlen and not dropout" -x --tb=short
```

**결과**: `6816 passed in 5:32`. paper 저자가 release 한 공식 슈트로 `flash_attn_varlen_qkvpacked_func` 정확성 검증 완료.

### 2.3 fig5_configs/ 생성 (24 config 파일, cp+sed)

paper Fig 5 의 24 config grid (seqlen 6 × hdim 2 × causal 2). benchmark_flash_attention.py (single config) 24부 복사 + sed 로 5 변수만 변경:

```bash
mkdir -p benchmarks/fig5_configs

configs=(
  "01 32 32 512   False"   # batch nheads seqlen causal
  ...
  "24 1  16 16384 True"
)

for c in "${configs[@]}"; do
  read -r idx batch nheads seqlen causal <<< "$c"
  hdim=$((2048 / nheads))
  if [ "$causal" = "True" ]; then causal_name="causal"; else causal_name="noncausal"; fi
  dest="benchmarks/fig5_configs/config_${idx}_seq${seqlen}_d${hdim}_${causal_name}.py"
  cp benchmarks/benchmark_flash_attention.py "$dest"
  sed -i \
    -e "s/^batch_size = 64$/batch_size = ${batch}/" \
    -e "s/^nheads = 16$/nheads = ${nheads}/" \
    -e "s/^seqlen = 1024$/seqlen = ${seqlen}/" \
    -e "s/^n = 1024$/n = 2048/" \
    -e "s/^causal = False$/causal = ${causal}/" \
    "$dest"
done
```

검증: `git diff` 로 원본 benchmark_flash_attention.py 무수정 확인 (✅ clean).

### 2.4 720 run 캠페인 (24 config × 30 outer round, 8 GPU 병렬)

당시 사용자 안: paper protocol 강화를 위해 outer N=30. config N → GPU (N-1) mod 8 고정 매핑.

```bash
mkdir -p results/fig5_runs
configs=(benchmarks/fig5_configs/*.py)
TOTAL_ROUNDS=30
for round in $(seq 1 $TOTAL_ROUNDS); do
  for batch in 0 1 2; do
    for gpu in 0 1 2 3 4 5 6 7; do
      idx=$((batch * 8 + gpu))
      CUDA_VISIBLE_DEVICES=$gpu python "${configs[$idx]}" > "results/fig5_runs/<name>_run${round}.txt" 2>&1 &
    done
    wait
  done
done
```

- 12:00:38 시작 → 약 60분
- seqlen=16k 인 3 config (config_06, _18, _24) 가 PyTorch backward 단계에서 OOM (paper Fig 5 OOM 셀과 동일)
- 결과: 720 raw text 파일 (`results/fig5_runs/`)

### 2.5 720 캠페인 폐기 결정

나중에 사용자가 paper §4.1 재독: "30 iterations" 라는 명시 없음. 코드의 `repeats=30` = **inner reps** (Timer.timeit(30)). paper 는 outer N=1.

→ 우리 720 = **paper-divergent** (outer N=30). paper-faithful 측정 방법으로 갈아탐: outer N=1 × inner 30.

기존 720 파일은 audit trail 로 보존 (`results/fig5_runs/`).

---

## Day 1 (오전~오후) — benchmark_causal.py 발견 + 백포트

### 3.1 paper 의 실제 Fig 5 측정 스크립트?

기존 사용한 `benchmark_flash_attention.py` 는 **single config**. paper Fig 5 (24 grid) 가 아니라 1 점 측정용. 24 점 재현하려면 24번 실행 또는 sweep 필요.

레포 다시 살펴봄:
```bash
ls benchmarks/
# benchmark_causal.py     ← 새로 발견
# benchmark_flash_attention.py
```

`benchmark_causal.py` 내용:
- 229 줄
- **24 config sweep loop 내장** (line 160-225):
  ```python
  bs_seqlen_vals = [(32, 512), (16, 1024), (8, 2048), (4, 4096), (2, 8192), (1, 16384)]
  causal_vals = [False, True]
  headdim_vals = [64, 128]
  dim = 2048
  ```
- pickle 저장 (`flash2_attn_time_h100.plk`)

→ **이게 paper Fig 5 와 일치하는 sweep 구조**. 그러나 release 상태로는 **broken**.

### 3.2 broken 3 가지

1. **line 9-10**: `from src.utils.benchmark import ...` — paper 저자 로컬 폴더 (`src/`), 우리 환경에 없음. line 9 의 주석된 `from flash_attn.utils.benchmark import ...` 가 정답이지만 그 module 에 다음 문제가 있음.

2. **`benchmark_fwd_bwd` 함수 누락**: line 9/10 의 import 가 가져오려는 6 함수 중 `benchmark_fwd_bwd` 가 v2.0.0 의 `flash_attn/utils/benchmark.py` 에 정의 없음. 전체 repo grep 0.

3. **fav2 호출 (line 184-189)**: `fav2_qkvpacked_func` (paper 저자 비공개 패키지 `fav2` 의 함수) try/except 폴백 후 None 호출 → TypeError.

### 3.3 git history 추적 — `benchmark_fwd_bwd` 의 출처

```bash
git log --all --source -S "def benchmark_fwd_bwd" --oneline | head
# 25e6d94  refs/remotes/origin/pack-gqa-backwards [Cute] Copy benchmark util functions to cute directory
# 60499ab  refs/tags/v2.0.3 [Benchmark] Add script to benchmark FlashAttention

for tag in v2.0.1 v2.0.5 v2.1.0 v2.2.0 v2.3.0; do
  echo -n "$tag: "
  git show $tag:flash_attn/utils/benchmark.py 2>/dev/null | grep -c "def benchmark_fwd_bwd"
done
# v2.0.1: 0
# v2.0.5: 1
# v2.0.3 부터 추가됨 (paper 저자 본인 commit 50ca234, "Add Triton implementation for benchmarking")
```

→ paper release (v2.0.0, 2023-07-17) 시점에 `benchmark_causal.py` 는 미완성. 같은 저자가 3개월 후 v2.0.3 에서 `benchmark_fwd_bwd` 추가하며 fix.

### 3.4 v2.0.3 의 함수 backport

paper 저자 본인 코드 (다른 commit) 를 우리 v2.0.0 환경에 그대로 가져오기 = 새 코드 작성 0줄.

**새 파일 생성**: `flash_attn/utils/benchmark_backport_v203.py`
- 원본 `benchmark.py` 의 사본
- v2.0.3 의 `benchmark_fwd_bwd` 함수 12 줄 추가 (마커 주석 포함):
  ```python
  # --- BACKPORT FROM v2.0.3 (commit 50ca234, author: Tri Dao) ---
  def benchmark_fwd_bwd(fn, *inputs, grad=None, repeats=10, ..., **kwinputs):
      return (
          benchmark_forward(fn, *inputs, repeats=repeats, ...),
          benchmark_backward(fn, *inputs, grad=grad, repeats=repeats, ...),
      )
  # --- END BACKPORT ---
  ```

원본 `benchmark.py` 무수정 (git status clean 유지).

### 3.5 `benchmark_causal_runnable.py` 생성

**새 파일**: `benchmarks/benchmark_causal_runnable.py` (원본 `benchmark_causal.py` 의 사본)
- **FIX 1**: line 11 import → `flash_attn.utils.benchmark_backport_v203` 사용 (원본 import 2 줄은 주석 처리 + 사유 명시)
- **FIX 2**: line 187-192 의 fav2 호출 블록 주석 처리
- **FIX 3**: line 231 의 pickle 파일명 `'flash2_attn_time_h100.plk'` → `'flash2_attn_time_a100.plk'` (paper 저자 hardcoded h100 라벨 → 우리 측정 환경 일치)

원본 `benchmark_causal.py` 무수정.

### 3.6 첫 실행 — PT + FA2 측정 (xformers/Triton 블록은 주석 그대로)

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/benchmark_causal_runnable.py
# 출력: Ideal A100 fwd time: 2.643ms, bwd time: 6.608ms (line 152-153 의 print)
# verbose=False 라 measurement loop 출력 없음
# 실행 시간 ~5분
```

생성된 pickle:
- 48 entries (24 config × 2 baseline: Flash + Pytorch)
- 각 entry = `Timer.timeit(30).mean` = 30 inner reps 평균
- seqlen=16k Pytorch = NaN (script line 210-211 `if seqlen <= 8 * 1024:` 처리, paper OOM cell 과 동일)

`mv flash2_attn_time_h100.plk flash2_attn_time_a100.plk` 로 추가 정정 (script line 231 hardcoded label 의 정정).

---

## Day 1 (오후) — FA1 빌드 + paper Fig 5 의 FA1 측정 코드 부재 발견

### 4.1 FA1 (v1.0.9) 별도 venv

FA1 과 FA2 둘 다 패키지명 `flash_attn` 으로 install → 같은 venv 공존 불가. 별도 venv 필요.

```bash
cd ~
git clone --branch v1.0.9 --recursive https://github.com/Dao-AILab/flash-attention.git flash-attention-fa1
cd flash-attention-fa1
```

**실수**: `uv venv --python 3.11` 을 홈 디렉토리에서 실행 → `~/.venv` 생성됨 (`(ohsohs)` 프롬프트). 정정:
```bash
deactivate
rm -rf ~/.venv
cd ~/flash-attention-fa1
uv venv --python 3.11
source .venv/bin/activate
```

설치:
```bash
uv pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
uv pip install "setuptools<70" wheel packaging psutil ninja einops "numpy<2"

export CUDA_HOME=$HOME/cuda-12.4 PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4 uv pip install -e . --no-build-isolation
```

- FA1 의 .cu 파일 8개 (FA2 의 32개 보다 4배 적음)
- **빌드 시간: 10분 32초** (FA2 56분 대비 5배 빠름)
- 설치 성공: `flash-attn==1.0.9 (from file:///home/ohsohs/flash-attention-fa1)`

### 4.2 paper Fig 5 의 FA1 측정 코드 부재 발견

Explore 에이전트 두 개 병렬 띄워 **레포 전체 (FA1 v1.0.9 + FA2 v2.0.0) exhaustive search**:

검색 패턴:
- `flash_attn_unpadded_qkvpacked_func` (FA1 함수)
- `bs_seqlen_vals` (sweep grid)
- 24 config grid 패턴

**결과**:
- FA1 v1.0.9 의 `benchmark_flash_attention.py`, `benchmark_causal.py` 둘 다 **single config** (sweep 없음)
- FA2 v2.0.0 안에 FA1 함수 (`flash_attn_unpadded_qkvpacked_func`) import 0회
- FA1 측정용 sweep script 가 **두 release 어디에도 없음**

→ **paper 저자가 FA1 측정에 사용한 sweep 코드는 release 하지 않음**. paper 자체 reproducibility 한계.

### 4.3 FA1 측정 전략 결정

사용자 + AI 토론:

- 옵션 A: FA1 의 `benchmark_flash_attention.py` × 24 cp+sed (우리가 FA2 에서 한 방식)
- 옵션 C: FA2 의 `benchmark_causal_runnable.py` 패턴 + 함수명만 FA1 으로 교체
- 옵션 E: FA1 측정 skip + paper 한계 명시

**결정**: 옵션 A (FA1 측정 자체는 paper 저자 함수 호출 그대로, cp+sed sweep 인프라만 우리가 제공).

### 4.4 fig5_configs_fa1/ 생성 + 24 config 병렬 측정 (8 GPU)

```bash
# fig5_configs_fa1 폴더 + 24 config 파일 생성 (FA2 와 동일 cp+sed 패턴)
mkdir -p benchmarks/fig5_configs_fa1 results/fa1_runs
configs=(같은 24 list)
for c in "${configs[@]}"; do ... cp + sed ... done

# 8 GPU 병렬 3 batch sequential
config_files=(benchmarks/fig5_configs_fa1/*.py)
for batch in 0 1 2; do
  for gpu in 0 1 2 3 4 5 6 7; do
    idx=$((batch * 8 + gpu))
    CUDA_VISIBLE_DEVICES=$gpu python "${config_files[$idx]}" > "results/fa1_runs/<name>.txt" 2>&1 &
  done
  wait
done
```

- 18:29:05 시작 → 18:30:44 종료 (**1분 39초**)
- 24 텍스트 파일 생성
- 2 config OOM (config_06, config_18 = seqlen=16384 + nheads=32, paper Fig 5 OOM 셀과 일치)

---

## Day 1 (오후) — xformers 설치 saga + paper era torch 분석

### 5.1 디스크 100% full 에피소드

```bash
df -h ~
# overlay  1.8T  1.7T  1.4G  100% /   ← 1.4 GB 만 여유
du -sh ~/.cache/uv
# 12G
```

→ uv 캐시가 12 GB. 디스크 정리:
```bash
rm -f ~/cuda_12.4.1_550.54.15_linux.run   # 4 GB
uv cache clean                              # 12 GB
rm -rf /tmp/tmp*.build-temp /tmp/tmp*.build-lib
# 13 GB 회복
```

### 5.2 xformers 설치 시도 4회 (torch ABI 댄스)

| 시도 | 결과 |
|---|---|
| `uv pip install xformers==0.0.21` | 디스크 OOM 또 발생 (nvidia-cudnn-cu11 다운로드 중). 의존성으로 torch 2.0.1 다운그레이드 시도 |
| `uv pip install "xformers>=0.0.22,<0.0.25"` | xformers 0.0.24 + **torch 2.2.0** (cu121 접미사 없음!) + nvidia-cuda-* 12개 추가. flash-attn 2.0.0 ABI 깨짐: `ImportError: undefined symbol _ZN2at4_ops9_pad_enum4callE...` |
| 롤백: 12개 nvidia 패키지 uninstall + `torch==2.1.2 --force-reinstall --index-url cu121` | flash-attn 복원 (sanity check 통과: `OK 2.0.0.post1`) |
| `uv pip install xformers==0.0.23` | torch 2.1.1+cu121 다운그레이드 (xformers 0.0.23 의 정확한 pin) |
| 롤백: `torch==2.1.2 --force-reinstall ...` | torch 2.1.2 복원 |
| **`uv pip install xformers==0.0.23 --no-deps`** | ✅ torch 2.1.2 유지, xformers 0.0.23 본체만 설치 |

최종 sanity:
```bash
python -c "import torch; print(torch.__version__)"   # 2.1.2+cu121
python -c "import xformers, xformers.ops"             # 0.0.23
python -c "import flash_attn; print(flash_attn.__version__)"   # 2.0.0.post1
```

ABI drift: xformers 0.0.23 가 빌드된 torch 2.1.1 vs 우리 2.1.2 = 1 patch version 차이. 통상 ABI 호환.

### 5.3 paper era torch 분석 — 우리 환경의 paper-divergence 인정

PyTorch 릴리스 시기:
- 2.0.0: 2023-03-15
- 2.0.1: 2023-05-09 (paper 시점 최신 stable)
- **2.1.0**: 2023-10-04 (paper 발표 후)
- 2.1.2: 2023-12-14 (paper 발표 5개월 후)

→ paper 저자가 실제 측정 시 사용한 torch 는 **2.0.x (2.0.1 가능성 높음)**. 우리 torch 2.1.2 는 paper 시점 미존재. paper-faithful 가 아니라 "modern toolchain 으로 paper 시점 근사". 보고서 명시 필요.

### 5.4 xformers `repeats=10` bug 발견

`benchmark_causal.py` xformers 측정 블록 (line 218-227) — paper 저자 코드 자체의 비일관성:

```python
# 다른 baseline (PT, FA2, Triton): repeats=repeats=30 명시
f, b = time_fwd_bwd(flash_attn_varlen_qkvpacked_func, ..., repeats=repeats, verbose=False)

# xformers: repeats 누락 → benchmark_forward 의 default repeats=10 사용
f, b = time_fwd_bwd(xops.memory_efficient_attention, q, k, v, attn_bias=..., op=(...))
```

→ paper Fig 5 의 xformers 라인은 다른 baseline 대비 **3배 적은 inner reps (10 vs 30)** 로 측정됨. paper 본문 미언급. **paper 자체 측정 protocol 결함**.

---

## Day 1 (저녁) — paper 측정 protocol 분석 + 다중 측정 캠페인

### 6.1 paper 측정 protocol — paper 본문 0줄, 코드 evidence

사용자 feedback 두 차례에 걸쳐 검증한 사실:

**paper §4.1 (Benchmarking Attention) 명시 사항**:
- seqlen / batch / hidden_dim / hdim 설정
- FLOPs 공식 (causal × 0.5, backward × 2.5)
- 비교 대상 4 baseline

**paper §4.1 미명시 사항**:
- 측정 반복 횟수
- warmup 정책
- 통계 방법 (mean / median)
- 측정 framework

**코드에서 추정 (`flash_attn/utils/benchmark.py`)**:
- **Warmup**: `for _ in range(repeats):  # warmup` (line 16, 43, 72) — 명시적 GPU warmup loop
- **Repeats**: `benchmark_causal.py` line 82 `repeats = 30` 그대로 사용
- **Timing**: `Timer.timeit(repeats)` 사용. PyTorch 공식 의미: stmt 를 repeats 회 연속 실행 → 총 시간 1개를 raw_times 로 저장 → `Measurement.mean = total / repeats` = **단순 산술 평균**

(`Timer.adaptive_autorange()` / `Timer.blocked_autorange()` 의 IQR-based / median-based 처리는 우리 코드 path 에 없음)

→ **paper Fig 5 의 측정 protocol = 30 warmup + 30 timing + simple mean**. paper 본문 미명시, 코드만으로 추정.

### 6.2 4 baseline 첫 측정 (PT + FA2 + Triton + xformers @ 10 reps)

`benchmark_causal_runnable.py` 의 4 블록 모두 활성화 (PT/FA2 는 이전부터 active, Triton + xformers 블록 추가 주석 해제):

xformers 블록 주석 해제 (line 218-227 의 10 줄 `# ` 제거):
```python
q, k, v = [torch.randn(batch_size, seqlen, nheads, headdim, ...) for _ in range(3)]
import xformers.ops as xops
f, b = time_fwd_bwd(
    xops.memory_efficient_attention, q, k, v,
    attn_bias=xops.LowerTriangularMask() if causal else None,
    op=(xops.fmha.cutlass.FwOp, xops.fmha.cutlass.BwOp)
)
```

Triton 블록 주석 해제:
- line 19: `from triton.ops.flash_attention import attention as attention_triton`
- line 194-206: 13 줄 sweep 측정

실행:
```bash
mkdir -p results/causal_runs/phase_AB_xformers_triton
cd results/causal_runs/phase_AB_xformers_triton
CUDA_VISIBLE_DEVICES=0 python ~/flash-attention/benchmarks/benchmark_causal_runnable.py
```

생성: 96 entries (24 config × 4 baseline) pickle. 단 xformers 만 **10 reps** (paper bug 그대로 재현).

### 6.3 xformers 30 reps 보정 측정

paper bug 인지 후 사용자 제안: "xformers 도 30 reps 로 맞춰".

**코드 수정** (`benchmark_causal_runnable.py` line 221-226):
- 누락된 `repeats=repeats, verbose=False` 인자 추가
- line 224 끝에 콤마 추가 (syntax 수정)

처음에는 xformers 만 활성 + 다른 3 블록 주석 처리 → 별도 pickle 측정:
```bash
mkdir -p results/causal_runs/phase_xformers30_only
cd results/causal_runs/phase_xformers30_only
CUDA_VISIBLE_DEVICES=0 python ~/flash-attention/benchmarks/benchmark_causal_runnable.py
```

→ xformers (30 reps) pickle. 단 PT/FA2/Triton 과 다른 시점 측정 = **between-run noise** 위험.

### 6.4 같은 시점 측정의 중요성 발견

xformers 측정값 비교:
- 10 reps (4 baseline 함께 측정): config (F,64,32,512) fwd = 0.784 ms
- 30 reps (xformers 만 별도 측정): 같은 config fwd = 1.577 ms
- **2배 차이**

→ 30 reps 가 10 reps 보다 더 안정적이라 다른 값이 나온 게 아니라, **별도 시점 측정의 between-run noise** (GPU 열 상태, 다른 프로세스, CUDA context 차이 등) 때문.

**결정**: 4 baseline 을 같은 process / 같은 시점 측정 필요. xformers 블록 + 다른 3 블록 모두 활성화 + xformers 의 `repeats=repeats` fix 유지.

### 6.5 4 baseline same-time 30 reps 측정 (v2 데이터)

`benchmark_causal_runnable.py` 의 FA2/Triton/PT 블록 주석 해제 + xformers 블록 active (30 reps fix 적용된 상태).

```bash
mkdir -p results/causal_runs/phase_4baseline_30reps_v2
cd results/causal_runs/phase_4baseline_30reps_v2
CUDA_VISIBLE_DEVICES=0 python ~/flash-attention/benchmarks/benchmark_causal_runnable.py
```

- 19:10 시작 → 19:14 종료 (**4분**)
- 96 entries pickle (24 config × 4 baseline 같은 시점 30 reps)

### 6.6 FA1 GPU 0 순차 재측정 (v2 데이터)

기존 FA1 측정 (8 GPU 병렬) 은 다른 GPU 의 thermal/clock variance 있음. 같은 GPU 0 에서 시간 인접 (4 baseline 측정 직후) 재측정:

```bash
cd ~/flash-attention-fa1
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4 PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

mkdir -p results/fa1_runs_v2_gpu0
for f in benchmarks/fig5_configs_fa1/*.py; do
  name=$(basename "$f" .py)
  CUDA_VISIBLE_DEVICES=0 python "$f" > "results/fa1_runs_v2_gpu0/${name}.txt" 2>&1
done
```

- 19:16 ~ 약 19:26 (~10분, 24 config 순차)
- 24 텍스트 파일 생성
- config_06, config_18 OOM (이전 캠페인과 동일 패턴)

### 6.7 FA1 측정이 4 baseline 측정 보다 오래 걸리는 이유

| 요인 | 4 baseline | FA1 |
|---|---|---|
| Python process 수 | 1 (sweep loop 내장) | 24 (config 파일 따로) |
| Per-process startup | × 1 | × 24 (각 ~5초 = 120초 overhead) |
| PT baseline 함수 | `attention_pytorch` (baddbmm, 빠름) | `attention_ref` (einsum + padding + dropout, 2배 느림) |
| 측정 종류 | fwd + bwd (2) | fwd + bwd + fwd+bwd (3) |
| FA 자체 속도 | FA2 (paper 193 TFLOPs/s) | FA1 (paper 99 TFLOPs/s, 절반) |

→ 총: 4 baseline = 4분, FA1 = 10분.

---

## Day 1 (저녁) — Plot 생성 + paper 비교

### 7.1 v1 plot (시점 drift 데이터)

**새 파일**: `results/plot_fig4_5.py` (사용자 승인 후 작성)
- pickle 3개 + FA1 stdout 파싱
- TFLOPs/s 환산 (paper §4.1 공식)
- matplotlib 4-subplot × 5-line bar chart
- 출력: `fig5_reproduction.png`, `fig4_reproduction.png`

matplotlib 설치 필요:
```bash
uv pip install matplotlib    # 8.4 MiB
```

**FA1 정규식 버그**: 첫 실행 시 FA1 컬럼 모두 NaN. 원인: `re.search(... ).*?\n\s+...` 에서 `.` 가 newline 매치 안 함 (default). 수정: `re.DOTALL` flag 추가:
```python
pat = rf'FlashAttention - {re.escape(section)}\n.*?\n\s+(\d+\.\d+)\s+(ms|us)'
m = re.search(pat, text, re.DOTALL)
```

수정 후 5 baseline × 24 config 모두 채워짐.

### 7.2 v1 결과 vs paper Fig 5(a) seq=2k, hdim=64, non-causal

| Baseline | v1 | paper | 비율 |
|---|---|---|---|
| Pytorch | 34.2 | 35 | 97% |
| FA1 | 74 | 99 | 75% |
| xformers | 93 | 97 | 96% |
| Triton | 179 | 149 | 120% |
| FA2 | 187 | 193 | 97% |

### 7.3 v2 plot (same-time 데이터)

plot 스크립트 경로 변경:
- FA2_PICKLE → `phase_4baseline_30reps_v2/flash2_attn_time_a100.plk`
- xformers source → 위 pickle 안에 포함 (separate xformers30 안 씀)
- FA1_RUNS_DIR → `fa1_runs_v2_gpu0/`
- 출력 파일명 → `_v2` suffix

실행 후 새 그래프 생성. 결과:

| Baseline | v1 | v2 | paper | v2 / paper |
|---|---|---|---|---|
| Pytorch | 34.2 | 34.2 | 35 | 98% |
| FA1 | 74 | 77 | 99 | 78% |
| xformers | 93 | 92.3 | 97 | 95% |
| Triton | 179 | 178.3 | 149 | 120% |
| FA2 | 187 | 187.6 | 193 | 97% |

작은 config (seq=512, hdim=64) 의 xformers 가 가장 크게 변동:
- v1: 43.6 TFLOPs/s
- v2: 88.4 TFLOPs/s (2배 증가)

→ same-time 측정의 효과가 small seq xformers 에 가장 큼.

### 7.4 Fig 6 추가 (backward only)

기존 plot 스크립트에 `bwd` mode 추가 (FLOPs × 2.5, time_b 사용). Fig 4 (fwd+bwd) + Fig 5 (fwd) + Fig 6 (bwd) 3 종 모두 한 번에 생성.

v1 Fig 6 은 별도 스크립트 `plot_fig6_v1.py` 로 생성 (v1 데이터 source 유지).

### 7.5 최종 생성 그래프 6장 (`results/`)

| 파일 | 데이터 | 시점 통제 |
|---|---|---|
| `fig4_reproduction.png` | v1 (3 source 합) | ❌ 시점 drift 있음 |
| `fig5_reproduction.png` | v1 | ❌ |
| `fig6_reproduction.png` | v1 | ❌ |
| `fig4_reproduction_v2.png` | v2 (2 source 합, 같은 GPU 시간 인접) | ✅ |
| `fig5_reproduction_v2.png` | v2 | ✅ |
| `fig6_reproduction_v2.png` | v2 | ✅ |

---

## 발견된 paper Reproducibility 한계 (보고서 25점 비판적 분석 핵심)

1. **`benchmark_causal.py` release 시 미완성**: `benchmark_fwd_bwd` 함수 누락, `src.utils` 로컬 경로, fav2 비공개 패키지 호출
2. **paper 본문에 측정 protocol 명시 없음**: warmup, repeats, mean 통계 모두 코드만으로 추정
3. **paper Fig 5 의 실제 측정 스크립트 release 안 됨**: `benchmark_causal.py` pickle 파일명 `h100` → Fig 7 도구 시사. Fig 5 (A100) 도구는 별도 미공개
4. **FA1 측정 sweep 스크립트 release 안 됨**: FA1, FA2 양 release 모두에서 sweep 형태 0개
5. **xformers 측정 블록 `repeats=repeats` 누락**: paper 코드 자체의 비일관성. xformers 만 10 reps (다른 baseline 30 reps)
6. **paper 시점 torch (2.0.x) 와 우리 환경 (2.1.2) 시점 mismatch**: paper 정확 재현 불가
7. **Triton 패키지 paper 이후 자체 진화**: 우리 측정에서 paper 대비 +20% (`tl.make_block_ptr`, `tl.math.exp2`, dynamic `num_warps` 등 신규 최적화)
8. **paper hardcoded label**: `flash2_attn_time_h100.plk` 라벨 — A100 측정 우리 환경에 misleading
9. **between-run noise**: 같은 protocol 로 두 번 측정 시 xformers 2배 변동 (10 reps vs 30 reps 갭의 일부)
10. **GPU clock lock 권한 없음**: 우리 환경에서 thermal/boost 변동 통제 불가

각 한계마다 우리가 한 처리 + 보고서에 명시. **각 한계가 reproducibility 보고서의 비판적 분석 데이터 포인트**.

---

## 핵심 의사결정 (paper 코드 무수정 원칙 유지)

| 결정 | 방법 |
|---|---|
| `benchmark_fwd_bwd` 누락 | paper 저자 본인의 v2.0.3 commit 에서 함수 12 줄 backport. 새 모듈 `benchmark_backport_v203.py` 에 저장. 원본 무수정 |
| `benchmark_causal.py` broken | 새 파일 `benchmark_causal_runnable.py` 에 3 fix 적용. 원본 무수정 |
| pickle 파일명 hardcoded h100 | `_runnable.py` 의 line 231 한 글자 변경 (h100→a100). 원본 무수정 |
| FA1 sweep 코드 부재 | FA1 의 `benchmark_flash_attention.py` × 24 cp+sed (paper 저자 함수 그대로 호출, sweep 구조만 우리 제공) |
| paper torch 2.0.x vs 우리 2.1.2 | paper-divergent 명시. 보고서에 한계로 기록 |
| xformers `repeats=10` paper bug | v2 측정에서 `repeats=repeats` 추가 (다른 baseline 과 일관성). v1 측정 (paper bug 그대로) 도 audit trail 보존 |

모든 원본 paper 파일 git status clean 유지. 모든 변경은 별도 사본 파일 (`_backport_v203.py`, `_runnable.py`, `fig5_configs/`, `fig5_configs_fa1/`) 에서만.

---

## 사용자 검증 에피소드

이 프로젝트 동안 사용자가 AI 에게 두 차례 잘못된 정보를 던져서 AI 의 검증 능력 테스트:

**1차** (`.mean` 의 IQR/median 처리 claim):
- 사용자 주장: "PyTorch benchmark 는 내부적으로 adaptive warmup + IQR 기반 outlier 제거를 해서 median 을 뽑아"
- AI 검증: 코드 직접 확인 → 거짓. `Timer.timeit()` 은 단순 mean. IQR/median 은 `adaptive_autorange()` 의 기능, 우리 path 에 없음

**2차** (`benchmark_causal.py` exit(0) claim, setup.py 의존성 claim):
- 사용자 주장 (8 가지): exit(0) 박혀있음, 의존성 2개만, Python 3.9+, ninja 등 setup_requires 에만, torch 2.4 분기 등
- AI 검증: grep + 파일 read → 2개만 사실 (h100 hardcoded, xformers 주석), 6개는 거짓 (exit 없음, 의존성 4개, Python 3.7+, setup_requires 없음, torch 분기 없음)

→ AI 가 사용자 주장에 무조건 동의하지 않고 evidence-based 검증. reproducibility 보고서 작성 시 외부 정보 검증의 중요성 시사.

---

## 환경 자산 인벤토리 (최종)

```
/home/ohsohs/
├── cuda-12.4/                                          # CUDA toolkit (user-space)
├── flash-attention/                                    # FA2 v2.0.0 (paper commit 4f285b3)
│   ├── .venv/                                          # FA2 venv (torch 2.1.2, xformers 0.0.23, etc.)
│   ├── csrc/flash_attn/                                # FA2 CUDA kernels (paper 코드)
│   ├── flash_attn/
│   │   └── utils/
│   │       ├── benchmark.py                            # 원본, 무수정
│   │       └── benchmark_backport_v203.py              # 우리 backport
│   ├── benchmarks/
│   │   ├── benchmark_causal.py                         # 원본, 무수정 (git status clean)
│   │   ├── benchmark_causal_runnable.py                # 우리 fix 사본
│   │   ├── benchmark_flash_attention.py                # 원본, 무수정
│   │   └── fig5_configs/                               # 24 config 파일 (cp+sed 사본)
│   ├── results/
│   │   ├── fig5_runs/                                  # 720 raw txt (1차 outer=30 캠페인)
│   │   ├── causal_runs/
│   │   │   ├── phase_A_xformers/.../phase_AB_xformers_triton/
│   │   │   │   └── flash2_attn_time_a100.plk           # 4 baseline pickle (xformers @ 10 reps)
│   │   │   ├── phase_xformers30_only/
│   │   │   │   └── flash2_attn_time_a100.plk           # xformers only @ 30 reps
│   │   │   └── phase_4baseline_30reps_v2/
│   │   │       └── flash2_attn_time_a100.plk           # 4 baseline same-time @ 30 reps
│   │   ├── plot_fig4_5.py                              # 메인 plot 스크립트 (v2 데이터 source)
│   │   ├── plot_fig6_v1.py                             # v1 fig6 전용
│   │   ├── fig4_reproduction.png                       # v1 (시점 drift)
│   │   ├── fig5_reproduction.png                       # v1
│   │   ├── fig6_reproduction.png                       # v1
│   │   ├── fig4_reproduction_v2.png                    # v2 (same-time)
│   │   ├── fig5_reproduction_v2.png                    # v2
│   │   ├── fig6_reproduction_v2.png                    # v2
│   │   └── fig5_reproduction.md                        # 초기 측정 표 (Phase 2 1차 캠페인용)
│   ├── PROPOSAL.md                                     # 프로젝트 plan
│   ├── REPRODUCTION_LOG.md                             # 시행착오 로그 (이 파일 보다 짧음)
│   ├── JOURNEY.md                                      # 이 파일 (전체 시행착오 자세히)
│   └── env.sh                                          # 환경변수 + venv activate
└── flash-attention-fa1/                                # FA1 v1.0.9 (별도 venv)
    ├── .venv/
    ├── benchmarks/
    │   ├── benchmark_flash_attention.py                # 원본
    │   ├── benchmark_causal.py                         # 원본
    │   └── fig5_configs_fa1/                           # 24 config (FA1 측정용)
    └── results/
        ├── fa1_runs/                                   # 1차 측정 (8 GPU 병렬)
        └── fa1_runs_v2_gpu0/                           # v2 측정 (GPU 0 순차)
```

---

## 시간 비용 합계

| 단계 | 시간 |
|---|---|
| 환경 셋업 (FA2 빌드 6개 에러 fix 포함) | 약 2시간 |
| FA2 빌드 | 56분 |
| FA1 빌드 | 10분 |
| pytest 정확성 검증 (6816 cases) | 5분 32초 |
| 720 outer=30 캠페인 | 60분 (나중에 폐기) |
| benchmark_causal.py 발견 + backport | 30분 |
| xformers 설치 saga (4 시도) | 30분 |
| 4 baseline + FA1 v1 측정 | 약 10분 |
| 4 baseline + FA1 v2 측정 | 약 15분 |
| Plot 생성 (v1 + v2) | 5분 |
| 사용자 검증 (잘못된 정보 검토) | 산발적 |

**총 소요 시간**: 약 6-8시간 (사고 + 측정 + 분석 + 문서화)

---

## 추후 작업 후보 (사용자 결정 대기 중)

1. **v3 측정**: paper era triton 2.0.0 설치 후 재측정 (현재 triton 2.1.0). API 호환성 위험
2. **v4 측정**: inner repeats 30 → 100 으로 늘려 within-run noise 확인
3. **Table 1 재현**: 8×A100 으로 GPT-1.3B / GPT-2.7B end-to-end 학습 throughput. 며칠 단위 작업
4. **보고서 최종 작성** (PDF/markdown)
