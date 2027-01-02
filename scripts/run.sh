#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# juno — runtime launcher  (no Maven required)
# Uses pre-built shade jars from target/.  Build first with:
#   mvn clean package -DskipTests
#
# Requires: JDK 25+
# Runs on:  Linux · macOS · Windows (Git Bash / WSL)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Prefer the shaded runnable of the checkout's own version (juno-player-<version>-shaded.jar, the version read from
# pom.xml as run.bat reads it): after a version change target/ can still hold the previous version's jar, and that
# must not run. Otherwise any shaded jar, then the legacy juno-player.jar.
JUNO_VERSION="$(grep -m1 -oE '<version>[0-9][^<]*' "$DIR/pom.xml" 2>/dev/null | sed 's/<version>//')"
shopt -s nullglob
_JUNO_SHADED=( "$DIR/juno-player/target/"juno-player-*-shaded.jar )
shopt -u nullglob
if [[ -n "$JUNO_VERSION" && -f "$DIR/juno-player/target/juno-player-${JUNO_VERSION}-shaded.jar" ]]; then
  JUNO_PLAYER_JAR="$DIR/juno-player/target/juno-player-${JUNO_VERSION}-shaded.jar"
elif [[ ${#_JUNO_SHADED[@]} -gt 0 ]]; then
  JUNO_PLAYER_JAR="${_JUNO_SHADED[0]}"
else
  JUNO_PLAYER_JAR="$DIR/juno-player/target/juno-player.jar"
fi
unset _JUNO_SHADED
LIVE_JAR="$DIR/juno-master/target/juno-master.jar"
HEALTH_JAR="$DIR/health/target/juno-health.jar"

# The one JFR settings file every Juno recording is taken under, so two runs differ
# by the code under test and not by their instrumentation overhead. Override with
# JUNO_JFR_SETTINGS to point at a different file.
JUNO_JFR_SETTINGS="${JUNO_JFR_SETTINGS:-$DIR/metrics/src/main/resources/juno-metrics.jfc}"

# ── Colour helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; DIM='\033[2m'; NC='\033[0m'
info() { echo -e "${CYAN}▶ $*${NC}"; }
ok()   { echo -e "${GREEN}- $*${NC}"; }
warn() { echo -e "${YELLOW}- $*${NC}"; }
err()  { echo -e "${RED}- $*${NC}" >&2; exit 1; }

# ── Heap sizing ───────────────────────────────────────────────────────────────
# Juno reads GGUF weights into native memory that counts against the JVM's direct-memory limit, which
# defaults to -Xmx, so the whole model has to fit in
# -Xmx. A fixed default therefore caps the model size a command can open at all,
# and the failure is an OutOfMemoryError from whichever tensor happened to cross
# the limit rather than anything naming the heap. Size it from the file instead
# when the caller did not choose: file size x1.5 plus 2 GiB of headroom, clamped
# to 4g..48g. This is the formula the performance-comparison harness already
# uses, so an interactive run and a benchmark run of the same model get the same
# heap. Falls back to 4g when there is no local file to measure, which is the
# --hf case before the download resolves.
heap_for_model() {
  local path="${1:-}" bytes heap_g
  if [[ -z "$path" || ! -f "$path" ]]; then
    printf '4g'
    return
  fi
  bytes="$(stat -c%s "$path" 2>/dev/null || stat -f%z "$path" 2>/dev/null || echo 0)"
  if (( bytes <= 0 )); then
    printf '4g'
    return
  fi
  heap_g=$(( (bytes * 3 / 2 + 2 * 1024 * 1024 * 1024 + 1024 * 1024 * 1024 - 1) / (1024 * 1024 * 1024) ))
  (( heap_g < 4 )) && heap_g=4
  (( heap_g > 48 )) && heap_g=48
  printf '%sg' "$heap_g"
}

# Resolves $heap in place for a cmd_* function: an explicit --heap or HEAP wins,
# otherwise derive one and say so, since a heap nobody typed should be visible.
resolve_heap() {
  local model_file="${1:-}"
  [[ -n "$heap" ]] && return 0
  heap="$(heap_for_model "$model_file")"
  info "heap=${heap} derived from model size (override with --heap SIZE or HEAP=SIZE)"
}

# ── OS detection ──────────────────────────────────────────────────────────────
detect_os() {
  case "${OSTYPE:-}" in
    linux*)                   echo "linux"   ;;
    darwin*)                  echo "macos"   ;;
    msys* | cygwin* | win32*) echo "windows" ;;
    *)
      # OSTYPE not set (some minimal shells) — fall back to uname
      local u
      u="$(uname -s 2>/dev/null || echo unknown)"
      case "$u" in
        Linux*)               echo "linux"   ;;
        Darwin*)              echo "macos"   ;;
        MINGW* | CYGWIN* | Windows_NT*) echo "windows" ;;
        *)
          # Last resort: check for WSL
          if grep -qi microsoft /proc/version 2>/dev/null; then
            echo "linux"   # WSL — behaves like Linux
          else
            echo "unknown"
          fi ;;
      esac ;;
  esac
}

OS="$(detect_os)"

# ── Java discovery ────────────────────────────────────────────────────────────
find_java() {
  # 1. JAVA_HOME explicitly set
  if [[ -n "${JAVA_HOME:-}" ]]; then
    if [[ "$OS" == "windows" ]]; then
      echo "$JAVA_HOME/bin/java.exe"
    else
      echo "$JAVA_HOME/bin/java"
    fi
    return
  fi

  # 2. java already on PATH
  if command -v java >/dev/null 2>&1; then
    echo "java"
    return
  fi

  # 3. Windows common install locations (Git Bash paths)
  if [[ "$OS" == "windows" ]]; then
    local candidates=(
      "/c/Program Files/Eclipse Adoptium/jdk-21"*"/bin/java.exe"
      "/c/Program Files/Eclipse Adoptium/jdk-25"*"/bin/java.exe"
      "/c/Program Files/Java/jdk-21"*"/bin/java.exe"
      "/c/Program Files/Java/jdk-25"*"/bin/java.exe"
      "/c/Program Files/Microsoft/jdk-21"*"/bin/java.exe"
      "/c/Program Files/Microsoft/jdk-25"*"/bin/java.exe"
    )
    for pattern in "${candidates[@]}"; do
      # shellcheck disable=SC2086
      for candidate in $pattern; do
        [[ -x "$candidate" ]] && { echo "$candidate"; return; }
      done
    done
  fi

  err "JDK 25+ not found. Install from https://adoptium.net and set JAVA_HOME."
}

JAVA="$(find_java)"

# ── CUDA runtime on PATH (GPU mode) ─────────────────────────────────────────────
# When using GPU, prepend CUDA toolkit bin so libcudart / jnicudart load.
prepend_cuda_bin_to_path_if_gpu() {
  local use_gpu="$1"
  [[ "$use_gpu" == "true" ]] || return 0
  local cuda_bin=""
  if [[ -n "${CUDA_PATH:-}" && -d "${CUDA_PATH}/bin" ]]; then
    cuda_bin="${CUDA_PATH}/bin"
  elif [[ -n "${CUDA_HOME:-}" && -d "${CUDA_HOME}/bin" ]]; then
    cuda_bin="${CUDA_HOME}/bin"
  fi
  if [[ -n "$cuda_bin" ]]; then
    export PATH="${cuda_bin}:${PATH}"
  fi
}

# ── Java version check ────────────────────────────────────────────────────────
check_java_version() {
  local ver
  ver=$("$JAVA" -version 2>&1 | awk -F'"' '/version/{print $2}' | cut -d. -f1)
  [[ "${ver:-0}" -ge 25 ]] || err "JDK 25+ required (found: $ver).  JAVA_HOME=$JAVA_HOME"
}

# ── Jar existence check ───────────────────────────────────────────────────────
require_jar() {
  local jar="$1" label="$2"
  if [[ ! -f "$jar" ]]; then
    err "$label jar not found: $jar\n  Build first: mvn clean package -DskipTests\n"
  fi
}

# ── Common JVM flags ──────────────────────────────────────────────────────────
# These suppress Guava/Netty sun.misc.Unsafe warnings and enable preview APIs.
# --add-modules jdk.incubator.vector: the Vector API is still incubating as of
# JDK 25/26 (JEP 508 / JEP 529) -- required at run time for the SIMD CPU
# quantized-matmul kernels in VectorQuantKernels. Without it those kernels
# fall back to a scalar path automatically (correctness-preserving, just
# slower), so this flag is not strictly required, but should be present for
# the intended performance.
JVM_BASE=(
  --enable-preview
  --enable-native-access=ALL-UNNAMED
  --add-opens java.base/java.lang=ALL-UNNAMED
  --add-opens java.base/java.nio=ALL-UNNAMED
  --add-modules jdk.incubator.vector
  -XX:+UseG1GC
  -XX:+AlwaysPreTouch
)

# JUNO_JVM_OPTS: optional, space-separated extra JVM arguments appended to
# every java invocation below (all cmd_* functions share JVM_BASE). Exists
# for one-off experiments that shouldn't need a dedicated CLI flag or a
# script edit, e.g.:
#   JUNO_JVM_OPTS="-XX:+UseZGC" ./juno local --model-path ...
# to override SimdThreadPool's row-parallel pool size (see node's
# SimdThreadPool.java for what that controls). Uses plain shell
# word-splitting, so this only supports simple space-separated flags with no
# embedded spaces in a single value; for anything more complex, edit
# JVM_BASE directly above instead.
if [[ -n "${JUNO_JVM_OPTS:-}" ]]; then
  # shellcheck disable=SC2206
  JVM_BASE+=( ${JUNO_JVM_OPTS} )
fi

# ── Commands ──────────────────────────────────────────────────────────────────

# ---------------------------------------------------------------------------
# cluster — 3-node distributed cluster + interactive REPL (forked JVM nodes)
#           Use this for real GPU deployments and multi-node scenarios.
# ---------------------------------------------------------------------------
cmd_cluster() {
  local model="${MODEL_PATH:-}"
  local hf="${JUNO_HF:-}"
  local dtype="${DTYPE:-FLOAT16}"
  local byte_order="${BYTE_ORDER:-BE}"
  local max_tokens="${MAX_TOKENS:-200}"
  local temperature="${TEMPERATURE:-0.7}"
  local top_k="${TOP_K:-50}"
  local top_p="${TOP_P:-0.9}"
  local heap="${HEAP:-}"   # empty = derive from the model file, see resolve_heap
  local verbose="false"
  local ptype="pipeline"
  local jfr_duration=""
  local lora_play="${LORA_PLAY_PATH:-}"
  local lora_serve="${LORA_SERVE:-}"
  local health="false"
  local health_port="${HEALTH_PORT:-8081}"
  local api_port="${API_PORT:-}"
  local embeddings="${JUNO_EMBEDDINGS:-}"
  local pooling="${JUNO_POOLING:-}"
  local prefill_mode="${PREFILL_MODE:-}"
  local prefill_batch="${JUNO_PREFILL_BATCH:-}"
  local gpu_layers="${JUNO_GPU_LAYERS:-}"
  local mmq="${JUNO_MMQ:-}"
  local gpu_attention="${JUNO_GPU_ATTENTION:-}"
  local gpu_residency="${JUNO_GPU_RESIDENCY:-}"
  local cache_type_k="${JUNO_CACHE_TYPE_K:-}"
  local cache_type_v="${JUNO_CACHE_TYPE_V:-}"
  local schedule="${JUNO_SCHEDULE:-}"
  local kv_page_size="${JUNO_KV_PAGE_SIZE:-}"
  local prefix_cache_tokens="${JUNO_PREFIX_CACHE_TOKENS:-}"
  local session_dir="${JUNO_SESSION_DIR:-}"
  local max_bias_entries=""
  local max_choices=""
  local choices_stream=""
  local grammar_file="${JUNO_GRAMMAR_FILE:-}"
  local json_schema_file="${JUNO_JSON_SCHEMA_FILE:-}"
  local use_gpu="true"
  if [[ -n "${USE_GPU:-}" ]]; then
    case "${USE_GPU}" in
      false|0|no|NO) use_gpu="false" ;;
      *)             use_gpu="true"  ;;
    esac
  fi

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model-path)       model="$2";        shift 2 ;;
      --hf)               hf="$2";           shift 2 ;;
      --pType | --ptype)  ptype="$2";        shift 2 ;;
      --dtype)            dtype="$2";        shift 2 ;;
      --byteOrder | --byteorder | --byte-order) byte_order="${2^^}"; shift 2 ;;
      --max-tokens)       max_tokens="$2";   shift 2 ;;
      --temperature)      temperature="$2";  shift 2 ;;
      --top-k)            top_k="$2";        shift 2 ;;
      --top-p)            top_p="$2";        shift 2 ;;
      --grammar-file)     grammar_file="$2"; shift 2 ;;
      --json-schema-file) json_schema_file="$2"; shift 2 ;;
      --heap)             heap="$2";         shift 2 ;;
      --jfr)              jfr_duration="$2"; shift 2 ;;
      --lora-play)        lora_play="$2";    shift 2 ;;
      --lora-serve)       lora_serve="$2";   shift 2 ;;
      --float16 | --fp16) dtype="FLOAT16";   shift   ;;
      --float32)          dtype="FLOAT32";   shift   ;;
      --int8)             dtype="INT8";      shift   ;;
      --gpu)              use_gpu="true";    shift   ;;
      --threads)          export JUNO_THREADS="$2"; shift 2 ;;
      --mmap-weights)     export JUNO_MMAP_WEIGHTS="$2"; shift 2 ;;
      --encoderGelu)      export JUNO_ENCODER_GELU="$2"; shift 2 ;;
      --encoderGelu=*)    export JUNO_ENCODER_GELU="${1#*=}"; shift ;;
      --ggufRopeFix)      export JUNO_GGUF_ROPE_FIX="$2"; shift 2 ;;
      --ggufRopeFix=*)    export JUNO_GGUF_ROPE_FIX="${1#*=}"; shift ;;
      --cpu)              use_gpu="false";   shift   ;;
      --health)           health="true";     shift   ;;
      --health-port)      health_port="$2";  shift 2 ;;
      --api-port)         api_port="$2";     shift 2 ;;
      --embeddings)       embeddings="true"; shift   ;;
      --pooling)          pooling="$2";      shift 2 ;;
      --prefill)          prefill_mode="$2"; shift 2 ;;
      --prefill-batch)    prefill_batch="$2"; shift 2 ;;
      --gpu-layers)       gpu_layers="$2";   shift 2 ;;
      --mmq)              mmq="$2";          shift 2 ;;
      --gpu-attention)    gpu_attention="$2"; shift 2 ;;
      --gpu-residency)    gpu_residency="$2"; shift 2 ;;
      --cache-type-k)     cache_type_k="$2"; shift 2 ;;
      --cache-type-v)     cache_type_v="$2"; shift 2 ;;
      --schedule)         schedule="$2";     shift 2 ;;
      --kv-page-size)     kv_page_size="$2"; shift 2 ;;
      --prefix-cache-tokens) prefix_cache_tokens="$2"; shift 2 ;;
      --session-dir)         session_dir="$2"; shift 2 ;;
      --max-bias-entries)    max_bias_entries="$2"; shift 2 ;;
      --max-choices)         max_choices="$2"; shift 2 ;;
      --choices-stream)      choices_stream="$2"; shift 2 ;;
      --verbose | -v)     verbose="true";    shift   ;;
      --help)
        echo ""
        echo "  Usage: $0 cluster --model-path /path/to/model.gguf [flags]"
        echo "     or: MODEL_PATH=/path/to/model.gguf $0 cluster [flags]"
        echo ""
        echo "  Starts a 3-node cluster (one forked JVM per node) and an interactive"
        echo "  REPL. Each node serves gRPC on localhost:19092-19094."
        echo ""
        echo "  Required (one of):"
        echo "    --model-path PATH          Path to a GGUF model file"
        echo "                               (or set MODEL_PATH env var)"
        echo "    --hf REPO[:QUANT]          Download/resolve a GGUF from the Hugging Face Hub"
        echo "                               (or set JUNO_HF env var); no Python dependency"
        echo ""
        echo "  Parallelism:"
        echo "    --pType pipeline           pipeline-parallel: contiguous layer blocks,"
        echo "                               serial activation flow  (default)"
        echo "    --pType tensor             tensor-parallel: every node runs the whole model,"
        echo "                               coordinator sums the logits; no weight slicing,"
        echo "                               no speedup. Requires an even attention-head count"
        echo ""
        echo "  Activation dtype:"
        echo "    --dtype FLOAT32|FLOAT16|INT8  wire format between nodes (default FLOAT16)"
        echo "    --float16 / --fp16            shorthand — 2x smaller gRPC payloads"
        echo "    --float32                     lossless, for debugging / reference runs"
        echo "    --int8                        ~4x smaller, ~1% relative error"
        echo ""
        echo "  Generation:"
        echo "    --max-tokens N             max tokens per response   (default 200)"
        echo "    --temperature F            sampling temperature       (default 0.7)"
        echo "    --top-k N                  top-K sampling cutoff     (default 50, 0=disabled)"
        echo "    --top-p F                  top-p nucleus sampling    (default 0.9, 0=disabled)"
        echo "    --grammar-file PATH        GBNF constrained decoding (env JUNO_GRAMMAR_FILE)"
        echo "    --json-schema-file PATH    JSON Schema subset → GBNF (env JUNO_JSON_SCHEMA_FILE;"
        echo "                               mutually exclusive with --grammar-file)"
        echo "    --api-port N               start REST API server on port N"
        echo "                               (includes OpenAI-compatible /v1/chat/completions)"
        echo "    --embeddings               enable POST /v1/embeddings (default: off; cluster mode"
        echo "                               fails closed — embeddings are local/single-shard only)"
        echo "                               an embedding model (bert, nomic-bert) has it on"
        echo "    --pooling mean|cls|last    /v1/embeddings pooling on a chat model (default: mean);"
        echo "                               an embedding model uses its own pooling"
        echo ""
        echo "  KV cache:"
        echo "    --cache-type-k f16|f32|q8_0|q4_0 K cache type (default f16, IEEE half floats; f32 = float32 rows)"
        echo "    --cache-type-v f16|f32|q8_0|q4_0 V cache type (default f16)"
        echo "                               (4-bit cache: q8_0 keys, q4_0 values; q4_0 keys lose quality)"
        echo "    --gpu-layers N|all|auto    GPU-resident transformer layers (default auto)"
        echo "    --mmq on|off|auto          Keep Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL weights packed on the GPU, for"
        echo "                               decode and prefill (default: auto, on wherever CUDA is present; CUDA only;"
        echo "                               env JUNO_MMQ). Other formats are expanded to FP16, 2 bytes per weight, and"
        echo "                               startup says so. off expands every format: a debugging baseline. LoRA"
        echo "                               training ignores it"
        echo "    --gpu-attention on|off|auto  GPU-resident attention kernel (measured decode/prefill throughput"
        echo "                               lever, not a peer-latency claim; default auto; CUDA only)"
        echo "    --gpu-residency on|off|auto  device-resident decode region: the whole layer on the GPU (with"
        echo "                               --gpu-attention on), one upload per token and one download per layer"
        echo "                               (default auto: on wherever CUDA is present)"
        echo "    --schedule static|continuous  serving schedule (default static; cluster falls back)"
        echo "    --kv-page-size N           page size when schedule=continuous (default 16)"
        echo "    --prefix-cache-tokens N    prompt positions kept for shared prefixes (default: context; 0 = off)"
        echo "    --session-dir PATH         directory for REST session saves and restores (POST /v1/sessions/{id}/save,"
        echo "                               /restore); without it both answer 400"
        echo "    --max-bias-entries N       most logit_bias entries per request (default 300; 0 = off)"
        echo "    --max-choices N            highest n per chat completion (default 16; 1 = off)"
        echo "    --choices-stream MODE      streaming order with n > 1: interleaved|sequential (default interleaved)"
        echo "    --prefill-batch N          max prompt tokens per prefill window (default 32)"
        echo ""
        echo "  Backend:"
        echo "    --gpu                      use GPU when available (default)"
        echo "    --cpu                      use CPU only"
        echo "    --threads N                CPU matmul threads per JVM (default: all processors; env JUNO_THREADS)"
        echo "    --mmap-weights auto|on|off map the model file and read weights in place (default auto = on;"
        echo "                               off reads them into memory; env JUNO_MMAP_WEIGHTS)"
        echo "    --encoderGelu tanh|exact   GELU of the BERT encoders: tanh approximation (default) or exact"
        echo "                               (the activation the models were trained with; env JUNO_ENCODER_GELU)"
        echo "    --ggufRopeFix true|false   correct at load the rotary metadata of known defective files (default true;"
        echo "                               the public gte-multilingual-reranker-base; env JUNO_GGUF_ROPE_FIX)"
        echo ""
        echo "  JVM:"
        echo "    --heap SIZE                JVM heap  e.g. 4g 8g 16g"
        echo "                               (default: derived from the model file size)"
        echo "    --jfr DURATION             Enable Java Flight Recording for DURATION"
        echo "                               e.g. 5m 30s 1h — records from JVM start,"
        echo "                               writes juno-<timestamp>.jfr on exit"
        echo ""
        echo "  Logging:"
        echo "    --verbose / -v             show gRPC and node logs"
        echo ""
        echo "  Environment overrides:"
        echo "    MODEL_PATH  DTYPE  PTYPE  MAX_TOKENS  TEMPERATURE  TOP_K  TOP_P  HEAP  USE_GPU"
        echo "    JUNO_CACHE_TYPE_K  JUNO_CACHE_TYPE_V  JUNO_SCHEDULE  JUNO_KV_PAGE_SIZE  JUNO_GPU_RESIDENCY"
        echo ""
        echo "  Examples:"
        echo "    $0 cluster --model-path /models/tiny.gguf"
        echo "    $0 cluster --model-path /models/tiny.gguf --pType tensor"
        echo "    $0 cluster --model-path /models/tiny.gguf --jfr 5m"
        echo "    PTYPE=tensor MODEL_PATH=/models/tiny.gguf $0"
        echo ""
        exit 0 ;;
      --context-shift)
        [[ "${2:-}" =~ ^(off|false|0|no)$ ]] \
          || err "--context-shift is local-mode only: the cluster pipelines cannot shift a request's KV cache. Use: $0 local"
        shift 2 ;;
      *) err "Unknown cluster flag: $1.  Run: $0 cluster --help" ;;
    esac
  done

  [[ -n "$model" || -n "$hf" ]] || err "Model path is required.\n  Usage: $0 cluster --model-path /path/to/model.gguf\n     or: $0 cluster --hf org/repo[:quant]\n     or: MODEL_PATH=/path/to/model.gguf $0 cluster"
  [[ -z "$model" || -f "$model" ]] || err "Model file not found: $model"
  resolve_heap "$model"

  require_jar "$JUNO_PLAYER_JAR" "juno-player"
  check_java_version

  [[ -n "$hf" ]] && warn "Resolving --hf ${hf} (download/cache may take a while)…"
  warn "Starting 3-node cluster  (pType=${ptype}  dtype=${dtype}  byteOrder=${byte_order}  max_tokens=${max_tokens}  temperature=${temperature}  heap=${heap}  gpu=${use_gpu}  os=${OS})"
  [[ "$verbose" == "true" ]] && warn "Verbose mode ON"
  warn "Ctrl-C to stop all nodes and exit"
  echo ""

  local verbose_flag=""
  [[ "$verbose" == "true" ]] && verbose_flag="--verbose"

  local gpu_flag="--gpu"
  [[ "$use_gpu" == "false" ]] && gpu_flag="--cpu"
  prepend_cuda_bin_to_path_if_gpu "$use_gpu"

  # In cluster mode, ConsoleMain manages JFR programmatically via jdk.jfr.Recording,
  # exactly as it does in local mode.  Forward --jfr DURATION as a ConsoleMain
  # argument rather than a JVM flag so startClusterJfr() can own the lifecycle and
  # auto-extract metrics on exit.
  local jfr_arg=""
  [[ -n "$jfr_duration" ]] && jfr_arg="--jfr $jfr_duration" && \
    warn "JFR enabled — duration=${jfr_duration}  (programmatic recording, metrics auto-printed on exit)"
  # Name the settings file explicitly: the console resolves it relative to the working
  # directory otherwise, which is wherever the caller happened to be.
  [[ -n "$jfr_duration" && -r "$JUNO_JFR_SETTINGS" ]] && \
    JVM_BASE+=("-Djuno.jfr.settings=$JUNO_JFR_SETTINGS")

  local lora_play_arg=""
  [[ -n "$lora_play" ]] && { lora_play_arg="--lora-play $lora_play"; warn "LoRA inference overlay: ${lora_play}"; }
  local lora_serve_arg=""
  [[ -n "$lora_serve" ]] && { lora_serve_arg="--lora-serve $lora_serve"; warn "LoRA adapters per request: ${lora_serve}"; }
  local health_flag=""
  if [[ "$health" == "true" ]]; then
    health_flag="--health --health-port ${health_port}"
    warn "Health sidecar enabled on :${health_port} — dashboard at http://localhost:${health_port}/"
  fi
  local api_port_arg=""
  [[ -n "$api_port" ]] && api_port_arg="--api-port $api_port"
  local embeddings_arg=""
  if [[ "$embeddings" == "true" ]]; then
    embeddings_arg="--embeddings"
    warn "Embeddings enabled: POST /v1/embeddings — cluster mode fails closed (local/single-shard only)"
  fi
  local pooling_arg=""
  [[ -n "$pooling" ]] && pooling_arg="--pooling $pooling"
  local prefill_mode_arg=""
  [[ -n "$prefill_mode" ]] && prefill_mode_arg="--prefill $prefill_mode"
  local prefill_batch_arg=""
  [[ -n "$prefill_batch" ]] && prefill_batch_arg="--prefill-batch $prefill_batch"
  local gpu_layers_arg=""
  [[ -n "$gpu_layers" ]] && gpu_layers_arg="--gpu-layers $gpu_layers"
  local mmq_arg=""
  [[ -n "$mmq" ]] && mmq_arg="--mmq $mmq"
  local gpu_attention_arg=""
  [[ -n "$gpu_attention" ]] && gpu_attention_arg="--gpu-attention $gpu_attention"
  local gpu_residency_arg=""
  [[ -n "$gpu_residency" ]] && gpu_residency_arg="--gpu-residency $gpu_residency"
  local cache_type_k_arg=""
  [[ -n "$cache_type_k" ]] && cache_type_k_arg="--cache-type-k $cache_type_k"
  local cache_type_v_arg=""
  [[ -n "$cache_type_v" ]] && cache_type_v_arg="--cache-type-v $cache_type_v"
  local schedule_arg=""
  [[ -n "$schedule" ]] && schedule_arg="--schedule $schedule"
  local kv_page_size_arg=""
  [[ -n "$kv_page_size" ]] && kv_page_size_arg="--kv-page-size $kv_page_size"
  local prefix_cache_tokens_arg=""
  [[ -n "$prefix_cache_tokens" ]] && prefix_cache_tokens_arg="--prefix-cache-tokens $prefix_cache_tokens"
  if [[ -n "$grammar_file" && -n "$json_schema_file" ]]; then
    err "--grammar-file and --json-schema-file are mutually exclusive"
  fi
  local grammar_file_arg=""
  [[ -n "$grammar_file" ]] && grammar_file_arg="--grammar-file $grammar_file"
  local json_schema_file_arg=""
  [[ -n "$json_schema_file" ]] && json_schema_file_arg="--json-schema-file $json_schema_file"
  local model_arg=""
  [[ -n "$model" ]] && model_arg="--model-path $model"
  local hf_arg=""
  [[ -n "$hf" ]] && hf_arg="--hf $hf"

  # shellcheck disable=SC2086
  exec "$JAVA" \
    "${JVM_BASE[@]}" \
    -Xms512m "-Xmx${heap}" \
    "-Djuno.node.heap=${heap}" \
    "-Djuno.byteOrder=${byte_order}" \
    -jar "$JUNO_PLAYER_JAR" \
    ${model_arg} \
    ${hf_arg} \
    --dtype "$dtype" \
    --byteOrder "$byte_order" \
    --max-tokens "$max_tokens" \
    --temperature "$temperature" \
    --top-k "$top_k" \
    --top-p "$top_p" \
    --pType "$ptype" \
    "$gpu_flag" \
    ${jfr_arg} \
    ${lora_play_arg} \
    ${lora_serve_arg} \
    ${api_port_arg} \
    ${embeddings_arg} \
    ${pooling_arg} \
    ${prefill_mode_arg} \
    ${prefill_batch_arg} \
    ${gpu_layers_arg} \
    ${mmq_arg} \
    ${gpu_attention_arg} \
    ${gpu_residency_arg} \
    ${cache_type_k_arg} \
    ${cache_type_v_arg} \
    ${schedule_arg} \
    ${kv_page_size_arg} \
    ${prefix_cache_tokens_arg} \
    ${session_dir:+--session-dir "$session_dir"} \
    ${max_bias_entries:+--max-bias-entries "$max_bias_entries"} \
    ${max_choices:+--max-choices "$max_choices"} \
    ${choices_stream:+--choices-stream "$choices_stream"} \
    ${grammar_file_arg} \
    ${json_schema_file_arg} \
    ${health_flag} \
    ${verbose_flag}
}

# ---------------------------------------------------------------------------
# console — single-JVM in-process REPL (no forked nodes, fastest startup)
#           Use this for interactive sessions and everyday model experimentation.
# ---------------------------------------------------------------------------
cmd_local() {
  local model="${MODEL_PATH:-}"
  local hf="${JUNO_HF:-}"
  local mmproj="${MMPROJ_PATH:-}"
  local dtype="${DTYPE:-FLOAT16}"
  local byte_order="${BYTE_ORDER:-BE}"
  local max_tokens="${MAX_TOKENS:-200}"
  local temperature="${TEMPERATURE:-0.7}"
  local temperature_explicit="false"
  [[ -n "${TEMPERATURE+x}" ]] && temperature_explicit="true"
  local heap="${HEAP:-}"   # empty = derive from the model file, see resolve_heap
  local top_k="${TOP_K:-50}"
  local top_p="${TOP_P:-0.9}"
  local nodes="${NODES:-3}"
  local verbose="false"
  local jfr_duration=""
  local lora_play="${LORA_PLAY_PATH:-}"
  local lora_serve="${LORA_SERVE:-}"
  local health="false"
  local health_port="${HEALTH_PORT:-8081}"
  local api_port="${API_PORT:-}"
  local embeddings="${JUNO_EMBEDDINGS:-}"
  local pooling="${JUNO_POOLING:-}"
  local prefill_mode="${PREFILL_MODE:-}"
  local parallel="${JUNO_PARALLEL:-}"
  local batch_window="${JUNO_BATCH_WINDOW_MS:-}"
  local gpu_layers="${JUNO_GPU_LAYERS:-}"
  local mmq="${JUNO_MMQ:-}"
  local gpu_attention="${JUNO_GPU_ATTENTION:-}"
  local gpu_residency="${JUNO_GPU_RESIDENCY:-}"
  local cache_type_k="${JUNO_CACHE_TYPE_K:-}"
  local cache_type_v="${JUNO_CACHE_TYPE_V:-}"
  local schedule="${JUNO_SCHEDULE:-}"
  local kv_page_size="${JUNO_KV_PAGE_SIZE:-}"
  local prefix_cache_tokens="${JUNO_PREFIX_CACHE_TOKENS:-}"
  local session_dir="${JUNO_SESSION_DIR:-}"
  local max_bias_entries=""
  local max_choices=""
  local choices_stream=""
  local prefill_batch="${JUNO_PREFILL_BATCH:-}"
  local spec_type="${JUNO_SPEC_TYPE:-}"
  local context_shift="${JUNO_CONTEXT_SHIFT:-}"
  local spec_ngram_n="${JUNO_SPEC_NGRAM_N:-}"
  local spec_ngram_m="${JUNO_SPEC_NGRAM_M:-}"
  local model_draft="${JUNO_MODEL_DRAFT:-}"
  local grammar_file="${JUNO_GRAMMAR_FILE:-}"
  local json_schema_file="${JUNO_JSON_SCHEMA_FILE:-}"
  local use_gpu="true"
  if [[ -n "${USE_GPU:-}" ]]; then
    case "${USE_GPU}" in
      false|0|no|NO) use_gpu="false" ;;
      *)             use_gpu="true"  ;;
    esac
  fi

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model-path)       model="$2";        shift 2 ;;
      --hf)               hf="$2";           shift 2 ;;
      --mmproj-path)      mmproj="$2";       shift 2 ;;
      --dtype)            dtype="$2";        shift 2 ;;
      --byteOrder | --byteorder | --byte-order) byte_order="${2^^}"; shift 2 ;;
      --max-tokens)       max_tokens="$2";   shift 2 ;;
      --temperature)      temperature="$2"; temperature_explicit="true"; shift 2 ;;
      --top-k)            top_k="$2";        shift 2 ;;
      --top-p)            top_p="$2";        shift 2 ;;
      --grammar-file)     grammar_file="$2"; shift 2 ;;
      --json-schema-file) json_schema_file="$2"; shift 2 ;;
      --heap)             heap="$2";         shift 2 ;;
      --nodes)            nodes="$2";        shift 2 ;;
      --jfr)              jfr_duration="$2"; shift 2 ;;
      --lora-play)        lora_play="$2";    shift 2 ;;
      --lora-serve)       lora_serve="$2";   shift 2 ;;
      --float16 | --fp16) dtype="FLOAT16";   shift   ;;
      --float32)          dtype="FLOAT32";   shift   ;;
      --int8)             dtype="INT8";      shift   ;;
      --gpu)              use_gpu="true";    shift   ;;
      --threads)          export JUNO_THREADS="$2"; shift 2 ;;
      --mmap-weights)     export JUNO_MMAP_WEIGHTS="$2"; shift 2 ;;
      --encoderGelu)      export JUNO_ENCODER_GELU="$2"; shift 2 ;;
      --encoderGelu=*)    export JUNO_ENCODER_GELU="${1#*=}"; shift ;;
      --ggufRopeFix)      export JUNO_GGUF_ROPE_FIX="$2"; shift 2 ;;
      --ggufRopeFix=*)    export JUNO_GGUF_ROPE_FIX="${1#*=}"; shift ;;
      --cpu)              use_gpu="false";   shift   ;;
      --health)           health="true";     shift   ;;
      --health-port)      health_port="$2";  shift 2 ;;
      --api-port)         api_port="$2";     shift 2 ;;
      --embeddings)       embeddings="true"; shift   ;;
      --pooling)          pooling="$2";      shift 2 ;;
      --prefill)          prefill_mode="$2"; shift 2 ;;
      --parallel)         parallel="$2";     shift 2 ;;
      --batch-window-ms)  batch_window="$2"; shift 2 ;;
      --gpu-layers)       gpu_layers="$2";   shift 2 ;;
      --mmq)              mmq="$2";          shift 2 ;;
      --gpu-attention)    gpu_attention="$2"; shift 2 ;;
      --gpu-residency)    gpu_residency="$2"; shift 2 ;;
      --cache-type-k)     cache_type_k="$2"; shift 2 ;;
      --cache-type-v)     cache_type_v="$2"; shift 2 ;;
      --schedule)         schedule="$2";     shift 2 ;;
      --kv-page-size)     kv_page_size="$2"; shift 2 ;;
      --prefix-cache-tokens) prefix_cache_tokens="$2"; shift 2 ;;
      --session-dir)         session_dir="$2"; shift 2 ;;
      --max-bias-entries)    max_bias_entries="$2"; shift 2 ;;
      --max-choices)         max_choices="$2"; shift 2 ;;
      --choices-stream)      choices_stream="$2"; shift 2 ;;
      --prefill-batch)    prefill_batch="$2"; shift 2 ;;
      --spec-type)        spec_type="$2";     shift 2 ;;
      --context-shift)    context_shift="$2"; shift 2 ;;
      --spec-ngram-n)     spec_ngram_n="$2";  shift 2 ;;
      --spec-ngram-m)     spec_ngram_m="$2";  shift 2 ;;
      --model-draft)      model_draft="$2";  shift 2 ;;
      --verbose | -v)     verbose="true";    shift   ;;
      --help)
        echo ""
        echo "  Usage: $0 local --model-path /path/to/model.gguf [flags]"
        echo "     or: MODEL_PATH=/path/to/model.gguf $0 local [flags]"
        echo ""
        echo "  Runs all transformer nodes in-process in a single JVM — no forking,"
        echo "  no gRPC sockets. Fastest startup. Use this for everyday experimentation."
        echo ""
        echo "  Required (one of):"
        echo "    --model-path PATH          Path to a GGUF model file"
        echo "                               (or set MODEL_PATH env var)"
        echo "    --hf REPO[:QUANT]          Download/resolve a GGUF from the Hugging Face Hub"
        echo "                               (or set JUNO_HF env var); no Python dependency"
        echo ""
        echo "  Vision (image-to-text) models:"
        echo "    --mmproj-path PATH         Path to a separate mmproj GGUF holding the CLIP"
        echo "                               vision encoder. Required for /v1/vision/chat —"
        echo "                               real LLaVA/Qwen-VL/SmolVLM releases keep the"
        echo "                               vision encoder in a separate file from the base LLM."
        echo "                               (or set MMPROJ_PATH env var)"
        echo ""
        echo "  Activation dtype:"
        echo "    --dtype FLOAT32|FLOAT16|INT8  (default FLOAT16)"
        echo "    --float16 / --fp16"
        echo "    --float32"
        echo "    --int8"
        echo ""
        echo "  Generation:"
        echo "    --max-tokens N             (default 200)"
        echo "    --temperature F            (default 0.7; 0 with --lora-play)"
        echo "    --top-k N                  top-K sampling cutoff     (default 50, 0=disabled)"
        echo "    --top-p F                  top-p nucleus sampling    (default 0.9, 0=disabled)"
        echo "    --grammar-file PATH        GBNF constrained decoding (env JUNO_GRAMMAR_FILE)"
        echo "    --json-schema-file PATH    JSON Schema subset → GBNF (env JUNO_JSON_SCHEMA_FILE)"
        echo ""
        echo "  Pipeline:"
        echo "    --nodes N                  number of in-process shards  (default 3)"
        echo "    --api-port N               start local REST API server on port N"
        echo "                               (includes OpenAI-compatible /v1/chat/completions)"
        echo "    --embeddings               enable POST /v1/embeddings (default: off)"
        echo "    --pooling mean|cls|last    /v1/embeddings pooling (default: mean)"
        echo "    --parallel N               static micro-batch size (default 1)"
        echo "    --batch-window-ms M        batch window when parallel>1 (default 50)"
        echo "    --gpu-layers N|all|auto    GPU-resident transformer layers (default auto)"
        echo "    --mmq on|off|auto          Keep Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL weights packed on the GPU, for"
        echo "                               decode and prefill (default: auto, on wherever CUDA is present; CUDA only;"
        echo "                               env JUNO_MMQ). Other formats are expanded to FP16, 2 bytes per weight, and"
        echo "                               startup says so. off expands every format: a debugging baseline. LoRA"
        echo "                               training ignores it"
        echo "    --gpu-attention on|off|auto  GPU-resident attention kernel (measured decode/prefill throughput"
        echo "                               lever, not a peer-latency claim; default auto; CUDA only)"
        echo "    --gpu-residency on|off|auto  device-resident decode region: the whole layer on the GPU (with"
        echo "                               --gpu-attention on), one upload per token and one download per layer"
        echo "                               (default auto: on wherever CUDA is present)"
        echo "    --cache-type-k f16|f32|q8_0|q4_0 K cache type (default f16, IEEE half floats; f32 = float32 rows)"
        echo "    --cache-type-v f16|f32|q8_0|q4_0 V cache type (default f16)"
        echo "                               (4-bit cache: q8_0 keys, q4_0 values; q4_0 keys lose quality)"
        echo "    --schedule static|continuous  serving schedule (default static; cluster falls back)"
        echo "    --kv-page-size N           page size when schedule=continuous (default 16)"
        echo "    --prefix-cache-tokens N    prompt positions kept for shared prefixes (default: context; 0 = off)"
        echo "    --session-dir PATH         directory for REST session saves and restores (POST /v1/sessions/{id}/save,"
        echo "                               /restore); without it both answer 400"
        echo "    --max-bias-entries N       most logit_bias entries per request (default 300; 0 = off)"
        echo "    --max-choices N            highest n per chat completion (default 16; 1 = off)"
        echo "    --choices-stream MODE      streaming order with n > 1: interleaved|sequential (default interleaved)"
        echo "    --prefill-batch N          max prompt tokens per prefill window (default: sized to"
        echo "                               the whole prompt on GPU with --schedule static; 32 otherwise)"
        echo "    --context-shift on|off     when a request fills the context, drop the oldest tokens after"
        echo "                               the system prompt and continue instead of failing (default off;"
        echo "                               a request's x_juno_context_shift / contextShift overrides it)"
        echo "    --spec-type none|ngram-simple|draft-simple  speculative decoding (default none; --local only)"
        echo "    --spec-ngram-n N           ngram order for the draft cache (default 3; ngram-simple only)"
        echo "    --spec-ngram-m N           max tokens drafted per verify round (default 4)"
        echo "    --model-draft PATH         draft model GGUF for --spec-type draft-simple"
        echo ""
        echo "  Backend:"
        echo "    --gpu                      use GPU when available (default)"
        echo "    --cpu                      use CPU only"
        echo "    --threads N                CPU matmul threads per JVM (default: all processors; env JUNO_THREADS)"
        echo "    --mmap-weights auto|on|off map the model file and read weights in place (default auto = on;"
        echo "                               off reads them into memory; env JUNO_MMAP_WEIGHTS)"
        echo "    --encoderGelu tanh|exact   GELU of the BERT encoders: tanh approximation (default) or exact"
        echo "                               (the activation the models were trained with; env JUNO_ENCODER_GELU)"
        echo "    --ggufRopeFix true|false   correct at load the rotary metadata of known defective files (default true;"
        echo "                               the public gte-multilingual-reranker-base; env JUNO_GGUF_ROPE_FIX)"
        echo ""
        echo "  JVM:"
        echo "    --heap SIZE                e.g. 4g 8g 16g"
        echo "                               (default: derived from the model file size)"
        echo "    --jfr DURATION             Enable Java Flight Recording for DURATION"
        echo "                               e.g. 5m 30s 1h — writes juno-<timestamp>.jfr"
        echo ""
        echo "  Logging:"
        echo "    --verbose / -v"
        echo ""
        echo "  LoRA:"
        echo "    --lora-play PATH           Apply a .lora file at inference (read-only, no training)"
        echo "                               (or set LORA_PLAY_PATH env var)"
        echo "    --lora-serve NAME=PATH[,...]  Adapters picked per request by name (x_juno_loras);"
        echo "                               a request without it gets the base model (or LORA_SERVE)"
        echo ""
        exit 0 ;;
      *) err "Unknown local flag: $1.  Run: $0 local --help" ;;
    esac
  done

  [[ -n "$model" || -n "$hf" ]] || err "Model path is required.\n  Usage: $0 local --model-path /path/to/model.gguf\n     or: $0 local --hf org/repo[:quant]\n     or: MODEL_PATH=/path/to/model.gguf $0 local"
  [[ -z "$model" || -f "$model" ]] || err "Model file not found: $model"
  resolve_heap "$model"
  [[ -z "$mmproj" || -f "$mmproj" ]] || err "mmproj file not found: $mmproj"

  # Factual LoRA playback should be reproducible. Sampling at the normal 0.7
  # default can select a nearby base-model continuation even when the trained
  # answer is the top token. Preserve an explicit CLI/env temperature.
  if [[ -n "$lora_play" && "$temperature_explicit" == "false" ]]; then
    temperature="0"
  fi

  require_jar "$JUNO_PLAYER_JAR" "juno-player"
  check_java_version

  [[ -n "$hf" ]] && info "Resolving --hf ${hf} (download/cache may take a while)…"
  info "Starting local in-process REPL  (dtype=${dtype}  byteOrder=${byte_order}  max_tokens=${max_tokens}  temperature=${temperature}  nodes=${nodes}  heap=${heap}  gpu=${use_gpu}  os=${OS})"
  [[ "$verbose" == "true" ]] && warn "Verbose mode ON"
  echo ""

  local verbose_flag=""
  [[ "$verbose" == "true" ]] && verbose_flag="--verbose"

  local gpu_flag="--gpu"
  [[ "$use_gpu" == "false" ]] && gpu_flag="--cpu"
  prepend_cuda_bin_to_path_if_gpu "$use_gpu"

  # In local mode, ConsoleMain manages JFR programmatically via jdk.jfr.Recording.
  # Forward --jfr DURATION as a ConsoleMain argument rather than a JVM flag.
  local jfr_arg=""
  [[ -n "$jfr_duration" ]] && jfr_arg="--jfr $jfr_duration" && \
    warn "JFR enabled — duration=${jfr_duration}  (programmatic recording, metrics auto-printed on exit)"
  # Name the settings file explicitly: the console resolves it relative to the working
  # directory otherwise, which is wherever the caller happened to be.
  [[ -n "$jfr_duration" && -r "$JUNO_JFR_SETTINGS" ]] && \
    JVM_BASE+=("-Djuno.jfr.settings=$JUNO_JFR_SETTINGS")

  local lora_play_arg=""
  [[ -n "$lora_play" ]] && { lora_play_arg="--lora-play $lora_play"; warn "LoRA inference overlay: ${lora_play}"; }
  local lora_serve_arg=""
  [[ -n "$lora_serve" ]] && { lora_serve_arg="--lora-serve $lora_serve"; warn "LoRA adapters per request: ${lora_serve}"; }
  local health_flag=""
  if [[ "$health" == "true" ]]; then
    health_flag="--health --health-port ${health_port}"
    warn "Health sidecar enabled on :${health_port} — dashboard at http://localhost:${health_port}/"
  fi
  local api_port_arg=""
  [[ -n "$api_port" ]] && api_port_arg="--api-port $api_port"
  local embeddings_arg=""
  if [[ "$embeddings" == "true" ]]; then
    embeddings_arg="--embeddings"
    info "Embeddings enabled: POST /v1/embeddings"
  fi
  local pooling_arg=""
  [[ -n "$pooling" ]] && pooling_arg="--pooling $pooling"
  local prefill_mode_arg=""
  [[ -n "$prefill_mode" ]] && prefill_mode_arg="--prefill $prefill_mode"
  local parallel_arg=""
  [[ -n "$parallel" ]] && parallel_arg="--parallel $parallel"
  local batch_window_arg=""
  [[ -n "$batch_window" ]] && batch_window_arg="--batch-window-ms $batch_window"
  local gpu_layers_arg=""
  [[ -n "$gpu_layers" ]] && gpu_layers_arg="--gpu-layers $gpu_layers"
  local mmq_arg=""
  [[ -n "$mmq" ]] && mmq_arg="--mmq $mmq"
  local gpu_attention_arg=""
  [[ -n "$gpu_attention" ]] && gpu_attention_arg="--gpu-attention $gpu_attention"
  local gpu_residency_arg=""
  [[ -n "$gpu_residency" ]] && gpu_residency_arg="--gpu-residency $gpu_residency"
  local cache_type_k_arg=""
  [[ -n "$cache_type_k" ]] && cache_type_k_arg="--cache-type-k $cache_type_k"
  local cache_type_v_arg=""
  [[ -n "$cache_type_v" ]] && cache_type_v_arg="--cache-type-v $cache_type_v"
  local schedule_arg=""
  [[ -n "$schedule" ]] && schedule_arg="--schedule $schedule"
  local kv_page_size_arg=""
  [[ -n "$kv_page_size" ]] && kv_page_size_arg="--kv-page-size $kv_page_size"
  local prefix_cache_tokens_arg=""
  [[ -n "$prefix_cache_tokens" ]] && prefix_cache_tokens_arg="--prefix-cache-tokens $prefix_cache_tokens"
  local prefill_batch_arg=""
  [[ -n "$prefill_batch" ]] && prefill_batch_arg="--prefill-batch $prefill_batch"
  local spec_type_arg=""
  [[ -n "$spec_type" ]] && spec_type_arg="--spec-type $spec_type"
  local context_shift_arg=""
  [[ -n "$context_shift" ]] && context_shift_arg="--context-shift $context_shift"
  local spec_ngram_n_arg=""
  [[ -n "$spec_ngram_n" ]] && spec_ngram_n_arg="--spec-ngram-n $spec_ngram_n"
  local spec_ngram_m_arg=""
  [[ -n "$spec_ngram_m" ]] && spec_ngram_m_arg="--spec-ngram-m $spec_ngram_m"
  local model_draft_arg=""
  [[ -n "$model_draft" ]] && model_draft_arg="--model-draft $model_draft"
  local mmproj_arg=""
  [[ -n "$mmproj" ]] && { mmproj_arg="--mmproj-path $mmproj"; info "Vision mmproj: ${mmproj}"; }
  if [[ -n "$grammar_file" && -n "$json_schema_file" ]]; then
    err "--grammar-file and --json-schema-file are mutually exclusive"
  fi
  local grammar_file_arg=""
  [[ -n "$grammar_file" ]] && grammar_file_arg="--grammar-file $grammar_file"
  local json_schema_file_arg=""
  [[ -n "$json_schema_file" ]] && json_schema_file_arg="--json-schema-file $json_schema_file"
  local model_arg=""
  [[ -n "$model" ]] && model_arg="--model-path $model"
  local hf_arg=""
  [[ -n "$hf" ]] && hf_arg="--hf $hf"

  # shellcheck disable=SC2086
  exec "$JAVA" \
    "${JVM_BASE[@]}" \
    -Xms512m "-Xmx${heap}" \
    "-Djuno.byteOrder=${byte_order}" \
    -jar "$JUNO_PLAYER_JAR" \
    ${model_arg} \
    ${hf_arg} \
    --dtype "$dtype" \
    --byteOrder "$byte_order" \
    --max-tokens "$max_tokens" \
    --temperature "$temperature" \
    --top-k "$top_k" \
    --top-p "$top_p" \
    --nodes "$nodes" \
    --local \
    "$gpu_flag" \
    ${jfr_arg} \
    ${lora_play_arg} \
    ${lora_serve_arg} \
    ${api_port_arg} \
    ${embeddings_arg} \
    ${pooling_arg} \
    ${prefill_mode_arg} \
    ${parallel_arg} \
    ${batch_window_arg} \
    ${gpu_layers_arg} \
    ${mmq_arg} \
    ${gpu_attention_arg} \
    ${gpu_residency_arg} \
    ${cache_type_k_arg} \
    ${cache_type_v_arg} \
    ${schedule_arg} \
    ${kv_page_size_arg} \
    ${prefix_cache_tokens_arg} \
    ${session_dir:+--session-dir "$session_dir"} \
    ${max_bias_entries:+--max-bias-entries "$max_bias_entries"} \
    ${max_choices:+--max-choices "$max_choices"} \
    ${choices_stream:+--choices-stream "$choices_stream"} \
    ${prefill_batch_arg} \
    ${spec_type_arg} \
    ${context_shift_arg} \
    ${spec_ngram_n_arg} \
    ${spec_ngram_m_arg} \
    ${model_draft_arg} \
    ${mmproj_arg} \
    ${grammar_file_arg} \
    ${json_schema_file_arg} \
    ${health_flag} \
    ${verbose_flag}
}

# ---------------------------------------------------------------------------
# lora — LoRA fine-tuning REPL (single in-process JVM, adapter kept separate)
#        Use this to fine-tune a model locally and chat with the result.
#        Adapter is persisted as a separate .lora file — base GGUF untouched.
# ---------------------------------------------------------------------------
cmd_lora() {
  local model="${MODEL_PATH:-}"
  local hf="${JUNO_HF:-}"
  local lora_path="${LORA_PATH:-}"
  local lora_rank="${LORA_RANK:-8}"
  local lora_alpha="${LORA_ALPHA:-}"           # default = rank (set below)
  local lora_lr="${LORA_LR:-0.0001}"
  local lora_max_iters="${LORA_MAX_ITERS:-${LORA_STEPS:-50}}"
  local lora_max_iters_qa="${LORA_MAX_ITERS_QA:-${LORA_STEPS_QA:-50}}"
  local lora_loss_target_text="${LORA_LOSS_TARGET_TEXT:-1.8}"
  local lora_loss_target_qa="${LORA_LOSS_TARGET_QA:-0.5}"
  local lora_early_stop="${LORA_EARLY_STOP:-0.25}"
  local lora_targets="${LORA_TARGETS:-qv}"
  local lora_grad_accum="${LORA_GRADIENT_ACCUMULATION:-1}"
  local lora_max_grad_norm="${LORA_MAX_GRAD_NORM:-1.0}"
  local lora_lr_schedule="${LORA_LR_SCHEDULE:-constant}"
  local lora_warmup_steps="${LORA_WARMUP_STEPS:-0}"
  local lora_min_lr="${LORA_MIN_LR:-0}"
  local lora_weight_decay="${LORA_WEIGHT_DECAY:-0.01}"
  local lora_plus_ratio="${LORA_PLUS_RATIO:-1.0}"
  local lora_dropout="${LORA_DROPOUT:-0}"
  local lora_seed="${LORA_SEED:-42}"
  local lora_validation_split="${LORA_VALIDATION_SPLIT:-0}"
  local lora_validation_patience="${LORA_VALIDATION_PATIENCE:-0}"
  local lora_validation_min_delta="${LORA_VALIDATION_MIN_DELTA:-0}"
  local lora_mode="${LORA_MODE:-lora}"
  local lora_scaling="${LORA_SCALING:-standard}"
  local lora_init="${LORA_INIT:-kaiming-uniform}"
  local lora_chunk_tokens="${LORA_CHUNK_TOKENS:-32}"
  local lora_max_train_tokens="${LORA_MAX_TRAIN_TOKENS:-0}"
  local lora_train_device="${LORA_TRAIN_DEVICE:-auto}"
  local lora_microbatch="${LORA_MICROBATCH:-8}"
  local profile_model="${PROFILE_MODEL:-}"
  local profile_duplicates="${PROFILE_DUPLICATES:-}"
  local profile_clusters="${PROFILE_CLUSTERS:-}"
  local max_tokens="${MAX_TOKENS:-200}"
  local temperature="${TEMPERATURE:-0.7}"
  local top_k="${TOP_K:-50}"
  local top_p="${TOP_P:-0.9}"
  local heap="${HEAP:-}"   # empty = derive from the model file, see resolve_heap
  local verbose="false"
  local jfr_duration=""
  local health="false"
  local health_port="${HEALTH_PORT:-8081}"
  local cache_type_k="${JUNO_CACHE_TYPE_K:-}"
  local cache_type_v="${JUNO_CACHE_TYPE_V:-}"
  local schedule="${JUNO_SCHEDULE:-}"
  local kv_page_size="${JUNO_KV_PAGE_SIZE:-}"
  local use_gpu="true"
  if [[ -n "${USE_GPU:-}" ]]; then
    case "${USE_GPU}" in
      false|0|no|NO) use_gpu="false" ;;
      *)             use_gpu="true"  ;;
    esac
  fi

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model-path)   model="$2";       shift 2 ;;
      --hf)           hf="$2";          shift 2 ;;
      --lora-path)    lora_path="$2";   shift 2 ;;
      --lora-rank)    lora_rank="$2";   shift 2 ;;
      --lora-alpha)   lora_alpha="$2";  shift 2 ;;
      --lora-lr)      lora_lr="$2";     shift 2 ;;
      --lora-max-iters) lora_max_iters="$2"; lora_max_iters_qa="$2"; shift 2 ;;
      --lora-loss-target-text) lora_loss_target_text="$2"; shift 2 ;;
      --lora-loss-target-qa) lora_loss_target_qa="$2"; shift 2 ;;
      --lora-steps)   lora_max_iters="$2";    shift 2 ;;
      --lora-steps-qa) lora_max_iters_qa="$2"; shift 2 ;;
      --lora-early-stop) lora_early_stop="$2"; shift 2 ;;
      --lora-targets) lora_targets="$2"; shift 2 ;;
      --lora-gradient-accumulation) lora_grad_accum="$2"; shift 2 ;;
      --lora-max-grad-norm) lora_max_grad_norm="$2"; shift 2 ;;
      --lora-lr-schedule) lora_lr_schedule="$2"; shift 2 ;;
      --lora-warmup-steps) lora_warmup_steps="$2"; shift 2 ;;
      --lora-min-lr) lora_min_lr="$2"; shift 2 ;;
      --lora-weight-decay) lora_weight_decay="$2"; shift 2 ;;
      --lora-plus-ratio) lora_plus_ratio="$2"; shift 2 ;;
      --lora-dropout) lora_dropout="$2"; shift 2 ;;
      --lora-seed) lora_seed="$2"; shift 2 ;;
      --lora-validation-split) lora_validation_split="$2"; shift 2 ;;
      --lora-validation-patience) lora_validation_patience="$2"; shift 2 ;;
      --lora-validation-min-delta) lora_validation_min_delta="$2"; shift 2 ;;
      --lora-mode) lora_mode="$2"; shift 2 ;;
      --lora-scaling) lora_scaling="$2"; shift 2 ;;
      --lora-init) lora_init="$2"; shift 2 ;;
      --lora-chunk-tokens) lora_chunk_tokens="$2"; shift 2 ;;
      --lora-max-train-tokens) lora_max_train_tokens="$2"; shift 2 ;;
      --lora-train-device) lora_train_device="$2"; shift 2 ;;
      --lora-microbatch) lora_microbatch="$2"; shift 2 ;;
      --profile-model) profile_model="$2"; shift 2 ;;
      --profile-duplicates) profile_duplicates="$2"; shift 2 ;;
      --profile-clusters) profile_clusters="$2"; shift 2 ;;
      --max-tokens)   max_tokens="$2";  shift 2 ;;
      --temperature)  temperature="$2"; shift 2 ;;
      --top-k)        top_k="$2";       shift 2 ;;
      --top-p)        top_p="$2";       shift 2 ;;
      --grammar-file|--json-schema-file)
        warn "constrained decoding is a no-op for LoRA training"
        shift 2 ;;
      --heap)         heap="$2";        shift 2 ;;
      # --pType is accepted but ignored: lora always runs single in-process node
      --pType | --ptype) shift 2 ;;
      --jfr)          jfr_duration="$2"; shift 2 ;;
      --health)       health="true";     shift   ;;
      --health-port)  health_port="$2";  shift 2 ;;
      --gpu)          use_gpu="true";    shift   ;;
      --threads)          export JUNO_THREADS="$2"; shift 2 ;;
      --mmap-weights)     export JUNO_MMAP_WEIGHTS="$2"; shift 2 ;;
      --encoderGelu)      export JUNO_ENCODER_GELU="$2"; shift 2 ;;
      --encoderGelu=*)    export JUNO_ENCODER_GELU="${1#*=}"; shift ;;
      --ggufRopeFix)      export JUNO_GGUF_ROPE_FIX="$2"; shift 2 ;;
      --ggufRopeFix=*)    export JUNO_GGUF_ROPE_FIX="${1#*=}"; shift ;;
      --cpu)          use_gpu="false";   shift   ;;
      --cache-type-k) cache_type_k="$2"; shift 2 ;;
      --cache-type-v) cache_type_v="$2"; shift 2 ;;
      --schedule)     schedule="$2";     shift 2 ;;
      --kv-page-size) kv_page_size="$2"; shift 2 ;;
      --verbose | -v) verbose="true";   shift   ;;
      --help)
        echo ""
        echo "  Usage: $0 lora --model-path /path/to/model.gguf [flags]"
        echo "     or: MODEL_PATH=/path/to/model.gguf $0 lora [flags]"
        echo ""
        echo "  Runs a LoRA fine-tuning REPL in a single in-process JVM."
        echo "  Adapter weights are saved to a separate .lora file."
        echo "  The base GGUF is never modified."
        echo ""
        echo "  Required (one of):"
        echo "    --model-path PATH       Path to a GGUF model file"
        echo "                            (or set MODEL_PATH env var)"
        echo "    --hf REPO[:QUANT]       Download/resolve a GGUF from the Hugging Face Hub"
        echo "                            (or set JUNO_HF env var); no Python dependency"
        echo ""
        echo "  LoRA adapter:"
        echo "    --lora-path PATH        Checkpoint file (default: <model>.lora)"
        echo "                            Loaded automatically if it exists."
        echo "    --lora-rank N           Low-rank bottleneck dimension (default: 8)"
        echo "                            4=minimal  8=standard  16=expressive"
        echo "    --lora-alpha F          Scaling alpha, default = rank (scale = alpha/rank)"
        echo "    --lora-lr F             Adam learning rate (default: 1e-4)"
        echo "    --lora-max-iters N      Max training passes per /train (default: 50)"
        echo "    --lora-loss-target-text F  Stop /train when loss <= F (default: 1.8)"
        echo "    --lora-loss-target-qa F    Stop /train-qa when loss <= F (default: 0.5)"
        echo "    --lora-steps N          Alias for --lora-max-iters (/train cap)"
        echo "    --lora-steps-qa N       Max passes for /train-qa (default: 50)"
        echo "    --lora-early-stop F     Overfit guard: stop when loss < F (default: 0.25)"
        echo "    --lora-targets SPEC     qv | all | comma keys (default: qv)"
        echo "    --lora-gradient-accumulation N  Chunks per optimizer update (default: 1)"
        echo "    --lora-max-grad-norm F  Global grad clip; 0=off (default: 1.0)"
        echo "    --lora-lr-schedule M    constant|cosine (default: constant)"
        echo "    --lora-warmup-steps N   Cosine warmup updates (default: 0)"
        echo "    --lora-min-lr F         Cosine floor LR (default: 0)"
        echo "    --lora-weight-decay F   AdamW A-only decay (default: 0.01)"
        echo "    --lora-plus-ratio F     B/A LR ratio; 1=off (default: 1.0)"
        echo "    --lora-dropout F        Train-only dropout in [0,1) (default: 0)"
        echo "    --lora-seed N           RNG seed for init/split/dropout (default: 42)"
        echo "    --lora-validation-split F  Held-out unit fraction (default: 0)"
        echo "    --lora-validation-patience N  Early-stop patience (default: 0=off)"
        echo "    --lora-validation-min-delta F  Min val improvement (default: 0)"
        echo "    --lora-mode lora|dora       Adapter algorithm (default: lora)"
        echo "    --lora-scaling standard|rslora  Scale formula (default: standard)"
        echo "    --lora-init kaiming-uniform|legacy-normal  A init (default: kaiming-uniform)"
        echo "    --lora-chunk-tokens N   Truncated-BPTT window (default: 32; recommend 128 for /train-file)"
        echo "    --lora-max-train-tokens N  Cap supervised tokens; 0=unlimited (default: 0)"
        echo "    --lora-train-device M   auto|gpu|cpu (default: auto; gpu fails closed)"
        echo "    --lora-microbatch N    Frozen GEMM width 1..128 (default: 8; 1=FP16 sequential)"
        echo ""
        echo "  Adapter profile (an embedding model reports on each training set):"
        echo "    --profile-model ID|PATH Embedding model, store id or GGUF (default: off)"
        echo "    --profile-duplicates M  cosine:F or top:K (default: cosine:0.95)"
        echo "    --profile-clusters M    groups:auto, groups:F or kmeans:K (default: groups:auto)"
        echo ""
        echo "  Generation (used for chat inference):"
        echo "    --max-tokens N          (default 200)"
        echo "    --temperature F         (default 0.7)"
        echo "    --top-k N               (default 50)"
        echo "    --top-p F               (default 0.9)"
        echo "    --cache-type-k f16|f32|q8_0|q4_0 Inference KV K type (default f16; train ephemeral float)"
        echo "    --cache-type-v f16|f32|q8_0|q4_0 Inference KV V type (default f16)"
        echo "                               (4-bit cache: q8_0 keys, q4_0 values; q4_0 keys lose quality)"
        echo "    --schedule static|continuous  Inference KV layout (train ephemeral float + warn if continuous)"
        echo "    --kv-page-size N           page size when schedule=continuous (default 16; train no-op)"
        echo ""
        echo "  Backend:"
        echo "    --gpu                   use GPU when available (default)"
        echo "    --cpu                   use CPU only"
        echo "    --threads N                CPU matmul threads per JVM (default: all processors; env JUNO_THREADS)"
        echo "    --mmap-weights auto|on|off map the model file and read weights in place (default auto = on;"
        echo "                               off reads them into memory; env JUNO_MMAP_WEIGHTS)"
        echo "    --encoderGelu tanh|exact   GELU of the BERT encoders: tanh approximation (default) or exact"
        echo "                               (the activation the models were trained with; env JUNO_ENCODER_GELU)"
        echo "    --ggufRopeFix true|false   correct at load the rotary metadata of known defective files (default true;"
        echo "                               the public gte-multilingual-reranker-base; env JUNO_GGUF_ROPE_FIX)"
        echo ""
        echo "  JVM:"
        echo "    --heap SIZE             e.g. 4g 8g 16g  (default: derived from model size)"
        echo "                            LoRA loads the full model in one JVM."
        echo "                            Tip: use at least 2× the model file size."
        echo ""
        echo "  Profiling:"
        echo "    --jfr DURATION          Java Flight Recording e.g. 30s 5m 1h"
        echo "                            Programmatic recording (parity with local mode)."
        echo "                            On exit: extracts target/metrics/metrics.json and"
        echo "                            prints a JFR Metrics Summary (LoraTrainStep, …)."
        echo ""
        echo "  Logging:"
        echo "    --verbose / -v"
        echo ""
        echo "  REPL commands once inside:"
        echo "    /train <text>           Fine-tune on inline text"
        echo "    /train-file <path>      Fine-tune on a text file (default chunk 32; recommend 128)"
        echo "    /save                   Save adapter to --lora-path"
        echo "    /reset                  Reinitialise adapters (clears training)"
        echo "    /status                 Show adapter info and training stats"
        echo "    /merge-hint             How to bake weights into a new GGUF"
        echo "    Regular input           Chat with the current adapter applied"
        echo ""
        echo "  Environment overrides:"
        echo "    MODEL_PATH  LORA_PATH  LORA_RANK  LORA_ALPHA  LORA_LR  LORA_MAX_ITERS"
        echo "    LORA_LOSS_TARGET_TEXT  LORA_LOSS_TARGET_QA  LORA_STEPS (alias)"
        echo "    LORA_TARGETS  LORA_GRADIENT_ACCUMULATION  LORA_MAX_GRAD_NORM"
        echo "    LORA_LR_SCHEDULE  LORA_WARMUP_STEPS  LORA_MIN_LR  LORA_WEIGHT_DECAY"
        echo "    LORA_PLUS_RATIO  LORA_DROPOUT  LORA_SEED  LORA_VALIDATION_SPLIT"
        echo "    LORA_VALIDATION_PATIENCE  LORA_VALIDATION_MIN_DELTA"
        echo "    LORA_MODE  LORA_SCALING  LORA_INIT  LORA_CHUNK_TOKENS  LORA_MAX_TRAIN_TOKENS"
        echo "    LORA_TRAIN_DEVICE  LORA_MICROBATCH"
        echo "    MAX_TOKENS  TEMPERATURE  TOP_K  TOP_P  HEAP  USE_GPU"
        echo ""
        echo "  Examples:"
        echo "    $0 lora --model-path /models/tinyllama.gguf"
        echo "    $0 lora --model-path /models/tinyllama.gguf --lora-rank 16 --heap 8g"
        echo "    $0 lora --model-path /models/tinyllama.gguf --lora-path ./my.lora"
        echo "    MODEL_PATH=/models/tiny.gguf LORA_RANK=4 $0 lora"
        echo ""
        exit 0 ;;
      *) err "Unknown lora flag: $1.  Run: $0 lora --help" ;;
    esac
  done

  [[ -n "$model" || -n "$hf" ]] || err "Model path is required.\n  Usage: $0 lora --model-path /path/to/model.gguf\n     or: $0 lora --hf org/repo[:quant]\n     or: MODEL_PATH=/path/to/model.gguf $0 lora"
  [[ -z "$model" || -f "$model" ]] || err "Model file not found: $model"
  resolve_heap "$model"

  require_jar "$JUNO_PLAYER_JAR" "juno-player"
  check_java_version

  # Default alpha = rank when not explicitly set
  [[ -n "$lora_alpha" ]] || lora_alpha="$lora_rank"

  info "Starting LoRA fine-tuning REPL  (rank=${lora_rank}  alpha=${lora_alpha}  lr=${lora_lr}  max-iters=${lora_max_iters}  loss-target-text=${lora_loss_target_text}  heap=${heap}  gpu=${use_gpu}  os=${OS})"
  [[ -n "$lora_path" ]] && info "Adapter file: ${lora_path}"
  [[ "$verbose" == "true" ]] && warn "Verbose mode ON"
  echo ""

  local verbose_flag=""
  [[ "$verbose" == "true" ]] && verbose_flag="--verbose"

  local gpu_flag="--gpu"
  [[ "$use_gpu" == "false" ]] && gpu_flag="--cpu"
  prepend_cuda_bin_to_path_if_gpu "$use_gpu"

  local lora_path_flag=""
  [[ -n "$lora_path" ]] && lora_path_flag="--lora-path $lora_path"
  local profile_model_flag="" profile_duplicates_flag="" profile_clusters_flag=""
  [[ -n "$profile_model" ]] && profile_model_flag="--profile-model $profile_model"
  [[ -n "$profile_duplicates" ]] && profile_duplicates_flag="--profile-duplicates $profile_duplicates"
  [[ -n "$profile_clusters" ]] && profile_clusters_flag="--profile-clusters $profile_clusters"

  local health_flag=""
  if [[ "$health" == "true" ]]; then
    health_flag="--health --health-port ${health_port}"
    warn "Health sidecar enabled on :${health_port} — dashboard at http://localhost:${health_port}/"
  fi

  local jfr_arg=""
  if [[ -n "$jfr_duration" ]]; then
    jfr_arg="--jfr $jfr_duration"
    warn "JFR enabled — duration=${jfr_duration}  (programmatic recording, metrics auto-printed on exit)"
  fi
  local cache_type_k_arg=""
  [[ -n "$cache_type_k" ]] && cache_type_k_arg="--cache-type-k $cache_type_k"
  local cache_type_v_arg=""
  [[ -n "$cache_type_v" ]] && cache_type_v_arg="--cache-type-v $cache_type_v"
  local schedule_arg=""
  [[ -n "$schedule" ]] && schedule_arg="--schedule $schedule"
  local kv_page_size_arg=""
  [[ -n "$kv_page_size" ]] && kv_page_size_arg="--kv-page-size $kv_page_size"
  local model_arg=""
  [[ -n "$model" ]] && model_arg="--model-path $model"
  local hf_arg=""
  [[ -n "$hf" ]] && { hf_arg="--hf $hf"; warn "Resolving --hf ${hf} (download/cache may take a while)…"; }

  # shellcheck disable=SC2086
  exec "$JAVA" \
    "${JVM_BASE[@]}" \
    -Xms512m "-Xmx${heap}" \
    -jar "$JUNO_PLAYER_JAR" \
    ${model_arg} \
    ${hf_arg} \
    --lora \
    --lora-rank  "$lora_rank" \
    --lora-alpha "$lora_alpha" \
    --lora-lr    "$lora_lr" \
    --lora-max-iters "$lora_max_iters" \
    --lora-loss-target-text "$lora_loss_target_text" \
    --lora-loss-target-qa "$lora_loss_target_qa" \
    --lora-steps-qa "$lora_max_iters_qa" \
    --lora-early-stop "$lora_early_stop" \
    --lora-targets "$lora_targets" \
    --lora-gradient-accumulation "$lora_grad_accum" \
    --lora-max-grad-norm "$lora_max_grad_norm" \
    --lora-lr-schedule "$lora_lr_schedule" \
    --lora-warmup-steps "$lora_warmup_steps" \
    --lora-min-lr "$lora_min_lr" \
    --lora-weight-decay "$lora_weight_decay" \
    --lora-plus-ratio "$lora_plus_ratio" \
    --lora-dropout "$lora_dropout" \
    --lora-seed "$lora_seed" \
    --lora-validation-split "$lora_validation_split" \
    --lora-validation-patience "$lora_validation_patience" \
    --lora-validation-min-delta "$lora_validation_min_delta" \
    --lora-mode "$lora_mode" \
    --lora-scaling "$lora_scaling" \
    --lora-init "$lora_init" \
    --lora-chunk-tokens "$lora_chunk_tokens" \
    --lora-max-train-tokens "$lora_max_train_tokens" \
    --lora-train-device "$lora_train_device" \
    --lora-microbatch "$lora_microbatch" \
    --max-tokens  "$max_tokens" \
    --temperature "$temperature" \
    --top-k "$top_k" \
    --top-p "$top_p" \
    "$gpu_flag" \
    ${jfr_arg} \
    ${cache_type_k_arg} \
    ${cache_type_v_arg} \
    ${schedule_arg} \
    ${kv_page_size_arg} \
    ${lora_path_flag} \
    ${profile_model_flag} \
    ${profile_duplicates_flag} \
    ${profile_clusters_flag} \
    ${health_flag} \
    ${verbose_flag}
}

# ---------------------------------------------------------------------------
# live — ModelLiveRunner: 9 real-model smoke checks, exits 0/1
#        Use this as a quick regression check after any code change.
# ---------------------------------------------------------------------------
cmd_test() {
  local model="${MODEL_PATH:-}"
  local heap="${HEAP:-}"   # empty = derive from the model file, see resolve_heap
  local ptype="${PTYPE:-all}"
  local multi_turn_min=""
  local jfr_duration=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model-path)       model="$2";        shift 2 ;;
      --heap)             heap="$2";         shift 2 ;;
      --pType | --ptype)  ptype="$2";        shift 2 ;;
      --multi-turn-min-prompt-tokens) multi_turn_min="$2"; shift 2 ;;
      --jfr)              jfr_duration="$2"; shift 2 ;;
      --help)
        echo ""
        echo "  Usage: $0 test --model-path /path/to/model.gguf [flags]"
        echo "     or: MODEL_PATH=/path/to/model.gguf $0 test [flags]"
        echo "     or: $0 test /path/to/model.gguf"
        echo ""
        echo "  Runs ModelLiveRunner — 9 automated real-model checks:"
        echo "    Pipeline-parallel (tests 1-6):"
        echo "    1. hello greeting coherence"
        echo "    2. no raw SentencePiece ▁ markers in output"
        echo "    3. question response is non-empty"
        echo "    4. greedy sampling is deterministic (temperature=0)"
        echo "    5. multi-turn conversation accumulates context (at least 21 prompt tokens;"
        echo "       --multi-turn-min-prompt-tokens changes the bar)"
        echo "    6. FLOAT16 pipeline produces non-empty output"
        echo "    Tensor-parallel (tests 7-8):"
        echo "    7. tensor-parallel generation via AllReduce (3-node cluster)"
        echo "    8. tensor-parallel greedy determinism"
        echo "    In-process (test 9, every --pType; on the GPU when one is present):"
        echo "    9. a 512-token prompt prefilled as one window (static schedule), in 32-token"
        echo "       chunks (continuous schedule) and one token at a time gives the same first token"
        echo ""
        echo "  Exits 0 if all pass, 1 if any fail or the model cannot be loaded."
        echo ""
        echo "  Required:"
        echo "    --model-path PATH  or  MODEL_PATH env var  or  positional arg"
        echo ""
        echo "  Parallelism:"
        echo "    --pType pipeline|tensor|all  filter which cluster tests to run"
        echo "                                 (default: all — runs both suites)"
        echo ""
        echo "  Checks:"
        echo "    --multi-turn-min-prompt-tokens N  fewest prompt tokens check 5 accepts"
        echo "                                      (default 21; a compact chat format such as"
        echo "                                      DeepSeek-R1's takes 20)"
        echo ""
        echo "  JVM:"
        echo "    --heap SIZE        e.g. 4g 8g 16g  (default: derived from model size)"
        echo "    --jfr DURATION     Enable Java Flight Recording for DURATION"
        echo "                       e.g. 5m 30s 1h — writes juno-<timestamp>.jfr"
        echo ""
        exit 0 ;;
      # positional model path
      *)
        if [[ -z "$model" && -f "$1" ]]; then
          model="$1"; shift
        else
          err "Unknown test flag: $1.  Run: $0 test --help"
        fi ;;
    esac
  done

  [[ -n "$model" ]] || err "Model path is required.\n  Usage: MODEL_PATH=/path/to/model.gguf $0 test\n     or: $0 test /path/to/model.gguf\n     or: $0 test --model-path /path/to/model.gguf"
  [[ -f "$model" ]] || err "Model file not found: $model"

  require_jar "$LIVE_JAR" "juno-master"
  check_java_version

  resolve_heap "$model"
  info "Running ModelLiveRunner  (model=$(basename "$model")  pType=${ptype}  heap=${heap}  os=${OS})"
  echo ""

  local jfr_flag=""
  if [[ -n "$jfr_duration" ]]; then
    local model_name model_stem
    model_name="$(basename "$model")"
    model_stem="${model_name%.*}"
    local jfr_file="juno-${model_stem}-$(date +%Y%m%d-%H%M%S).jfr"
    local jfr_settings="$JUNO_JFR_SETTINGS"
    if [[ ! -r "$jfr_settings" ]]; then
      warn "JFR settings file not readable: ${jfr_settings} — falling back to the JDK default settings."
      warn "This run is not comparable with one taken under the Juno settings."
      jfr_settings="default"
    fi
    jfr_flag="-XX:StartFlightRecording=duration=${jfr_duration},filename=${jfr_file},settings=${jfr_settings},dumponexit=true"
    warn "JFR enabled — duration=${jfr_duration}  output=${jfr_file}  settings=$(basename "$jfr_settings")"
  fi

  exec "$JAVA" \
    "${JVM_BASE[@]}" \
    -Xms512m "-Xmx${heap}" \
    "-DpType=${ptype}" \
    ${multi_turn_min:+"-Djuno.live.multiTurnMinPromptTokens=${multi_turn_min}"} \
    "-Djuno.node.heap=${heap}" \
    ${jfr_flag:+"$jfr_flag"} \
    -cp "$LIVE_JAR" cab.ml.juno.master.ModelLiveRunner \
    "$model"
}

# ---------------------------------------------------------------------------
# gguf-info — dump a GGUF file's full metadata and tensor layout
#             Use this to see a model/mmproj's real architecture (projector
#             type, tensor names/shapes, quantisation) instead of guessing
#             from partial log lines or a Hugging Face model card.
# ---------------------------------------------------------------------------
cmd_gguf_info() {
  local model=""
  local mmproj=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model-path)  model="$2";  shift 2 ;;
      --mmproj-path) mmproj="$2"; shift 2 ;;
      --help|-h)
        echo ""
        echo "  Usage: $0 gguf-info --model-path /path/to/model.gguf [--mmproj-path /path/to/mmproj.gguf]"
        echo "     or: $0 gguf-info /path/to/model.gguf [/path/to/mmproj.gguf]"
        echo ""
        echo "  Dumps a GGUF file's full metadata (all keys, alphabetical) and full"
        echo "  tensor list (name, shape, quantisation type, declaration order) as"
        echo "  plain text — paste the output directly for architecture review."
        echo ""
        echo "  Example:"
        echo "    $0 gguf-info --model-path /models/llava-v1.5-7b-Q4_K.gguf \\"
        echo "                 --mmproj-path /models/llava-v1.5-7b-mmproj-Q4_0.gguf"
        echo ""
        exit 0 ;;
      *)
        if [[ -z "$model" ]]; then
          model="$1"; shift
        elif [[ -z "$mmproj" ]]; then
          mmproj="$1"; shift
        else
          err "Unknown gguf-info argument: $1.  Run: $0 gguf-info --help"
        fi ;;
    esac
  done

  [[ -n "$model" ]] || err "Model path is required.\n  Usage: $0 gguf-info --model-path /path/to/model.gguf [--mmproj-path /path/to/mmproj.gguf]"
  [[ -f "$model" ]] || err "Model file not found: $model"
  [[ -z "$mmproj" || -f "$mmproj" ]] || err "mmproj file not found: $mmproj"

  shopt -s nullglob
  local candidates=( "$JUNO_PLAYER_JAR" "$DIR/juno-player/target/"juno-player-*-shaded.jar "$DIR/juno-player/target/juno-player.jar" )
  shopt -u nullglob
  local juno_player_jar=""
  for f in "${candidates[@]}"; do
    [[ -f "$f" ]] || continue
    juno_player_jar="$f"
    break
  done
  [[ -n "$juno_player_jar" ]] || err "juno-player jar not found — build first with: mvn clean package -DskipTests"

  "$JAVA" -cp "$juno_player_jar" cab.ml.juno.player.GgufInfoMain "$model" ${mmproj:+"$mmproj"}
}

# ret-eval — score retrieval modes on your documents with questions of known answer
#            (RetrievalEvalMain in the retrieval module; it parses its own flags)
# ---------------------------------------------------------------------------
cmd_ret_eval() {
  shopt -s nullglob
  local candidates=( "$JUNO_PLAYER_JAR" "$DIR/juno-player/target/"juno-player-*-shaded.jar )
  local retrieval_candidates=( "$DIR/retrieval/target/retrieval-${JUNO_VERSION}.jar" "$DIR/retrieval/target/"retrieval-*.jar )
  shopt -u nullglob
  local juno_player_jar="" retrieval_jar=""
  for f in "${candidates[@]}"; do [[ -f "$f" ]] && { juno_player_jar="$f"; break; }; done
  for f in "${retrieval_candidates[@]}"; do
    case "$f" in *-tests.jar|*-sources.jar|*-javadoc.jar) continue ;; esac
    [[ -f "$f" ]] && { retrieval_jar="$f"; break; }
  done
  [[ -n "$juno_player_jar" ]] || err "juno-player jar not found — build first with: mvn clean package -DskipTests"
  [[ -n "$retrieval_jar" ]] || err "retrieval jar not found — build first with: mvn clean package -DskipTests"

  "$JAVA" "${JVM_BASE[@]}" -cp "$juno_player_jar:$retrieval_jar" cab.ml.juno.retrieval.eval.RetrievalEvalMain "$@"
}

# ── Health server ─────────────────────────────────────────────────────────────
# health — standalone health-monitor HTTP server (no model required)
# Accepts node health probes via POST /health/probe and exposes a cluster
# overview via GET /health and per-node circuit states via GET /health/circuits.
cmd_health() {
  local port="${HEALTH_PORT:-8081}"
  local stale_ms="${HEALTH_STALE_MS:-15000}"
  local warn="${HEALTH_WARN:-0.90}"
  local critical="${HEALTH_CRITICAL:-0.98}"
  local heap="${HEAP:-512m}"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --port)       port="$2";     shift 2 ;;
      --stale-ms)   stale_ms="$2"; shift 2 ;;
      --warn)       warn="$2";     shift 2 ;;
      --critical)   critical="$2"; shift 2 ;;
      --heap)       heap="$2";     shift 2 ;;
      --help)
        echo ""
        echo "  Usage: $0 health [flags]"
        echo ""
        echo "  Starts the Juno health-monitor HTTP server."
        echo "  No model file required.  Nodes push probes; the coordinator polls."
        echo ""
        echo "  API:"
        echo "    POST /health/probe           Accept a NodeHealth snapshot"
        echo "    GET  /health                 Cluster overview (status + all nodes)"
        echo "    GET  /health/nodes/{nodeId}  Single-node detail"
        echo "    GET  /health/circuits        Per-node circuit-breaker states"
        echo ""
        echo "  Flags:"
        echo "    --port N          HTTP listen port                (default: 8081)"
        echo "    --stale-ms N      ms before a node is stale       (default: 15000)"
        echo "    --warn F          VRAM warning threshold 0-1      (default: 0.90)"
        echo "    --critical F      VRAM critical threshold 0-1     (default: 0.98)"
        echo "    --heap SIZE       JVM heap e.g. 256m 512m 1g      (default: 512m)"
        echo ""
        echo "  Environment variable equivalents:"
        echo "    HEALTH_PORT  HEALTH_STALE_MS  HEALTH_WARN  HEALTH_CRITICAL  HEAP"
        echo ""
        echo "  Examples:"
        echo "    $0 health"
        echo "    $0 health --port 9090 --stale-ms 30000"
        echo "    HEALTH_PORT=9090 $0 health"
        echo ""
        exit 0 ;;
      *) err "Unknown health flag: $1.  Run: $0 health --help" ;;
    esac
  done

  require_jar "$HEALTH_JAR" "juno-health"
  check_java_version

  info "Starting Juno health server  (port=${port}  stale_ms=${stale_ms}  warn=${warn}  critical=${critical}  heap=${heap}  os=${OS})"
  echo ""

  exec "$JAVA" \
    "${JVM_BASE[@]}" \
    -Xms64m "-Xmx${heap}" \
    -jar "$HEALTH_JAR" \
    --port     "$port" \
    --stale-ms "$stale_ms" \
    --warn     "$warn" \
    --critical "$critical"
}

# ── Usage ─────────────────────────────────────────────────────────────────────
usage() {
  echo ""
  echo -e "${CYAN}juno runtime launcher${NC}  (no Maven — uses pre-built jars)"
  echo -e "  OS detected: ${DIM}${OS}${NC}"
  echo -e "  Java:        ${DIM}${JAVA}${NC}"
  echo -e "  juno-player jar:  ${DIM}${JUNO_PLAYER_JAR}${NC}"
  echo -e "  juno-master jar: ${DIM}${LIVE_JAR}${NC}"
  echo -e "  health jar:  ${DIM}${HEALTH_JAR}${NC}"
  echo ""
  echo "  Build jars first (one time):"
  echo "    mvn clean package -DskipTests"
  echo ""
  echo -e "  ${GREEN}$0${NC} --model-path PATH           3-node cluster + REPL  ${DIM}(default, forked JVM nodes)${NC}"
  echo    "  $0 cluster --help                  all cluster flags  (cluster keyword still works)"
  echo ""
  echo -e "  ${GREEN}$0 local${NC} --model-path PATH      in-process REPL  (single JVM, fast startup)"
  echo    "  $0 local --help                    all local flags"
  echo -e "  ${GREEN}$0 lora${NC} --model-path PATH       LoRA fine-tuning REPL  (single JVM, adapter separate)"
  echo    "  $0 lora --help                     all lora flags + REPL command reference"
  echo ""
  echo -e "  ${GREEN}$0 test${NC} --model-path PATH       8 real-model smoke checks, exits 0/1"
  echo    "  $0 test /path/to/model.gguf        model as positional arg"
  echo    "  $0 test --pType tensor             tensor-parallel checks only"
  echo    "  $0 test --help                     all test flags"
  echo ""
  echo -e "  ${GREEN}$0 health${NC}                        standalone health-monitor HTTP server"
  echo    "  $0 health --port 9090              listen on a custom port (default 8081)"
  echo    "  $0 health --help                   all health flags + API reference"
  echo ""
  echo -e "  ${GREEN}$0 gguf-info${NC} --model-path PATH   dump a GGUF's full metadata + tensor layout"
  echo    "  $0 gguf-info model.gguf mmproj.gguf   positional args also work"
  echo ""
  echo -e "  ${GREEN}$0 ret-eval${NC} --docs DIR --questions FILE   score retrieval modes, write report.html"
  echo    "  $0 ret-eval --help                 all ret-eval flags and the question format"
  echo ""
  echo -e "  ${GREEN}$0 lora-import${NC} --gguf FILE --out x.lora   convert a GGUF LoRA adapter to .lora v2"
  echo    "  $0 lora-import --help              all lora-import flags"
  echo ""
  echo -e "  ${GREEN}$0 quantize${NC} --model-path PATH --type TYPE   quantized copy of an F32/F16/BF16 GGUF"
  echo    "  $0 quantize --help                 all quantize flags and the per-tensor rules"
  echo ""
  echo "  Flags common to default (cluster), local, and lora:"
  echo "    --pType pipeline|tensor        parallelism type         (default pipeline)"
  echo "    --dtype FLOAT32|FLOAT16|INT8   activation wire format   (default FLOAT16)"
  echo "    --byteOrder BE|LE              activation codec endianness (default BE)"
  echo "    --float16 / --fp16             shorthand"
  echo "    --float32                      lossless reference / debug"
  echo "    --int8                         maximum compression"
  echo "    --max-tokens N                 max tokens per response  (default 200)"
  echo "    --temperature F                sampling temperature      (default 0.7)"
  echo "    --top-k N                      top-K sampling cutoff     (default 50, 0=disabled)"
  echo "    --top-p F                      top-p nucleus sampling    (default 0.9, 0=disabled)"
  echo "    --grammar-file PATH            GBNF constrained decoding (cluster/local; env JUNO_GRAMMAR_FILE)"
  echo "    --json-schema-file PATH        JSON Schema subset (cluster/local; env JUNO_JSON_SCHEMA_FILE)"
  echo "    --heap SIZE                    JVM heap e.g. 4g 8g      (default: from model size)"
  echo "    --jfr DURATION                 Java Flight Recording     e.g. 5m 30s 1h"
  echo "    --gpu                          use GPU when available (default)"
  echo "    --cpu                          use CPU only"
  echo "    --threads N                CPU matmul threads per JVM (default: all processors; env JUNO_THREADS)"
  echo "    --verbose / -v                 show gRPC / node logs"
  echo ""
  echo "  local only:"
  echo "    --nodes N                      in-process shard count   (default 3)"
  echo ""
  echo "  lora only:"
  echo "    --lora-path PATH               adapter checkpoint file  (default <model>.lora)"
  echo "    --lora-rank N                  low-rank dimension       (default 8)"
  echo "    --lora-alpha F                 alpha scaling            (default = rank)"
  echo "    --lora-lr F                    Adam learning rate       (default 1e-4)"
  echo "    --lora-max-iters N             Max training passes      (default 50)"
  echo "    --lora-loss-target-text F      /train loss target       (default 1.8)"
  echo "    --lora-loss-target-qa F        /train-qa loss target    (default 0.5)"
  echo "    --lora-steps N                 Alias for --lora-max-iters"
  echo "    --lora-early-stop F            Overfit guard            (default 0.25)"
  echo "    --lora-targets SPEC            qv | all | comma keys    (default qv)"
  echo "    --lora-gradient-accumulation N chunks per update        (default 1)"
  echo "    --lora-max-grad-norm F         global grad clip         (default 1.0)"
  echo "    --lora-lr-schedule M           constant|cosine          (default constant)"
  echo "    --lora-warmup-steps N          cosine warmup updates    (default 0)"
  echo "    --lora-min-lr F                cosine floor LR          (default 0)"
  echo "    --lora-weight-decay F          AdamW A-only decay       (default 0.01)"
  echo "    --lora-plus-ratio F            B/A LR ratio             (default 1.0)"
  echo "    --lora-dropout F               train-only dropout       (default 0)"
  echo "    --lora-seed N                  RNG seed                 (default 42)"
  echo "    --lora-validation-split F      held-out fraction        (default 0)"
  echo "    --lora-validation-patience N   early-stop patience      (default 0)"
  echo "    --lora-validation-min-delta F  min val improvement      (default 0)"
  echo "    --lora-chunk-tokens N          BPTT window              (default 32; recommend 128 for files)"
  echo "    --lora-max-train-tokens N      supervised token cap     (default 0=unlimited)"
  echo "    --lora-train-device auto|gpu|cpu  LoRA MatVec            (default auto; gpu fails closed)"
  echo "    --lora-microbatch N            frozen GEMM width 1..128 (default 8; 1=FP16 sequential)"
  echo "    --profile-model ID|PATH        embedding model: dataset report, adapter profile (default off)"
  echo "    --profile-duplicates M         cosine:F | top:K         (default cosine:0.95)"
  echo "    --profile-clusters M           groups:auto | groups:F | kmeans:K (default groups:auto)"
  echo ""
  echo "  Environment overrides (equivalent to their flag counterparts):"
  echo "    MODEL_PATH  DTYPE  PTYPE  MAX_TOKENS  TEMPERATURE  TOP_K  TOP_P  HEAP  NODES  USE_GPU"
  echo "    JUNO_GRAMMAR_FILE  JUNO_JSON_SCHEMA_FILE"
  echo "    LORA_PATH  LORA_RANK  LORA_ALPHA  LORA_LR  LORA_MAX_ITERS  LORA_LOSS_TARGET_TEXT"
  echo "    LORA_TARGETS  LORA_GRADIENT_ACCUMULATION  LORA_MAX_GRAD_NORM"
  echo ""
  echo "  Examples:"
  echo "    MODEL_PATH=/models/tiny.gguf $0               # default = cluster (pipeline)"
  echo "    MODEL_PATH=/models/tiny.gguf $0 --pType tensor # tensor-parallel cluster"
  echo "    MODEL_PATH=/models/tiny.gguf $0 --float32 --heap 8g --verbose"
  echo "    MODEL_PATH=/models/tiny.gguf $0 local --temperature 0.3 --max-tokens 512"
  echo "    MODEL_PATH=/models/tiny.gguf $0 local --nodes 1"
  echo "    MODEL_PATH=/models/tiny.gguf $0 lora"
  echo "    MODEL_PATH=/models/tiny.gguf $0 lora --lora-rank 16 --lora-max-iters 100 --heap 8g"
  echo "    MODEL_PATH=/models/tiny.gguf $0 lora --lora-path ./finetune.lora"
  echo "    MODEL_PATH=/models/tiny.gguf $0 test"
  echo "    $0 test /models/tiny.gguf --heap 8g"
  echo "    MODEL_PATH=/models/tiny.gguf $0 --health                    # cluster + health sidecar on :8081"
  echo "    MODEL_PATH=/models/tiny.gguf $0 local --health --health-port 9090"
  echo "    $0 health --port 8081                                        # standalone health server"
  echo ""
  echo "  Custom Java:"
  echo "    JAVA_HOME=/path/to/jdk $0 cluster --model-path /models/tiny.gguf"
  echo ""
}

# ---------------------------------------------------------------------------
# merge — bake a .lora adapter into a new standalone GGUF
# ---------------------------------------------------------------------------
cmd_merge() {
  local model="${MODEL_PATH:-}"
  local lora=""
  local output=""
  local heap="${HEAP:-}"   # empty = derive from the model file, see resolve_heap
  local use_gpu="${JUNO_USE_GPU:-false}"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model-path) model="$2";  shift 2 ;;
      --lora-path)  lora="$2";   shift 2 ;;
      --output)     output="$2"; shift 2 ;;
      --heap)       heap="$2";   shift 2 ;;
      --help|-h)
        echo ""
        echo "  Usage: $0 merge --model-path /path/to/model.gguf [options]"
        echo ""
        echo "  Options:"
        echo "    --model-path PATH    Source GGUF or llamafile (required)"
        echo "    --lora-path PATH     Trained .lora checkpoint (default: <model>.lora)"
        echo "    --output PATH        Output GGUF path (default: <model>-merged.gguf)"
        echo "    --heap SIZE          JVM heap, e.g. 4g (default: derived from model size)"
        echo ""
        echo "  Example:"
        echo "    $0 merge --model-path /models/tinyllama.gguf"
        echo "    $0 merge --model-path /models/tinyllama.gguf --lora-path ./my.lora --output ./merged.gguf"
        echo ""
        return 0
        ;;
      *) err "Unknown merge flag: $1.  Run: $0 merge --help" ;;
    esac
  done

  [[ -n "$model" ]] || err "Model path is required.\n  Usage: $0 merge --model-path /path/to/model.gguf\n     or: MODEL_PATH=/path/to/model.gguf $0 merge"

  shopt -s nullglob
  local candidates=( "$JUNO_PLAYER_JAR" "$DIR/juno-player/target/"juno-player-*-shaded.jar "$DIR/juno-player/target/juno-player.jar" )
  shopt -u nullglob
  local juno_player_jar=""
  for f in "${candidates[@]}"; do
    [[ -f "$f" ]] || continue
    juno_player_jar="$f"
    break
  done
  [[ -n "$juno_player_jar" ]] || err "juno-player jar not found — build first with: mvn clean package -DskipTests"

  prepend_cuda_bin_to_path_if_gpu "$use_gpu"

  resolve_heap "$model"
  info "Starting LoRA merge  (heap=${heap})"

  "$JAVA" -Xmx${heap} \
    -cp "$juno_player_jar" \
    cab.ml.juno.player.LoraMergeMain \
    ${model:+--model-path "$model"} \
    ${lora:+--lora-path  "$lora"} \
    ${output:+--output   "$output"}
}

# ---------------------------------------------------------------------------
# quantize — write a quantized copy of an F32, F16 or BF16 GGUF
# ---------------------------------------------------------------------------
cmd_quantize() {
  local model="${MODEL_PATH:-}"
  local qtype=""
  local output=""
  local heap="${HEAP:-4g}"   # the source is read through a mapping, one chunk of rows at a time

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model-path) model="$2";  shift 2 ;;
      --type)       qtype="$2";  shift 2 ;;
      --output)     output="$2"; shift 2 ;;
      --heap)       heap="$2";   shift 2 ;;
      --help|-h)
        echo ""
        echo "  Usage: $0 quantize --model-path /path/to/model-f16.gguf --type TYPE [options]"
        echo ""
        echo "  Options:"
        echo "    --model-path PATH    Source GGUF or llamafile with F32, F16 or BF16 weights (required)"
        echo "    --type TYPE          Q8_0, Q6_K, Q5_1, Q5_K, Q5_0, Q4_1, Q4_K, Q4_0, Q3_K or Q2_K (required)"
        echo "    --output PATH        Output GGUF path (default: <model>-<TYPE>.gguf); never the model file"
        echo "    --heap SIZE          JVM heap, e.g. 4g (default: 4g)"
        echo ""
        echo "  Every tensor of two or more dimensions is encoded to TYPE, except:"
        echo "    - the output projection gets Q6_K when TYPE has fewer bits per weight;"
        echo "    - Q2_K writes the attention value and output and the feed-forward matrices"
        echo "      in Q3_K, as published Q2_K files do (a small model is unusable otherwise);"
        echo "    - a row length that is not a multiple of 256 takes a 32-weight format"
        echo "      (Q2_K, Q3_K -> Q4_0; Q4_K -> Q5_0; Q5_K -> Q5_1; Q6_K -> Q8_0), and one"
        echo "      that is not a multiple of 32 keeps its type;"
        echo "    - one-dimensional tensors and expert routers keep their type."
        echo "  IQ formats are read but not written (they need importance data). A source"
        echo "  whose weights are already quantized is refused."
        echo ""
        echo "  Example:"
        echo "    $0 quantize --model-path /models/tinyllama-f16.gguf --type Q4_K"
        echo ""
        return 0
        ;;
      *) err "Unknown quantize flag: $1.  Run: $0 quantize --help" ;;
    esac
  done

  [[ -n "$model" ]] || err "Model path is required.\n  Usage: $0 quantize --model-path /path/to/model-f16.gguf --type TYPE"
  [[ -n "$qtype" ]] || err "Quantization type is required.\n  Usage: $0 quantize --model-path /path/to/model-f16.gguf --type TYPE"

  shopt -s nullglob
  local candidates=( "$DIR/juno-player/target/"juno-player-*-shaded.jar "$DIR/juno-player/target/juno-player.jar" )
  shopt -u nullglob
  local juno_player_jar=""
  for f in "${candidates[@]}"; do
    [[ -f "$f" ]] || continue
    juno_player_jar="$f"
    break
  done
  [[ -n "$juno_player_jar" ]] || err "juno-player jar not found — build first with: mvn clean package -DskipTests"

  info "Starting quantize  (heap=${heap})"

  "$JAVA" -Xmx${heap} \
    -cp "$juno_player_jar" \
    cab.ml.juno.player.QuantizeMain \
    ${model:+--model-path "$model"} \
    ${qtype:+--type       "$qtype"} \
    ${output:+--output    "$output"}
}

# ---------------------------------------------------------------------------
# lora-import — convert a GGUF LoRA adapter into a Juno .lora v2 checkpoint
# ---------------------------------------------------------------------------
cmd_lora_import() {
  local gguf=""
  local out=""
  local alpha=""
  local heap="${HEAP:-}"   # empty = derive from the model file, see resolve_heap

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gguf)  gguf="$2";  shift 2 ;;
      --out)   out="$2";   shift 2 ;;
      --alpha) alpha="$2"; shift 2 ;;
      --heap)  heap="$2";  shift 2 ;;
      --help|-h)
        echo ""
        echo "  Usage: $0 lora-import --gguf adapter.gguf --out x.lora [options]"
        echo ""
        echo "  Options:"
        echo "    --gguf PATH    Source GGUF LoRA adapter (required)"
        echo "    --out PATH     Destination .lora v2 checkpoint (required)"
        echo "    --alpha N      Override alpha for every imported adapter (default:"
        echo "                   GGUF metadata if present, else alpha == rank)"
        echo "    --heap SIZE    JVM heap, e.g. 4g (default: derived from model size)"
        echo ""
        echo "  Example:"
        echo "    $0 lora-import --gguf hub-adapter.gguf --out hub-adapter.lora"
        echo ""
        return 0
        ;;
      *) err "Unknown lora-import flag: $1.  Run: $0 lora-import --help" ;;
    esac
  done

  [[ -n "$gguf" ]] || err "GGUF adapter path is required.\n  Usage: $0 lora-import --gguf adapter.gguf --out x.lora"
  [[ -n "$out" ]] || err "Output .lora path is required.\n  Usage: $0 lora-import --gguf adapter.gguf --out x.lora"

  shopt -s nullglob
  local candidates=( "$JUNO_PLAYER_JAR" "$DIR/juno-player/target/"juno-player-*-shaded.jar "$DIR/juno-player/target/juno-player.jar" )
  shopt -u nullglob
  local juno_player_jar=""
  for f in "${candidates[@]}"; do
    [[ -f "$f" ]] || continue
    juno_player_jar="$f"
    break
  done
  [[ -n "$juno_player_jar" ]] || err "juno-player jar not found — build first with: mvn clean package -DskipTests"

  resolve_heap "$gguf"
  info "Importing GGUF LoRA adapter  (heap=${heap})"

  "$JAVA" -Xmx${heap} \
    -cp "$juno_player_jar" \
    cab.ml.juno.player.LoraImportMain \
    ${gguf:+--gguf  "$gguf"} \
    ${out:+--out   "$out"} \
    ${alpha:+--alpha "$alpha"}
}

# ── Dispatch ──────────────────────────────────────────────────────────────────
CMD="${1:-}"
shift || true

case "$CMD" in
  local)        cmd_local        "$@" ;;
  lora)         cmd_lora         "$@" ;;
  merge)        cmd_merge        "$@" ;;
  quantize)     cmd_quantize     "$@" ;;
  lora-import)  cmd_lora_import  "$@" ;;
  gguf-info)    cmd_gguf_info    "$@" ;;
  ret-eval)     cmd_ret_eval     "$@" ;;
  test)         cmd_test         "$@" ;;
  health)       cmd_health       "$@" ;;
  cluster)      cmd_cluster      "$@" ;;
  *)            cmd_cluster ${CMD:+"$CMD"} "$@" ;;
esac
