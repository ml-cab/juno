@echo off
setlocal EnableDelayedExpansion

rem juno - Windows runtime launcher (no Maven required)
rem Uses pre-built shade jars from target/.
rem Build first: mvn clean package -DskipTests
rem Requires: JDK 25+   Mirrors: scripts/run.sh
rem
rem Kept at parity with run.sh by hand: every subcommand, every flag and every
rem option run.sh passes to Java is repeated here. juno-player's
rem LauncherParityTest reads both scripts and fails when they differ.

rem Step up from scripts\ to project root
set "DIR=%~dp0"
if "%DIR:~-1%"=="\" set "DIR=%DIR:~0,-1%"
for %%I in ("%DIR%\..") do set "DIR=%%~fI"

rem The one JFR settings file every Juno recording is taken under, so two runs
rem differ by the code under test and not by their instrumentation overhead.
if not defined JUNO_JFR_SETTINGS set "JUNO_JFR_SETTINGS=%DIR%\metrics\src\main\resources\juno-metrics.jfc"

rem Read project version from root pom.xml
set "JUNO_VERSION="
for /f "usebackq tokens=3 delims=<>" %%V in (`findstr /r "<version>[0-9]" "%DIR%\pom.xml"`) do if not defined JUNO_VERSION set "JUNO_VERSION=%%V"
if "%JUNO_VERSION%"=="" set "JUNO_VERSION=0.1.0"
set "JUNO_PLAYER_JAR=%DIR%\juno-player\target\juno-player-%JUNO_VERSION%-shaded.jar"
rem The shaded jars, as run.sh runs them: juno-master-%JUNO_VERSION%.jar is the
rem thin one, without its dependencies.
set "LIVE_JAR=%DIR%\juno-master\target\juno-master.jar"
set "HEALTH_JAR=%DIR%\health\target\juno-health.jar"

rem UTF-8 code page, so the console shows the UTF-8 text Juno writes. Colours
rem need no setting: the Java entry points turn on virtual-terminal output for
rem their own console handles (AnsiSupport), and nothing is written to the
rem registry.
chcp 65001 >nul 2>&1

call :find_java
if errorlevel 1 exit /b 1

call :check_java_version
if errorlevel 1 exit /b 1
rem --add-modules jdk.incubator.vector: Vector API is still incubating as of
rem JDK 25/26 (JEP 508 / JEP 529) -- required at run time for the SIMD CPU
rem quantized-matmul kernels (VectorQuantKernels). Falls back to scalar
rem automatically if absent, so this is a performance flag, not a correctness
rem requirement.
set "JVM_BASE=--enable-preview --enable-native-access=ALL-UNNAMED --add-opens java.base/java.lang=ALL-UNNAMED --add-opens java.base/java.nio=ALL-UNNAMED --add-modules jdk.incubator.vector -XX:+UseG1GC -XX:+AlwaysPreTouch -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 -Dstderr.encoding=UTF-8"
rem JUNO_JVM_OPTS: optional, space-separated extra JVM arguments appended to
rem every java invocation below. Exists for one-off experiments that
rem shouldn't need a dedicated CLI flag or a script edit, e.g.:
rem   set JUNO_JVM_OPTS=-XX:+UseZGC
rem   juno.bat local --model-path ...
rem to override SimdThreadPool's row-parallel pool size (see node's
rem SimdThreadPool.java for what that controls).
if defined JUNO_JVM_OPTS set "JVM_BASE=%JVM_BASE% %JUNO_JVM_OPTS%"
if "%~1"=="" goto :usage
if /i "%~1"=="cluster" ( shift & goto :cluster )
if /i "%~1"=="local"   ( shift & goto :local )
if /i "%~1"=="lora"    ( shift & goto :lora )
if /i "%~1"=="test"    ( shift & goto :test )
if /i "%~1"=="merge"   ( shift & goto :merge )
if /i "%~1"=="quantize" ( shift & goto :quantize )
if /i "%~1"=="lora-import" ( shift & goto :lora_import )
if /i "%~1"=="gguf-info" ( shift & goto :gguf_info )
if /i "%~1"=="ret-eval"  ( shift & goto :ret_eval )
if /i "%~1"=="health"    ( shift & goto :health )
goto :cluster

rem ============================================================================
rem  Helper: prepend CUDA bin to PATH if GPU mode and CUDA available
rem ============================================================================
rem --------------------------------------------------------------------------
rem  heap_for_model - size the JVM heap from the model file
rem --------------------------------------------------------------------------
rem Juno reads GGUF weights into native memory that counts against the JVM's
rem direct-memory limit, which defaults to -Xmx, so the whole model has to fit
rem in -Xmx. A fixed default caps the model size a command can open at all, and
rem the failure is an OutOfMemoryError naming some tensor rather than the heap.
rem Formula: file size x1.5 plus 2 GiB headroom, clamped to 4g..48g -- the same
rem one run.sh and the performance-comparison harness use, so every launcher
rem gives the same model the same heap. The arithmetic runs in units of 1000
rem bytes because set /a is 32-bit and a large model overflows it.
:heap_for_model
if not "%HEAP%"=="" goto :eof
set "HEAP=4g"
if "%~1"=="" goto :eof
if not exist "%~1" goto :eof
set "_HFM_BYTES="
for %%I in ("%~1") do set "_HFM_BYTES=%%~zI"
if "%_HFM_BYTES%"=="" goto :eof
set "_HFM_K=%_HFM_BYTES:~0,-3%"
if "%_HFM_K%"=="" set "_HFM_K=1"
set /a _HFM_G=(_HFM_K * 3 / 2 + 2 * 1073742 + 1073741) / 1073742
if %_HFM_G% LSS 4 set "_HFM_G=4"
if %_HFM_G% GTR 48 set "_HFM_G=48"
set "HEAP=%_HFM_G%g"
echo [INFO] heap=%HEAP% derived from model size (override with --heap SIZE or HEAP=SIZE)
goto :eof

rem The CUDA toolkit's DLL folders go on PATH, where Juno looks for the CUDA
rem runtime and cuBLAS first (it also looks under CUDA_PATH itself; CUDA_HOME
rem and the default location reach it only this way). The toolkit is CUDA_PATH,
rem else CUDA_HOME, else the last version folder under the installer's default
rem location; bin\x64 holds the DLLs in the 13.x layout, bin in the 12.x one.
:prepend_cuda_path
if /i "%USE_GPU%"=="false" exit /b 0
set "_CUDA_ROOT="
if not "%CUDA_PATH%"=="" if exist "%CUDA_PATH%\bin" set "_CUDA_ROOT=%CUDA_PATH%"
if "!_CUDA_ROOT!"=="" if not "%CUDA_HOME%"=="" if exist "%CUDA_HOME%\bin" set "_CUDA_ROOT=%CUDA_HOME%"
if "!_CUDA_ROOT!"=="" for /f "delims=" %%v in ('dir /b /ad "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do set "_CUDA_ROOT=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%v"
if "!_CUDA_ROOT!"=="" exit /b 0
set "PATH=!_CUDA_ROOT!\bin;!PATH!"
if exist "!_CUDA_ROOT!\bin\x64" set "PATH=!_CUDA_ROOT!\bin\x64;!PATH!"
exit /b 0

rem --------------------------------------------------------------------------
rem  use_gpu_from_env - the GPU default, from USE_GPU as run.sh reads it
rem --------------------------------------------------------------------------
rem false, 0 or no turn the GPU off; anything else, or nothing, leaves it on.
rem USE_GPU_ENV, the name this launcher read before, is read when USE_GPU is
rem not set.
:use_gpu_from_env
set "_USE_GPU_IN=%USE_GPU%"
if "%_USE_GPU_IN%"=="" set "_USE_GPU_IN=%USE_GPU_ENV%"
set "USE_GPU=true"
if /i "%_USE_GPU_IN%"=="false" set "USE_GPU=false"
if /i "%_USE_GPU_IN%"=="0" set "USE_GPU=false"
if /i "%_USE_GPU_IN%"=="no" set "USE_GPU=false"
exit /b 0

rem ============================================================================
rem  cluster
rem ============================================================================
:cluster

set "MODEL=%MODEL_PATH%"
set "HF=%JUNO_HF%"
if "%DTYPE%"==""       set "DTYPE=FLOAT16"
if "%BYTE_ORDER%"==""  set "BYTE_ORDER=BE"
if "%MAX_TOKENS%"==""  set "MAX_TOKENS=200"
set "TEMPERATURE_EXPLICIT=false"
if not "%TEMPERATURE%"=="" set "TEMPERATURE_EXPLICIT=true"
if "%TEMPERATURE%"=="" set "TEMPERATURE=0.7"
if "%TOP_K%"==""       set "TOP_K=50"
if "%TOP_P%"==""       set "TOP_P=0.9"
rem HEAP left empty on purpose: :heap_for_model derives it from the model file.
set "VERBOSE=false"
if "%PTYPE%"=="" set "PTYPE=pipeline"
set "JFR_DURATION_CLUSTER="
set "API_PORT_CLUSTER=%API_PORT%"
set "LORA_PLAY_CLUSTER=%LORA_PLAY_PATH%"
set "LORA_SERVE_CLUSTER=%LORA_SERVE%"
set "CACHE_TYPE_K_CLUSTER=%JUNO_CACHE_TYPE_K%"
set "CACHE_TYPE_V_CLUSTER=%JUNO_CACHE_TYPE_V%"
set "SCHEDULE_CLUSTER=%JUNO_SCHEDULE%"
set "KV_PAGE_SIZE_CLUSTER=%JUNO_KV_PAGE_SIZE%"
set "PREFIX_CACHE_TOKENS_CLUSTER=%JUNO_PREFIX_CACHE_TOKENS%"
set "SESSION_DIR_CLUSTER=%JUNO_SESSION_DIR%"
set "MAX_BIAS_ENTRIES_CLUSTER="
set "MAX_CHOICES_CLUSTER="
set "CHOICES_STREAM_CLUSTER="
set "PREFILL_BATCH_CLUSTER=%JUNO_PREFILL_BATCH%"
set "GRAMMAR_FILE_CLUSTER=%JUNO_GRAMMAR_FILE%"
set "JSON_SCHEMA_FILE_CLUSTER=%JUNO_JSON_SCHEMA_FILE%"
set "EMBEDDINGS_CLUSTER=%JUNO_EMBEDDINGS%"
set "POOLING_CLUSTER=%JUNO_POOLING%"
set "PREFILL_MODE_CLUSTER=%PREFILL_MODE%"
set "GPU_LAYERS_CLUSTER=%JUNO_GPU_LAYERS%"
set "MMQ_CLUSTER=%JUNO_MMQ%"
set "GPU_ATTENTION_CLUSTER=%JUNO_GPU_ATTENTION%"
set "GPU_RESIDENCY_CLUSTER=%JUNO_GPU_RESIDENCY%"
set "HEALTH_CLUSTER=false"
set "HEALTH_PORT_CLUSTER=%HEALTH_PORT%"
if "%HEALTH_PORT_CLUSTER%"=="" set "HEALTH_PORT_CLUSTER=8081"
call :use_gpu_from_env

:cluster_parse
if "%~1"=="" goto :cluster_done
if /i "%~1"=="--model-path" ( set "MODEL=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--hf"         ( set "HF=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--pType"      ( set "PTYPE=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--ptype"      ( set "PTYPE=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--dtype"      ( set "DTYPE=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--byteOrder"  ( set "BYTE_ORDER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--byteorder"  ( set "BYTE_ORDER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--byte-order" ( set "BYTE_ORDER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--max-tokens" ( set "MAX_TOKENS=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--temperature" ( set "TEMPERATURE=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--top-k"      ( set "TOP_K=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--top-p"      ( set "TOP_P=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--grammar-file" ( set "GRAMMAR_FILE_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--json-schema-file" ( set "JSON_SCHEMA_FILE_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--heap"       ( set "HEAP=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--jfr"        ( set "JFR_DURATION_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--api-port"   ( set "API_PORT_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--embeddings" ( set "EMBEDDINGS_CLUSTER=true" & shift & goto :cluster_parse )
if /i "%~1"=="--pooling"    ( set "POOLING_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--lora-play"  ( set "LORA_PLAY_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--lora-serve" ( set "LORA_SERVE_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--cache-type-k" ( set "CACHE_TYPE_K_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--cache-type-v" ( set "CACHE_TYPE_V_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--schedule" ( set "SCHEDULE_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--kv-page-size" ( set "KV_PAGE_SIZE_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--prefix-cache-tokens" ( set "PREFIX_CACHE_TOKENS_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--session-dir" ( set "SESSION_DIR_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--max-bias-entries" ( set "MAX_BIAS_ENTRIES_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--max-choices" ( set "MAX_CHOICES_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--choices-stream" ( set "CHOICES_STREAM_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--prefill-batch" ( set "PREFILL_BATCH_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--prefill"       ( set "PREFILL_MODE_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--gpu-layers"    ( set "GPU_LAYERS_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--mmq"           ( set "MMQ_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--gpu-attention" ( set "GPU_ATTENTION_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--gpu-residency" ( set "GPU_RESIDENCY_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--health"        ( set "HEALTH_CLUSTER=true" & shift & goto :cluster_parse )
if /i "%~1"=="--health-port"   ( set "HEALTH_PORT_CLUSTER=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--context-shift" goto :cluster_context_shift
if /i "%~1"=="--float16" ( set "DTYPE=FLOAT16" & shift & goto :cluster_parse )
if /i "%~1"=="--fp16"    ( set "DTYPE=FLOAT16" & shift & goto :cluster_parse )
if /i "%~1"=="--float32" ( set "DTYPE=FLOAT32" & shift & goto :cluster_parse )
if /i "%~1"=="--int8"    ( set "DTYPE=INT8"    & shift & goto :cluster_parse )
if /i "%~1"=="--verbose" ( set "VERBOSE=true"  & shift & goto :cluster_parse )
if /i "%~1"=="-v"        ( set "VERBOSE=true"  & shift & goto :cluster_parse )
if /i "%~1"=="--gpu"     ( set "USE_GPU=true"  & shift & goto :cluster_parse )
if /i "%~1"=="--threads" ( set "JUNO_THREADS=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--mmap-weights" ( set "JUNO_MMAP_WEIGHTS=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--encoderGelu" ( set "JUNO_ENCODER_GELU=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--ggufRopeFix" ( set "JUNO_GGUF_ROPE_FIX=%~2" & shift & shift & goto :cluster_parse )
if /i "%~1"=="--cpu"     ( set "USE_GPU=false" & shift & goto :cluster_parse )
if /i "%~1"=="--help" goto :cluster_help
if "%MODEL%"=="" if exist "%~1" ( set "MODEL=%~1" & shift & goto :cluster_parse )
echo [ERR] Unknown cluster flag: %~1
echo       Run: run.bat cluster --help
exit /b 1

:cluster_context_shift
rem The cluster pipelines cannot shift a request's KV cache: only an off value
rem is accepted, as in run.sh.
for %%S in (off false 0 no) do if /i "%~2"=="%%S" ( shift & shift & goto :cluster_parse )
echo [ERR] --context-shift is local-mode only: the cluster pipelines cannot shift a request's KV cache. Use: run.bat local
exit /b 1

:cluster_help
echo.
echo   Usage: run.bat cluster --model-path PATH [flags]
echo      or: run.bat cluster --hf REPO[:QUANT] [flags]
echo      or: set MODEL_PATH=PATH ^&^& run.bat cluster [flags]
echo.
echo   --hf REPO[:QUANT] download/resolve a GGUF from the Hugging Face Hub
echo                     (or set JUNO_HF env var); no Python dependency
echo   --pType pipeline^|tensor  parallelism type (default pipeline)
echo     pipeline: contiguous layer blocks, serial activation flow
echo     tensor:   every node runs the whole model, coordinator sums the logits;
echo               no weight slicing, no speedup. Requires an even attention-head count
echo   --dtype FLOAT32^|FLOAT16^|INT8  (default FLOAT16)
echo   --float16 / --fp16 / --float32 / --int8
echo   --byteOrder BE^|LE    activation codec byte order (default BE)
echo                        BE=big-endian (hardware-validated default)
echo                        LE=little-endian (native x86 order)
echo   --max-tokens N    (default 200)
echo   --temperature F   (default 0.7)
echo   --top-k N         (default 50)
echo   --top-p F         (default 0.9)
echo   --grammar-file PATH   GBNF constrained decoding (env JUNO_GRAMMAR_FILE)
echo   --json-schema-file PATH  JSON Schema subset (env JUNO_JSON_SCHEMA_FILE)
echo   --api-port N      start REST API server on port N
echo                     (includes OpenAI-compatible /v1/chat/completions)
echo   --embeddings      enable POST /v1/embeddings (default: off; cluster mode
echo                     fails closed -- embeddings are local/single-shard only)
echo                     an embedding model ^(bert, nomic-bert^) has it on
echo   --pooling mean^|cls^|last  /v1/embeddings pooling on a chat model (default: mean);
echo                     an embedding model uses its own pooling
echo   --lora-play PATH  apply a .lora file at inference
echo   --lora-serve NAME=PATH[,...]  adapters picked per request by name (x_juno_loras)
echo   --cache-type-k f16^|f32^|q8_0^|q4_0 K cache type (default f16, IEEE half floats; f32 = float32 rows)
echo   --cache-type-v f16^|f32^|q8_0^|q4_0 V cache type (default f16)
echo                              (4-bit cache: q8_0 keys, q4_0 values; q4_0 keys lose quality)
echo   --schedule static^|continuous  serving schedule (default static; cluster falls back)
echo   --kv-page-size N           page size when continuous (default 16)
echo   --prefix-cache-tokens N    prompt positions kept for shared prefixes (default: context; 0 = off)
echo   --session-dir PATH         directory for REST session saves and restores (POST /v1/sessions/{id}/save,
echo                              /restore); without it both answer 400
echo   --max-bias-entries N       most logit_bias entries per request (default 300; 0 = off)
echo   --max-choices N            highest n per chat completion (default 16; 1 = off)
echo   --choices-stream MODE      streaming order with n ^> 1: interleaved^|sequential (default interleaved)
echo   --prefill-batch N          max prompt tokens per prefill window (default 32)
echo   --prefill single^|batched  prefill strategy (default batched)
echo   --gpu-layers N^|all^|auto    GPU-resident transformer layers (default auto)
echo   --mmq on^|off^|auto          Keep Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL weights packed on the GPU, for
echo                              decode and prefill (default: auto, on wherever CUDA is present; CUDA only;
echo                              env JUNO_MMQ). Other formats are expanded to FP16, 2 bytes per weight, and
echo                              startup says so. off expands every format: a debugging baseline. LoRA
echo                              training ignores it
echo   --gpu-attention on^|off^|auto  GPU-resident attention kernel (default auto; CUDA only)
echo   --gpu-residency on^|off^|auto  device-resident decode region
echo                     (default auto: on wherever CUDA is present)
echo   --context-shift off  accepted; any other value is refused: the cluster
echo                     pipelines cannot shift a request's KV cache (run.bat local can)
echo   --health          start the health-monitor sidecar in the coordinator JVM
echo   --health-port N   health sidecar port; the nodes report to it (default 8081, env HEALTH_PORT)
echo   --heap SIZE       (default: derived from model size)
echo   --jfr DURATION    Java Flight Recording  e.g. 5m 30s 1h
echo                     Records from start, writes juno-^<timestamp^>.jfr on exit
echo   --gpu             use GPU when available (default)
echo   --cpu             use CPU only
echo   --threads N       CPU matmul threads per JVM (default: all processors; env JUNO_THREADS)
echo   --mmap-weights M  auto^|on^|off: map the model file, read weights in place (default auto = on; env JUNO_MMAP_WEIGHTS)
echo   --encoderGelu G   tanh^|exact: GELU of the BERT encoders (default tanh; env JUNO_ENCODER_GELU)
echo   --ggufRopeFix B   true^|false: correct at load the rotary metadata of known defective files (default true; env JUNO_GGUF_ROPE_FIX)
echo   --verbose / -v
goto :eof

:cluster_done
if "%MODEL%"=="" if "%HF%"=="" (
  echo [ERR] Model path is required.
  echo       Usage: run.bat cluster --model-path PATH
  echo          or: run.bat cluster --hf REPO[:QUANT]
  exit /b 1
)
if not "%MODEL%"=="" if not exist "%MODEL%" ( echo [ERR] Model not found: "%MODEL%" & exit /b 1 )
call :heap_for_model "%MODEL%"
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1

echo [WARN] Starting 3-node cluster  (pType=%PTYPE%  dtype=%DTYPE%  byteOrder=%BYTE_ORDER%  max_tokens=%MAX_TOKENS%  temperature=%TEMPERATURE%  heap=%HEAP%  gpu=%USE_GPU%)
if /i "%VERBOSE%"=="true" echo [WARN] Verbose mode ON
echo [WARN] Ctrl-C to stop all nodes and exit
echo.

set "VERBOSE_FLAG="
if /i "%VERBOSE%"=="true" set "VERBOSE_FLAG=--verbose"

set "GPU_FLAG=--gpu"
if /i "%USE_GPU%"=="false" set "GPU_FLAG=--cpu"

rem In cluster mode ConsoleMain manages JFR programmatically (startClusterJfr),
rem exactly as in local mode.  Pass --jfr as an app arg, not a JVM flag.
set "JFR_ARG_CLUSTER="
if not "%JFR_DURATION_CLUSTER%"=="" (
  set "JFR_ARG_CLUSTER=--jfr %JFR_DURATION_CLUSTER%"
  if exist "%JUNO_JFR_SETTINGS%" set "JVM_BASE=!JVM_BASE! -Djuno.jfr.settings=%JUNO_JFR_SETTINGS%"
  echo [WARN] JFR enabled -- duration=%JFR_DURATION_CLUSTER%  ^(programmatic recording, metrics auto-printed on exit^)
)

set "API_PORT_ARG_CLUSTER="
if not "%API_PORT_CLUSTER%"=="" set "API_PORT_ARG_CLUSTER=--api-port %API_PORT_CLUSTER%"

set "EMBEDDINGS_ARG_CLUSTER="
if /i "%EMBEDDINGS_CLUSTER%"=="true" (
  set "EMBEDDINGS_ARG_CLUSTER=--embeddings"
  echo [WARN] --embeddings requested but /v1/embeddings is local/single-shard only; cluster mode fails closed ^(HTTP 400^)
)
set "POOLING_ARG_CLUSTER="
if not "%POOLING_CLUSTER%"=="" set "POOLING_ARG_CLUSTER=--pooling %POOLING_CLUSTER%"

set "LORA_SERVE_ARG_CLUSTER="
if not "%LORA_SERVE_CLUSTER%"=="" set "LORA_SERVE_ARG_CLUSTER=--lora-serve %LORA_SERVE_CLUSTER%"
set "LORA_PLAY_ARG_CLUSTER="
if not "%LORA_PLAY_CLUSTER%"=="" (
  set "LORA_PLAY_ARG_CLUSTER=--lora-play %LORA_PLAY_CLUSTER%"
  echo [WARN] LoRA inference overlay: %LORA_PLAY_CLUSTER%
)

set "CACHE_TYPE_K_ARG_CLUSTER="
if not "%CACHE_TYPE_K_CLUSTER%"=="" set "CACHE_TYPE_K_ARG_CLUSTER=--cache-type-k %CACHE_TYPE_K_CLUSTER%"
set "CACHE_TYPE_V_ARG_CLUSTER="
if not "%CACHE_TYPE_V_CLUSTER%"=="" set "CACHE_TYPE_V_ARG_CLUSTER=--cache-type-v %CACHE_TYPE_V_CLUSTER%"
set "SCHEDULE_ARG_CLUSTER="
if not "%SCHEDULE_CLUSTER%"=="" set "SCHEDULE_ARG_CLUSTER=--schedule %SCHEDULE_CLUSTER%"
set "KV_PAGE_SIZE_ARG_CLUSTER="
if not "%KV_PAGE_SIZE_CLUSTER%"=="" set "KV_PAGE_SIZE_ARG_CLUSTER=--kv-page-size %KV_PAGE_SIZE_CLUSTER%"
set "PREFIX_CACHE_TOKENS_ARG_CLUSTER="
if not "%PREFIX_CACHE_TOKENS_CLUSTER%"=="" set "PREFIX_CACHE_TOKENS_ARG_CLUSTER=--prefix-cache-tokens %PREFIX_CACHE_TOKENS_CLUSTER%"
set "SESSION_DIR_ARG_CLUSTER="
if not "%SESSION_DIR_CLUSTER%"=="" set "SESSION_DIR_ARG_CLUSTER=--session-dir "%SESSION_DIR_CLUSTER%""
set "MAX_BIAS_ENTRIES_ARG_CLUSTER="
if not "%MAX_BIAS_ENTRIES_CLUSTER%"=="" set "MAX_BIAS_ENTRIES_ARG_CLUSTER=--max-bias-entries %MAX_BIAS_ENTRIES_CLUSTER%"
set "MAX_CHOICES_ARG_CLUSTER="
if not "%MAX_CHOICES_CLUSTER%"=="" set "MAX_CHOICES_ARG_CLUSTER=--max-choices %MAX_CHOICES_CLUSTER%"
set "CHOICES_STREAM_ARG_CLUSTER="
if not "%CHOICES_STREAM_CLUSTER%"=="" set "CHOICES_STREAM_ARG_CLUSTER=--choices-stream %CHOICES_STREAM_CLUSTER%"
set "PREFILL_BATCH_ARG_CLUSTER="
if not "%PREFILL_BATCH_CLUSTER%"=="" set "PREFILL_BATCH_ARG_CLUSTER=--prefill-batch %PREFILL_BATCH_CLUSTER%"
if not "%GRAMMAR_FILE_CLUSTER%"=="" if not "%JSON_SCHEMA_FILE_CLUSTER%"=="" (
  echo [ERR] --grammar-file and --json-schema-file are mutually exclusive
  exit /b 1
)
set "GRAMMAR_FILE_ARG_CLUSTER="
if not "%GRAMMAR_FILE_CLUSTER%"=="" set "GRAMMAR_FILE_ARG_CLUSTER=--grammar-file %GRAMMAR_FILE_CLUSTER%"
set "JSON_SCHEMA_FILE_ARG_CLUSTER="
if not "%JSON_SCHEMA_FILE_CLUSTER%"=="" set "JSON_SCHEMA_FILE_ARG_CLUSTER=--json-schema-file %JSON_SCHEMA_FILE_CLUSTER%"
set "MODEL_ARG_CLUSTER="
if not "%MODEL%"=="" set "MODEL_ARG_CLUSTER=--model-path %MODEL%"
set "HF_ARG_CLUSTER="
if not "%HF%"=="" ( set "HF_ARG_CLUSTER=--hf %HF%" & echo [WARN] Resolving --hf %HF% ^(download/cache may take a while^)... )

set "PREFILL_MODE_ARG_CLUSTER="
if not "%PREFILL_MODE_CLUSTER%"=="" set "PREFILL_MODE_ARG_CLUSTER=--prefill %PREFILL_MODE_CLUSTER%"
set "GPU_LAYERS_ARG_CLUSTER="
if not "%GPU_LAYERS_CLUSTER%"=="" set "GPU_LAYERS_ARG_CLUSTER=--gpu-layers %GPU_LAYERS_CLUSTER%"
set "MMQ_ARG_CLUSTER="
if not "%MMQ_CLUSTER%"=="" set "MMQ_ARG_CLUSTER=--mmq %MMQ_CLUSTER%"
set "GPU_ATTENTION_ARG_CLUSTER="
if not "%GPU_ATTENTION_CLUSTER%"=="" set "GPU_ATTENTION_ARG_CLUSTER=--gpu-attention %GPU_ATTENTION_CLUSTER%"
set "GPU_RESIDENCY_ARG_CLUSTER="
if not "%GPU_RESIDENCY_CLUSTER%"=="" set "GPU_RESIDENCY_ARG_CLUSTER=--gpu-residency %GPU_RESIDENCY_CLUSTER%"
set "HEALTH_FLAG_CLUSTER="
if /i "%HEALTH_CLUSTER%"=="true" (
  set "HEALTH_FLAG_CLUSTER=--health --health-port %HEALTH_PORT_CLUSTER%"
  echo [WARN] Health sidecar enabled on :!HEALTH_PORT_CLUSTER! -- dashboard at http://localhost:!HEALTH_PORT_CLUSTER!/
)

call :prepend_cuda_path

"%JAVA%" %JVM_BASE% -Xms512m "-Xmx%HEAP%" "-Djuno.node.heap=%HEAP%" "-Djuno.byteOrder=%BYTE_ORDER%" -jar "%JUNO_PLAYER_JAR%" %MODEL_ARG_CLUSTER% %HF_ARG_CLUSTER% --pType "%PTYPE%" --dtype "%DTYPE%" --byteOrder "%BYTE_ORDER%" --max-tokens %MAX_TOKENS% --temperature %TEMPERATURE% --top-k %TOP_K% --top-p %TOP_P% %GPU_FLAG% %JFR_ARG_CLUSTER% %LORA_PLAY_ARG_CLUSTER% %LORA_SERVE_ARG_CLUSTER% %API_PORT_ARG_CLUSTER% %EMBEDDINGS_ARG_CLUSTER% %POOLING_ARG_CLUSTER% %PREFILL_MODE_ARG_CLUSTER% %CACHE_TYPE_K_ARG_CLUSTER% %CACHE_TYPE_V_ARG_CLUSTER% %SCHEDULE_ARG_CLUSTER% %KV_PAGE_SIZE_ARG_CLUSTER% %PREFIX_CACHE_TOKENS_ARG_CLUSTER% %SESSION_DIR_ARG_CLUSTER% %MAX_BIAS_ENTRIES_ARG_CLUSTER% %MAX_CHOICES_ARG_CLUSTER% %CHOICES_STREAM_ARG_CLUSTER% %PREFILL_BATCH_ARG_CLUSTER% %GPU_LAYERS_ARG_CLUSTER% %MMQ_ARG_CLUSTER% %GPU_ATTENTION_ARG_CLUSTER% %GPU_RESIDENCY_ARG_CLUSTER% %GRAMMAR_FILE_ARG_CLUSTER% %JSON_SCHEMA_FILE_ARG_CLUSTER% %HEALTH_FLAG_CLUSTER% %VERBOSE_FLAG%
goto :eof

rem ============================================================================
rem  local
rem ============================================================================
:local

set "MODEL=%MODEL_PATH%"
set "HF=%JUNO_HF%"
set "MMPROJ=%MMPROJ_PATH%"
set "API_PORT_VAL=%API_PORT%"
if "%DTYPE%"==""       set "DTYPE=FLOAT16"
if "%BYTE_ORDER%"==""  set "BYTE_ORDER=BE"
if "%MAX_TOKENS%"==""  set "MAX_TOKENS=200"
if "%TEMPERATURE%"=="" set "TEMPERATURE=0.7"
if "%TOP_K%"==""       set "TOP_K=50"
if "%TOP_P%"==""       set "TOP_P=0.9"
rem HEAP left empty on purpose: :heap_for_model derives it from the model file.
if "%NODES%"==""       set "NODES=3"
set "VERBOSE=false"
set "JFR_DURATION_LOCAL="
set "API_PORT_LOCAL=%API_PORT%"
set "LORA_PLAY=%LORA_PLAY_PATH%"
set "LORA_SERVE_LOCAL=%LORA_SERVE%"
set "MMQ=%JUNO_MMQ%"
set "CACHE_TYPE_K=%JUNO_CACHE_TYPE_K%"
set "CACHE_TYPE_V=%JUNO_CACHE_TYPE_V%"
set "SCHEDULE=%JUNO_SCHEDULE%"
set "KV_PAGE_SIZE=%JUNO_KV_PAGE_SIZE%"
set "PREFIX_CACHE_TOKENS=%JUNO_PREFIX_CACHE_TOKENS%"
set "SESSION_DIR=%JUNO_SESSION_DIR%"
set "MAX_BIAS_ENTRIES="
set "MAX_CHOICES="
set "CHOICES_STREAM="
set "GPU_LAYERS=%JUNO_GPU_LAYERS%"
set "PARALLEL=%JUNO_PARALLEL%"
set "BATCH_WINDOW_MS=%JUNO_BATCH_WINDOW_MS%"
set "PREFILL_BATCH=%JUNO_PREFILL_BATCH%"
set "SPEC_TYPE=%JUNO_SPEC_TYPE%"
set "SPEC_NGRAM_N=%JUNO_SPEC_NGRAM_N%"
set "SPEC_NGRAM_M=%JUNO_SPEC_NGRAM_M%"
set "MODEL_DRAFT=%JUNO_MODEL_DRAFT%"
set "GRAMMAR_FILE=%JUNO_GRAMMAR_FILE%"
set "JSON_SCHEMA_FILE=%JUNO_JSON_SCHEMA_FILE%"
set "PREFILL_MODE_VAL=%PREFILL_MODE%"
set "EMBEDDINGS_LOCAL=%JUNO_EMBEDDINGS%"
set "POOLING_LOCAL=%JUNO_POOLING%"
set "GPU_ATTENTION=%JUNO_GPU_ATTENTION%"
set "GPU_RESIDENCY=%JUNO_GPU_RESIDENCY%"
set "CONTEXT_SHIFT=%JUNO_CONTEXT_SHIFT%"
set "HEALTH_LOCAL=false"
set "HEALTH_PORT_LOCAL=%HEALTH_PORT%"
if "%HEALTH_PORT_LOCAL%"=="" set "HEALTH_PORT_LOCAL=8081"
call :use_gpu_from_env

:local_parse
if "%~1"=="" goto :local_done
if /i "%~1"=="--model-path" ( set "MODEL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--hf"         ( set "HF=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--mmproj-path" ( set "MMPROJ=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--api-port"   ( set "API_PORT_VAL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--prefill"    ( set "PREFILL_MODE_VAL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--dtype"      ( set "DTYPE=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--byteOrder"  ( set "BYTE_ORDER=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--byteorder"  ( set "BYTE_ORDER=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--byte-order" ( set "BYTE_ORDER=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--max-tokens" ( set "MAX_TOKENS=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--temperature" ( set "TEMPERATURE=%~2" & set "TEMPERATURE_EXPLICIT=true" & shift & shift & goto :local_parse )
if /i "%~1"=="--top-k"      ( set "TOP_K=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--top-p"      ( set "TOP_P=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--grammar-file" ( set "GRAMMAR_FILE=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--json-schema-file" ( set "JSON_SCHEMA_FILE=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--heap"       ( set "HEAP=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--nodes"      ( set "NODES=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--jfr"        ( set "JFR_DURATION_LOCAL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--api-port"   ( set "API_PORT_LOCAL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--embeddings" ( set "EMBEDDINGS_LOCAL=true" & shift & goto :local_parse )
if /i "%~1"=="--pooling"    ( set "POOLING_LOCAL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--lora-play"  ( set "LORA_PLAY=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--lora-serve" ( set "LORA_SERVE_LOCAL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--mmq"        ( set "MMQ=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--cache-type-k" ( set "CACHE_TYPE_K=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--cache-type-v" ( set "CACHE_TYPE_V=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--schedule" ( set "SCHEDULE=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--kv-page-size" ( set "KV_PAGE_SIZE=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--prefix-cache-tokens" ( set "PREFIX_CACHE_TOKENS=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--session-dir" ( set "SESSION_DIR=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--max-bias-entries" ( set "MAX_BIAS_ENTRIES=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--max-choices" ( set "MAX_CHOICES=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--choices-stream" ( set "CHOICES_STREAM=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--gpu-layers" ( set "GPU_LAYERS=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--parallel"   ( set "PARALLEL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--batch-window-ms" ( set "BATCH_WINDOW_MS=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--prefill-batch" ( set "PREFILL_BATCH=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--spec-type" ( set "SPEC_TYPE=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--spec-ngram-n" ( set "SPEC_NGRAM_N=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--spec-ngram-m" ( set "SPEC_NGRAM_M=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--model-draft" ( set "MODEL_DRAFT=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--gpu-attention" ( set "GPU_ATTENTION=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--gpu-residency" ( set "GPU_RESIDENCY=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--context-shift" ( set "CONTEXT_SHIFT=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--health"        ( set "HEALTH_LOCAL=true" & shift & goto :local_parse )
if /i "%~1"=="--health-port"   ( set "HEALTH_PORT_LOCAL=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--float16" ( set "DTYPE=FLOAT16" & shift & goto :local_parse )
if /i "%~1"=="--fp16"    ( set "DTYPE=FLOAT16" & shift & goto :local_parse )
if /i "%~1"=="--float32" ( set "DTYPE=FLOAT32" & shift & goto :local_parse )
if /i "%~1"=="--int8"    ( set "DTYPE=INT8"    & shift & goto :local_parse )
if /i "%~1"=="--verbose" ( set "VERBOSE=true"  & shift & goto :local_parse )
if /i "%~1"=="-v"        ( set "VERBOSE=true"  & shift & goto :local_parse )
if /i "%~1"=="--gpu"     ( set "USE_GPU=true"  & shift & goto :local_parse )
if /i "%~1"=="--threads" ( set "JUNO_THREADS=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--mmap-weights" ( set "JUNO_MMAP_WEIGHTS=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--encoderGelu" ( set "JUNO_ENCODER_GELU=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--ggufRopeFix" ( set "JUNO_GGUF_ROPE_FIX=%~2" & shift & shift & goto :local_parse )
if /i "%~1"=="--cpu"     ( set "USE_GPU=false" & shift & goto :local_parse )
if /i "%~1"=="--help" goto :local_help
if not "%~1"=="" if "%MODEL%"=="" if exist "%~1" ( set "MODEL=%~1" & shift & goto :local_parse )
echo [ERR] Unknown local flag: %~1
echo       Run: run.bat local --help
exit /b 1

:local_help
echo.
echo   Usage: run.bat local --model-path PATH [flags]
echo      or: run.bat local --hf REPO[:QUANT] [flags]
echo      or: set MODEL_PATH=PATH ^&^& run.bat local [flags]
echo.
echo   --hf REPO[:QUANT] download/resolve a GGUF from the Hugging Face Hub
echo                     (or set JUNO_HF env var); no Python dependency
echo   --dtype FLOAT32^|FLOAT16^|INT8  (default FLOAT16)
echo   --byteOrder BE^|LE    activation codec byte order (default BE)
echo                        BE=big-endian (hardware-validated default)
echo                        LE=little-endian (native x86 order)
echo   --max-tokens N    (default 200)
echo   --temperature F   (default 0.7; 0 with --lora-play)
echo   --lora-serve NAME=PATH[,...]  adapters picked per request by name (x_juno_loras)
echo   --top-k N         (default 50)
echo   --top-p F         (default 0.9)
echo   --grammar-file PATH   GBNF constrained decoding (env JUNO_GRAMMAR_FILE)
echo   --json-schema-file PATH  JSON Schema subset (env JUNO_JSON_SCHEMA_FILE)
echo   --nodes N         (default 3)
echo   --api-port N      start local REST API server on port N
echo                     (includes OpenAI-compatible /v1/chat/completions)
echo   --embeddings      enable POST /v1/embeddings (default: off)
echo   --pooling mean^|cls^|last  /v1/embeddings pooling (default: mean)
echo   --heap SIZE       (default: derived from model size)
echo   --jfr DURATION    Java Flight Recording  e.g. 5m 30s 1h
echo                     Records from start, writes juno-^<timestamp^>.jfr on exit
echo   --gpu             use GPU when available (default)
echo   --cpu             use CPU only
echo   --threads N       CPU matmul threads per JVM (default: all processors; env JUNO_THREADS)
echo   --mmap-weights M  auto^|on^|off: map the model file, read weights in place (default auto = on; env JUNO_MMAP_WEIGHTS)
echo   --encoderGelu G   tanh^|exact: GELU of the BERT encoders (default tanh; env JUNO_ENCODER_GELU)
echo   --ggufRopeFix B   true^|false: correct at load the rotary metadata of known defective files (default true; env JUNO_GGUF_ROPE_FIX)
echo   --mmq on^|off^|auto          Keep Q2_K to Q6_K, Q8_0, Q4_0 and IQ4_NL weights packed on the GPU, for
echo                              decode and prefill (default: auto, on wherever CUDA is present; CUDA only;
echo                              env JUNO_MMQ). Other formats are expanded to FP16, 2 bytes per weight, and
echo                              startup says so. off expands every format: a debugging baseline. LoRA
echo                              training ignores it
echo   --cache-type-k f16^|f32^|q8_0^|q4_0 K cache type (default f16, IEEE half floats; f32 = float32 rows)
echo   --cache-type-v f16^|f32^|q8_0^|q4_0 V cache type (default f16)
echo                              (4-bit cache: q8_0 keys, q4_0 values; q4_0 keys lose quality)
echo   --schedule static^|continuous  serving schedule (default static; cluster falls back)
echo   --kv-page-size N           page size when continuous (default 16)
echo   --prefix-cache-tokens N    prompt positions kept for shared prefixes (default: context; 0 = off)
echo   --session-dir PATH         directory for REST session saves and restores (POST /v1/sessions/{id}/save,
echo                              /restore); without it both answer 400
echo   --max-bias-entries N       most logit_bias entries per request (default 300; 0 = off)
echo   --max-choices N            highest n per chat completion (default 16; 1 = off)
echo   --choices-stream MODE      streaming order with n ^> 1: interleaved^|sequential (default interleaved)
echo   --gpu-layers N^|all^|auto    GPU-resident transformer layers (default auto)
echo   --parallel N               static micro-batch size (default 1)
echo   --batch-window-ms M        batch window when parallel^>1 (default 50)
echo   --prefill-batch N          max prompt tokens per prefill window (default: sized to
echo                              the whole prompt on GPU with --schedule static; 32 otherwise)
echo   --gpu-attention on^|off^|auto  GPU-resident attention kernel (default auto; CUDA only)
echo   --gpu-residency on^|off^|auto  device-resident decode region: the whole layer on the GPU
echo                              (default auto: on wherever CUDA is present)
echo   --context-shift on^|off     when a request fills the context, drop the oldest tokens after
echo                              the system prompt and continue instead of failing (default off)
echo   --health                   start the health-monitor sidecar in this JVM
echo   --health-port N            health sidecar port (default 8081, env HEALTH_PORT)
echo   --spec-type none^|ngram-simple^|draft-simple  speculative decoding (default none)
echo   --spec-ngram-n N           ngram order for the draft cache (default 3; ngram-simple only)
echo   --spec-ngram-m N           max tokens drafted per verify round (default 4)
echo   --model-draft PATH         draft model GGUF for --spec-type draft-simple
echo   --verbose / -v
echo.
echo   --api-port N         start local REST API server on port N
echo                        (includes OpenAI-compatible /v1/chat/completions)
echo   --prefill single^|batched  Prefill strategy (default: batched)
echo                        batched: windowed GEMM -- fixes vision 10-min stall
echo                        single:  original per-token loop (escape hatch)
echo   --mmproj-path PATH   Path to a separate mmproj GGUF holding the CLIP
echo                        vision encoder. Required for /v1/vision/chat --
echo                        real LLaVA/Qwen-VL/SmolVLM releases keep the
echo                        vision encoder in a file separate from the base LLM.
goto :eof

:local_done
if "%MODEL%"=="" if "%HF%"=="" (
  echo [ERR] Model path is required.
  echo       Usage: run.bat local --model-path PATH
  echo          or: run.bat local --hf REPO[:QUANT]
  exit /b 1
)
if not "%MODEL%"=="" if not exist "%MODEL%" ( echo [ERR] Model not found: "%MODEL%" & exit /b 1 )
call :heap_for_model "%MODEL%"
if not "%MMPROJ%"=="" if not exist "%MMPROJ%" ( echo [ERR] mmproj file not found: "%MMPROJ%" & exit /b 1 )
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1

echo [INFO] Starting local in-process REPL  (dtype=%DTYPE%  byteOrder=%BYTE_ORDER%  max_tokens=%MAX_TOKENS%  temperature=%TEMPERATURE%  nodes=%NODES%  heap=%HEAP%  gpu=%USE_GPU%)
if /i "%VERBOSE%"=="true" echo [WARN] Verbose mode ON
echo.

set "VERBOSE_FLAG="
if /i "%VERBOSE%"=="true" set "VERBOSE_FLAG=--verbose"

set "GPU_FLAG=--gpu"
if /i "%USE_GPU%"=="false" set "GPU_FLAG=--cpu"

rem Local mode: pass --jfr as app arg so ConsoleMain.startLocalJfr() owns the
rem recording lifecycle and auto-prints metrics on exit (mirrors run.sh local).
set "JFR_ARG_LOCAL="
if not "%JFR_DURATION_LOCAL%"=="" (
  set "JFR_ARG_LOCAL=--jfr %JFR_DURATION_LOCAL%"
  if exist "%JUNO_JFR_SETTINGS%" set "JVM_BASE=!JVM_BASE! -Djuno.jfr.settings=%JUNO_JFR_SETTINGS%"
  echo [WARN] JFR enabled -- duration=%JFR_DURATION_LOCAL%  ^(programmatic recording, metrics auto-printed on exit^)
)

set "API_PORT_ARG="
if not "%API_PORT_VAL%"=="" set "API_PORT_ARG=--api-port %API_PORT_VAL%"

set "EMBEDDINGS_ARG="
if /i "%EMBEDDINGS_LOCAL%"=="true" (
  set "EMBEDDINGS_ARG=--embeddings"
  echo [INFO] Embeddings enabled: POST /v1/embeddings
)
set "POOLING_ARG="
if not "%POOLING_LOCAL%"=="" set "POOLING_ARG=--pooling %POOLING_LOCAL%"

set "PREFILL_MODE_ARG="
if not "%PREFILL_MODE_VAL%"=="" set "PREFILL_MODE_ARG=--prefill %PREFILL_MODE_VAL%"

set "MMPROJ_ARG="
if not "%MMPROJ%"=="" (
  set "MMPROJ_ARG=--mmproj-path %MMPROJ%"
  echo [INFO] Vision mmproj: %MMPROJ%
)

set "MMQ_ARG="
if not "%MMQ%"=="" set "MMQ_ARG=--mmq %MMQ%"
set "CACHE_TYPE_K_ARG="
if not "%CACHE_TYPE_K%"=="" set "CACHE_TYPE_K_ARG=--cache-type-k %CACHE_TYPE_K%"
set "CACHE_TYPE_V_ARG="
if not "%CACHE_TYPE_V%"=="" set "CACHE_TYPE_V_ARG=--cache-type-v %CACHE_TYPE_V%"
set "SCHEDULE_ARG="
if not "%SCHEDULE%"=="" set "SCHEDULE_ARG=--schedule %SCHEDULE%"
set "KV_PAGE_SIZE_ARG="
if not "%KV_PAGE_SIZE%"=="" set "KV_PAGE_SIZE_ARG=--kv-page-size %KV_PAGE_SIZE%"
set "PREFIX_CACHE_TOKENS_ARG="
if not "%PREFIX_CACHE_TOKENS%"=="" set "PREFIX_CACHE_TOKENS_ARG=--prefix-cache-tokens %PREFIX_CACHE_TOKENS%"
set "SESSION_DIR_ARG="
if not "%SESSION_DIR%"=="" set "SESSION_DIR_ARG=--session-dir "%SESSION_DIR%""
set "MAX_BIAS_ENTRIES_ARG="
if not "%MAX_BIAS_ENTRIES%"=="" set "MAX_BIAS_ENTRIES_ARG=--max-bias-entries %MAX_BIAS_ENTRIES%"
set "MAX_CHOICES_ARG="
if not "%MAX_CHOICES%"=="" set "MAX_CHOICES_ARG=--max-choices %MAX_CHOICES%"
set "CHOICES_STREAM_ARG="
if not "%CHOICES_STREAM%"=="" set "CHOICES_STREAM_ARG=--choices-stream %CHOICES_STREAM%"
set "GPU_LAYERS_ARG="
if not "%GPU_LAYERS%"=="" set "GPU_LAYERS_ARG=--gpu-layers %GPU_LAYERS%"
set "PARALLEL_ARG="
if not "%PARALLEL%"=="" set "PARALLEL_ARG=--parallel %PARALLEL%"
set "BATCH_WINDOW_ARG="
if not "%BATCH_WINDOW_MS%"=="" set "BATCH_WINDOW_ARG=--batch-window-ms %BATCH_WINDOW_MS%"
set "PREFILL_BATCH_ARG="
if not "%PREFILL_BATCH%"=="" set "PREFILL_BATCH_ARG=--prefill-batch %PREFILL_BATCH%"
set "SPEC_TYPE_ARG="
if not "%SPEC_TYPE%"=="" set "SPEC_TYPE_ARG=--spec-type %SPEC_TYPE%"
set "SPEC_NGRAM_N_ARG="
if not "%SPEC_NGRAM_N%"=="" set "SPEC_NGRAM_N_ARG=--spec-ngram-n %SPEC_NGRAM_N%"
set "SPEC_NGRAM_M_ARG="
if not "%SPEC_NGRAM_M%"=="" set "SPEC_NGRAM_M_ARG=--spec-ngram-m %SPEC_NGRAM_M%"
set "MODEL_DRAFT_ARG="
if not "%MODEL_DRAFT%"=="" set "MODEL_DRAFT_ARG=--model-draft %MODEL_DRAFT%"
if not "%GRAMMAR_FILE%"=="" if not "%JSON_SCHEMA_FILE%"=="" (
  echo [ERR] --grammar-file and --json-schema-file are mutually exclusive
  exit /b 1
)
set "GRAMMAR_FILE_ARG="
if not "%GRAMMAR_FILE%"=="" set "GRAMMAR_FILE_ARG=--grammar-file %GRAMMAR_FILE%"
set "JSON_SCHEMA_FILE_ARG="
if not "%JSON_SCHEMA_FILE%"=="" set "JSON_SCHEMA_FILE_ARG=--json-schema-file %JSON_SCHEMA_FILE%"
set "MODEL_ARG="
if not "%MODEL%"=="" set "MODEL_ARG=--model-path %MODEL%"
set "HF_ARG="
if not "%HF%"=="" ( set "HF_ARG=--hf %HF%" & echo [INFO] Resolving --hf %HF% ^(download/cache may take a while^)... )

set "LORA_SERVE_ARG="
if not "%LORA_SERVE_LOCAL%"=="" set "LORA_SERVE_ARG=--lora-serve %LORA_SERVE_LOCAL%"
set "LORA_PLAY_ARG="
if not "%LORA_PLAY%"=="" (
  set "LORA_PLAY_ARG=--lora-play %LORA_PLAY%"
  echo [WARN] LoRA inference overlay: !LORA_PLAY!
)
set "GPU_ATTENTION_ARG="
if not "%GPU_ATTENTION%"=="" set "GPU_ATTENTION_ARG=--gpu-attention %GPU_ATTENTION%"
set "GPU_RESIDENCY_ARG="
if not "%GPU_RESIDENCY%"=="" set "GPU_RESIDENCY_ARG=--gpu-residency %GPU_RESIDENCY%"
set "CONTEXT_SHIFT_ARG="
if not "%CONTEXT_SHIFT%"=="" set "CONTEXT_SHIFT_ARG=--context-shift %CONTEXT_SHIFT%"
set "HEALTH_FLAG_LOCAL="
if /i "%HEALTH_LOCAL%"=="true" (
  set "HEALTH_FLAG_LOCAL=--health --health-port %HEALTH_PORT_LOCAL%"
  echo [WARN] Health sidecar enabled on :!HEALTH_PORT_LOCAL! -- dashboard at http://localhost:!HEALTH_PORT_LOCAL!/
)

call :prepend_cuda_path

"%JAVA%" %JVM_BASE% -Xms512m "-Xmx%HEAP%" "-Djuno.byteOrder=%BYTE_ORDER%" -jar "%JUNO_PLAYER_JAR%" %MODEL_ARG% %HF_ARG% --dtype "%DTYPE%" --byteOrder "%BYTE_ORDER%" --max-tokens %MAX_TOKENS% --temperature %TEMPERATURE% --top-k %TOP_K% --top-p %TOP_P% --nodes %NODES% --local %GPU_FLAG% %JFR_ARG_LOCAL% %API_PORT_ARG% %EMBEDDINGS_ARG% %POOLING_ARG% %PREFILL_MODE_ARG% %MMPROJ_ARG% %MMQ_ARG% %CACHE_TYPE_K_ARG% %CACHE_TYPE_V_ARG% %SCHEDULE_ARG% %KV_PAGE_SIZE_ARG% %PREFIX_CACHE_TOKENS_ARG% %SESSION_DIR_ARG% %MAX_BIAS_ENTRIES_ARG% %MAX_CHOICES_ARG% %CHOICES_STREAM_ARG% %GPU_LAYERS_ARG% %PARALLEL_ARG% %BATCH_WINDOW_ARG% %PREFILL_BATCH_ARG% %SPEC_TYPE_ARG% %SPEC_NGRAM_N_ARG% %SPEC_NGRAM_M_ARG% %MODEL_DRAFT_ARG% %GRAMMAR_FILE_ARG% %JSON_SCHEMA_FILE_ARG% %LORA_PLAY_ARG% %LORA_SERVE_ARG% %GPU_ATTENTION_ARG% %GPU_RESIDENCY_ARG% %CONTEXT_SHIFT_ARG% %HEALTH_FLAG_LOCAL% %VERBOSE_FLAG%
goto :eof

rem ============================================================================
rem  lora
rem ============================================================================
:lora

set "MODEL=%MODEL_PATH%"
set "HF=%JUNO_HF%"
set "LORA_PATH_VAL=%LORA_PATH%"
if "%LORA_RANK%"==""  set "LORA_RANK=8"
if "%LORA_LR%"==""    set "LORA_LR=0.0001"
if "%LORA_MAX_ITERS%"=="" if "%LORA_STEPS%"=="" ( set "LORA_MAX_ITERS=50" ) else ( set "LORA_MAX_ITERS=%LORA_STEPS%" )
if "%LORA_MAX_ITERS_QA%"=="" if "%LORA_STEPS_QA%"=="" ( set "LORA_MAX_ITERS_QA=50" ) else ( set "LORA_MAX_ITERS_QA=%LORA_STEPS_QA%" )
if "%LORA_LOSS_TARGET_TEXT%"=="" set "LORA_LOSS_TARGET_TEXT=1.8"
if "%LORA_LOSS_TARGET_QA%"=="" set "LORA_LOSS_TARGET_QA=0.5"
if "%LORA_EARLY_STOP%"=="" set "LORA_EARLY_STOP=0.25"
if "%LORA_TARGETS%"=="" set "LORA_TARGETS=qv"
if "%LORA_GRADIENT_ACCUMULATION%"=="" set "LORA_GRADIENT_ACCUMULATION=1"
if "%LORA_MAX_GRAD_NORM%"=="" set "LORA_MAX_GRAD_NORM=1.0"
if "%LORA_LR_SCHEDULE%"=="" set "LORA_LR_SCHEDULE=constant"
if "%LORA_WARMUP_STEPS%"=="" set "LORA_WARMUP_STEPS=0"
if "%LORA_MIN_LR%"=="" set "LORA_MIN_LR=0"
if "%LORA_WEIGHT_DECAY%"=="" set "LORA_WEIGHT_DECAY=0.01"
if "%LORA_PLUS_RATIO%"=="" set "LORA_PLUS_RATIO=1.0"
if "%LORA_DROPOUT%"=="" set "LORA_DROPOUT=0"
if "%LORA_SEED%"=="" set "LORA_SEED=42"
if "%LORA_VALIDATION_SPLIT%"=="" set "LORA_VALIDATION_SPLIT=0"
if "%LORA_VALIDATION_PATIENCE%"=="" set "LORA_VALIDATION_PATIENCE=0"
if "%LORA_VALIDATION_MIN_DELTA%"=="" set "LORA_VALIDATION_MIN_DELTA=0"
if "%LORA_MODE%"=="" set "LORA_MODE=lora"
if "%LORA_SCALING%"=="" set "LORA_SCALING=standard"
if "%LORA_INIT%"=="" set "LORA_INIT=kaiming-uniform"
if "%LORA_CHUNK_TOKENS%"=="" set "LORA_CHUNK_TOKENS=32"
if "%LORA_MAX_TRAIN_TOKENS%"=="" set "LORA_MAX_TRAIN_TOKENS=0"
if "%LORA_TRAIN_DEVICE%"=="" set "LORA_TRAIN_DEVICE=auto"
if "%LORA_MICROBATCH%"=="" set "LORA_MICROBATCH=8"
set "PROFILE_MODEL_VAL=%PROFILE_MODEL%"
set "PROFILE_DUPLICATES_VAL=%PROFILE_DUPLICATES%"
set "PROFILE_CLUSTERS_VAL=%PROFILE_CLUSTERS%"
if "%MAX_TOKENS%"==""  set "MAX_TOKENS=200"
if "%TEMPERATURE%"=="" set "TEMPERATURE=0.7"
if "%TOP_K%"==""       set "TOP_K=50"
if "%TOP_P%"==""       set "TOP_P=0.9"
rem HEAP left empty on purpose: :heap_for_model derives it from the model file.
set "VERBOSE=false"
set "JFR_DURATION_LORA="
set "CACHE_TYPE_K=%JUNO_CACHE_TYPE_K%"
set "CACHE_TYPE_V=%JUNO_CACHE_TYPE_V%"
set "SCHEDULE=%JUNO_SCHEDULE%"
set "KV_PAGE_SIZE=%JUNO_KV_PAGE_SIZE%"
set "HEALTH_LORA=false"
set "HEALTH_PORT_LORA=%HEALTH_PORT%"
if "%HEALTH_PORT_LORA%"=="" set "HEALTH_PORT_LORA=8081"
call :use_gpu_from_env

:lora_parse
if "%~1"=="" goto :lora_done
if /i "%~1"=="--model-path"  ( set "MODEL=%~2"         & shift & shift & goto :lora_parse )
if /i "%~1"=="--hf"          ( set "HF=%~2"            & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-path"   ( set "LORA_PATH_VAL=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-rank"   ( set "LORA_RANK=%~2"     & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-alpha"  ( set "LORA_ALPHA=%~2"    & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-lr"     ( set "LORA_LR=%~2"       & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-max-iters" ( set "LORA_MAX_ITERS=%~2" & set "LORA_MAX_ITERS_QA=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-loss-target-text" ( set "LORA_LOSS_TARGET_TEXT=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-loss-target-qa" ( set "LORA_LOSS_TARGET_QA=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-steps"  ( set "LORA_MAX_ITERS=%~2"    & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-steps-qa" ( set "LORA_MAX_ITERS_QA=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-early-stop" ( set "LORA_EARLY_STOP=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-targets" ( set "LORA_TARGETS=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-gradient-accumulation" ( set "LORA_GRADIENT_ACCUMULATION=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-max-grad-norm" ( set "LORA_MAX_GRAD_NORM=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-lr-schedule" ( set "LORA_LR_SCHEDULE=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-warmup-steps" ( set "LORA_WARMUP_STEPS=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-min-lr" ( set "LORA_MIN_LR=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-weight-decay" ( set "LORA_WEIGHT_DECAY=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-plus-ratio" ( set "LORA_PLUS_RATIO=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-dropout" ( set "LORA_DROPOUT=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-seed" ( set "LORA_SEED=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-validation-split" ( set "LORA_VALIDATION_SPLIT=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-validation-patience" ( set "LORA_VALIDATION_PATIENCE=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-validation-min-delta" ( set "LORA_VALIDATION_MIN_DELTA=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-mode" ( set "LORA_MODE=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-scaling" ( set "LORA_SCALING=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-init" ( set "LORA_INIT=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-chunk-tokens" ( set "LORA_CHUNK_TOKENS=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-max-train-tokens" ( set "LORA_MAX_TRAIN_TOKENS=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-train-device" ( set "LORA_TRAIN_DEVICE=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--lora-microbatch" ( set "LORA_MICROBATCH=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--profile-model" ( set "PROFILE_MODEL_VAL=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--profile-duplicates" ( set "PROFILE_DUPLICATES_VAL=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--profile-clusters" ( set "PROFILE_CLUSTERS_VAL=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--max-tokens"  ( set "MAX_TOKENS=%~2"    & shift & shift & goto :lora_parse )
if /i "%~1"=="--temperature" ( set "TEMPERATURE=%~2"   & shift & shift & goto :lora_parse )
if /i "%~1"=="--top-k"       ( set "TOP_K=%~2"         & shift & shift & goto :lora_parse )
if /i "%~1"=="--top-p"       ( set "TOP_P=%~2"         & shift & shift & goto :lora_parse )
if /i "%~1"=="--grammar-file" (
  echo [WARN] constrained decoding is a no-op for LoRA training
  shift & shift & goto :lora_parse
)
if /i "%~1"=="--json-schema-file" (
  echo [WARN] constrained decoding is a no-op for LoRA training
  shift & shift & goto :lora_parse
)
if /i "%~1"=="--heap"        ( set "HEAP=%~2"           & shift & shift & goto :lora_parse )
if /i "%~1"=="--jfr"         ( set "JFR_DURATION_LORA=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--pType"       ( shift & shift & goto :lora_parse )
if /i "%~1"=="--ptype"       ( shift & shift & goto :lora_parse )
if /i "%~1"=="--verbose" ( set "VERBOSE=true" & shift & goto :lora_parse )
if /i "%~1"=="-v"        ( set "VERBOSE=true" & shift & goto :lora_parse )
if /i "%~1"=="--gpu"     ( set "USE_GPU=true"  & shift & goto :lora_parse )
if /i "%~1"=="--threads" ( set "JUNO_THREADS=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--mmap-weights" ( set "JUNO_MMAP_WEIGHTS=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--encoderGelu" ( set "JUNO_ENCODER_GELU=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--ggufRopeFix" ( set "JUNO_GGUF_ROPE_FIX=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--cpu"     ( set "USE_GPU=false" & shift & goto :lora_parse )
if /i "%~1"=="--cache-type-k" ( set "CACHE_TYPE_K=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--cache-type-v" ( set "CACHE_TYPE_V=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--schedule" ( set "SCHEDULE=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--kv-page-size" ( set "KV_PAGE_SIZE=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--health"      ( set "HEALTH_LORA=true" & shift & goto :lora_parse )
if /i "%~1"=="--health-port" ( set "HEALTH_PORT_LORA=%~2" & shift & shift & goto :lora_parse )
if /i "%~1"=="--help" goto :lora_help
if not "%~1"=="" if "%MODEL%"=="" if exist "%~1" ( set "MODEL=%~1" & shift & goto :lora_parse )
echo [ERR] Unknown lora flag: %~1
echo       Run: run.bat lora --help
exit /b 1

:lora_help
echo.
echo   Usage: run.bat lora --model-path PATH [flags]
echo      or: run.bat lora --hf REPO[:QUANT] [flags]
echo      or: set MODEL_PATH=PATH ^&^& run.bat lora [flags]
echo.
echo   Runs a LoRA fine-tuning REPL in a single in-process JVM.
echo   Adapter weights are saved to a separate .lora file.
echo   The base GGUF is never modified.
echo.
echo   Required (one of):
echo     --model-path PATH       Path to a GGUF model file
echo     --hf REPO[:QUANT]       Download/resolve a GGUF from the Hugging Face Hub
echo                             (or set JUNO_HF env var); no Python dependency
echo.
echo   LoRA adapter:
echo     --lora-path PATH        Checkpoint file  (default: ^<model^>.lora)
echo     --lora-rank N           Low-rank dimension  (default: 8)
echo     --lora-alpha F          Scaling alpha  (default = rank)
echo     --lora-lr F             Adam learning rate  (default: 1e-4)
echo     --lora-max-iters N      Max training passes per /train  (default: 50)
echo     --lora-loss-target-text F  Stop /train when loss ^<= F  (default: 1.8)
echo     --lora-loss-target-qa F    Stop /train-qa when loss ^<= F  (default: 0.5)
echo     --lora-steps N          Alias for --lora-max-iters
echo     --lora-steps-qa N       Max passes for /train-qa  (default: 50)
echo     --lora-early-stop F     Overfit guard  (default: 0.25)
echo.
echo   Generation (used for inference):
echo     --max-tokens N          (default 200)
echo     --temperature F         (default 0.7)
echo     --top-k N               (default 50)
echo     --top-p F               (default 0.9)
echo     --cache-type-k f16^|f32^|q8_0^|q4_0 Inference KV K type (default f16)
echo     --cache-type-v f16^|f32^|q8_0^|q4_0 Inference KV V type (default f16)
echo                              (4-bit cache: q8_0 keys, q4_0 values; q4_0 keys lose quality)
echo     --schedule static^|continuous  Inference KV layout (train ephemeral float)
echo     --kv-page-size N           page size when continuous (default 16)
echo.
echo   JVM:
echo     --heap SIZE             e.g. 4g 8g 16g  (default: derived from model size)
echo                             Use at least 2x the model file size.
echo.
echo   Backend:
echo     --gpu                   use GPU when available (default)
echo     --cpu                   use CPU only
echo     --lora-train-device M   auto^|gpu^|cpu (default: auto)
echo     --lora-microbatch N     frozen GEMM width 1..128 (default: 8)
echo     --profile-model ID^|PATH Embedding model, store id or GGUF (default: off)
echo     --profile-duplicates M  cosine:F or top:K (default: cosine:0.95)
echo     --profile-clusters M    groups:auto, groups:F or kmeans:K (default: groups:auto)
echo.
echo   REPL commands:
echo     /train ^<text^>          Fine-tune on inline text
echo     /train-file ^<path^>     Fine-tune on a text file
echo     /save                   Save adapter checkpoint
echo     /reset                  Reinitialise adapters
echo     /status                 Show adapter info
echo     /merge-hint             Explain offline weight merge
echo     Regular input           Chat with adapter applied
echo.
echo   Env overrides: MODEL_PATH LORA_PATH LORA_RANK LORA_ALPHA LORA_LR LORA_MAX_ITERS
echo                  LORA_LOSS_TARGET_TEXT LORA_LOSS_TARGET_QA LORA_STEPS (alias)
echo                  LORA_TRAIN_DEVICE LORA_MICROBATCH PROFILE_MODEL PROFILE_DUPLICATES PROFILE_CLUSTERS
echo                  MAX_TOKENS TEMPERATURE TOP_K TOP_P HEAP USE_GPU
echo.
echo   --health                start the health-monitor sidecar in this JVM
echo   --health-port N         health sidecar port (default 8081, env HEALTH_PORT)
echo.
echo   Examples:
echo     run.bat lora --model-path C:\models\tinyllama.gguf
echo     run.bat lora --model-path C:\models\tinyllama.gguf --lora-rank 16 --heap 8g
echo     run.bat lora --model-path C:\models\tinyllama.gguf --lora-path my.lora
echo     set MODEL_PATH=C:\models\tiny.gguf ^&^& run.bat lora
goto :eof

:lora_done
if "%MODEL%"=="" if "%HF%"=="" (
  echo [ERR] Model path is required.
  echo       Usage: run.bat lora --model-path PATH
  echo          or: run.bat lora --hf REPO[:QUANT]
  exit /b 1
)
if not "%MODEL%"=="" if not exist "%MODEL%" ( echo [ERR] Model not found: "%MODEL%" & exit /b 1 )
call :heap_for_model "%MODEL%"
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1

rem Default alpha = rank when not set
if "%LORA_ALPHA%"=="" set "LORA_ALPHA=%LORA_RANK%"

echo [INFO] Starting LoRA fine-tuning REPL  (rank=%LORA_RANK%  alpha=%LORA_ALPHA%  lr=%LORA_LR%  max-iters=%LORA_MAX_ITERS%  loss-target-text=%LORA_LOSS_TARGET_TEXT%  heap=%HEAP%  gpu=%USE_GPU%)
if not "%LORA_PATH_VAL%"=="" echo [INFO] Adapter file: %LORA_PATH_VAL%
if /i "%VERBOSE%"=="true" echo [WARN] Verbose mode ON
echo.

set "VERBOSE_FLAG="
if /i "%VERBOSE%"=="true" set "VERBOSE_FLAG=--verbose"

set "GPU_FLAG=--gpu"
if /i "%USE_GPU%"=="false" set "GPU_FLAG=--cpu"

set "LORA_PATH_FLAG="
if not "%LORA_PATH_VAL%"=="" set "LORA_PATH_FLAG=--lora-path %LORA_PATH_VAL%"
set "PROFILE_MODEL_FLAG="
if not "%PROFILE_MODEL_VAL%"=="" set "PROFILE_MODEL_FLAG=--profile-model %PROFILE_MODEL_VAL%"
set "PROFILE_DUPLICATES_FLAG="
if not "%PROFILE_DUPLICATES_VAL%"=="" set "PROFILE_DUPLICATES_FLAG=--profile-duplicates %PROFILE_DUPLICATES_VAL%"
set "PROFILE_CLUSTERS_FLAG="
if not "%PROFILE_CLUSTERS_VAL%"=="" set "PROFILE_CLUSTERS_FLAG=--profile-clusters %PROFILE_CLUSTERS_VAL%"

set "JFR_ARG_LORA="
if "%JFR_DURATION_LORA%"=="" goto :lora_jfr_skip
set "JFR_ARG_LORA=--jfr %JFR_DURATION_LORA%"
if exist "%JUNO_JFR_SETTINGS%" set "JVM_BASE=%JVM_BASE% -Djuno.jfr.settings=%JUNO_JFR_SETTINGS%"
echo [WARN] JFR enabled -- duration=%JFR_DURATION_LORA%  ^(programmatic recording, metrics auto-printed on exit^)
:lora_jfr_skip

set "CACHE_TYPE_K_ARG="
if not "%CACHE_TYPE_K%"=="" set "CACHE_TYPE_K_ARG=--cache-type-k %CACHE_TYPE_K%"
set "CACHE_TYPE_V_ARG="
if not "%CACHE_TYPE_V%"=="" set "CACHE_TYPE_V_ARG=--cache-type-v %CACHE_TYPE_V%"
set "SCHEDULE_ARG="
if not "%SCHEDULE%"=="" set "SCHEDULE_ARG=--schedule %SCHEDULE%"
set "KV_PAGE_SIZE_ARG="
if not "%KV_PAGE_SIZE%"=="" set "KV_PAGE_SIZE_ARG=--kv-page-size %KV_PAGE_SIZE%"
set "MODEL_ARG="
if not "%MODEL%"=="" set "MODEL_ARG=--model-path %MODEL%"
set "HF_ARG="
if not "%HF%"=="" ( set "HF_ARG=--hf %HF%" & echo [WARN] Resolving --hf %HF% ^(download/cache may take a while^)... )

set "HEALTH_FLAG_LORA="
if /i "%HEALTH_LORA%"=="true" (
  set "HEALTH_FLAG_LORA=--health --health-port %HEALTH_PORT_LORA%"
  echo [WARN] Health sidecar enabled on :!HEALTH_PORT_LORA! -- dashboard at http://localhost:!HEALTH_PORT_LORA!/
)

call :prepend_cuda_path

"%JAVA%" %JVM_BASE% -Xms512m "-Xmx%HEAP%" -jar "%JUNO_PLAYER_JAR%" %MODEL_ARG% %HF_ARG% --lora --lora-rank %LORA_RANK% --lora-alpha %LORA_ALPHA% --lora-lr %LORA_LR% --lora-max-iters %LORA_MAX_ITERS% --lora-loss-target-text %LORA_LOSS_TARGET_TEXT% --lora-loss-target-qa %LORA_LOSS_TARGET_QA% --lora-steps-qa %LORA_MAX_ITERS_QA% --lora-early-stop %LORA_EARLY_STOP% --lora-targets %LORA_TARGETS% --lora-gradient-accumulation %LORA_GRADIENT_ACCUMULATION% --lora-max-grad-norm %LORA_MAX_GRAD_NORM% --lora-lr-schedule %LORA_LR_SCHEDULE% --lora-warmup-steps %LORA_WARMUP_STEPS% --lora-min-lr %LORA_MIN_LR% --lora-weight-decay %LORA_WEIGHT_DECAY% --lora-plus-ratio %LORA_PLUS_RATIO% --lora-dropout %LORA_DROPOUT% --lora-seed %LORA_SEED% --lora-validation-split %LORA_VALIDATION_SPLIT% --lora-validation-patience %LORA_VALIDATION_PATIENCE% --lora-validation-min-delta %LORA_VALIDATION_MIN_DELTA% --lora-mode %LORA_MODE% --lora-scaling %LORA_SCALING% --lora-init %LORA_INIT% --lora-chunk-tokens %LORA_CHUNK_TOKENS% --lora-max-train-tokens %LORA_MAX_TRAIN_TOKENS% --lora-train-device %LORA_TRAIN_DEVICE% --lora-microbatch %LORA_MICROBATCH% --max-tokens %MAX_TOKENS% --temperature %TEMPERATURE% --top-k %TOP_K% --top-p %TOP_P% %JFR_ARG_LORA% %CACHE_TYPE_K_ARG% %CACHE_TYPE_V_ARG% %SCHEDULE_ARG% %KV_PAGE_SIZE_ARG% %LORA_PATH_FLAG% %PROFILE_MODEL_FLAG% %PROFILE_DUPLICATES_FLAG% %PROFILE_CLUSTERS_FLAG% %GPU_FLAG% %HEALTH_FLAG_LORA% %VERBOSE_FLAG%
goto :eof

rem ============================================================================
rem  test
rem ============================================================================
:test

set "MODEL=%MODEL_PATH%"
rem HEAP left empty on purpose: :heap_for_model derives it from the model file.
if "%PTYPE%"=="" set "PTYPE=all"
set "JFR_DURATION_TEST="
set "MULTI_TURN_MIN_TEST="

:test_parse
if "%~1"=="" goto :test_done
if /i "%~1"=="--model-path" ( set "MODEL=%~2" & shift & shift & goto :test_parse )
if /i "%~1"=="--heap"       ( set "HEAP=%~2"  & shift & shift & goto :test_parse )
if /i "%~1"=="--pType"      ( set "PTYPE=%~2" & shift & shift & goto :test_parse )
if /i "%~1"=="--ptype"      ( set "PTYPE=%~2" & shift & shift & goto :test_parse )
if /i "%~1"=="--jfr"        ( set "JFR_DURATION_TEST=%~2" & shift & shift & goto :test_parse )
if /i "%~1"=="--multi-turn-min-prompt-tokens" ( set "MULTI_TURN_MIN_TEST=%~2" & shift & shift & goto :test_parse )
if /i "%~1"=="--help" goto :test_help
if not "%~1"=="" if "%MODEL%"=="" if exist "%~1" ( set "MODEL=%~1" & shift & goto :test_parse )
echo [ERR] Unknown test flag: %~1
echo       Run: run.bat test --help
exit /b 1

:test_help
echo.
echo   Usage: run.bat test --model-path PATH [flags]
echo      or: run.bat test PATH
echo.
echo   Runs ModelLiveRunner - 9 real-model checks, exits 0 or 1.
echo.
echo   Pipeline-parallel (tests 1-6):
echo     1. hello greeting coherence
echo     2. no raw SentencePiece markers
echo     3. question response is non-empty
echo     4. greedy sampling is deterministic
echo     5. multi-turn conversation accumulates context (at least 21 prompt tokens;
echo        --multi-turn-min-prompt-tokens changes the bar)
echo     6. FLOAT16 pipeline produces non-empty output
echo   Tensor-parallel (tests 7-8):
echo     7. tensor-parallel generation via AllReduce
echo     8. tensor-parallel greedy determinism
echo   In-process (test 9, every --pType; on the GPU when one is present):
echo     9. a 512-token prompt prefilled as one window, in 32-token chunks and
echo        one token at a time gives the same first token
echo.
echo   --pType pipeline^|tensor^|all   filter cluster tests (default: all)
echo   --heap SIZE                    (default: derived from model size)
echo   --multi-turn-min-prompt-tokens N  fewest prompt tokens check 5 accepts
echo                                  (default 21; DeepSeek-R1's compact format takes 20)
echo   --jfr DURATION                 Java Flight Recording  e.g. 5m 30s 1h
echo                                  Records from start, writes juno-^<timestamp^>.jfr on exit
goto :eof

:test_done
if "%MODEL%"=="" (
  echo [ERR] Model path is required.
  echo       Usage: run.bat test --model-path PATH
  exit /b 1
)
if not exist "%MODEL%" ( echo [ERR] Model not found: "%MODEL%" & exit /b 1 )
call :heap_for_model "%MODEL%"
call :require_jar "%LIVE_JAR%" "juno-master"
if errorlevel 1 exit /b 1

echo [INFO] Running ModelLiveRunner  (pType=%PTYPE%  heap=%HEAP%)
echo.

set "JFR_FLAG_TEST="
if "%JFR_DURATION_TEST%"=="" goto :test_jfr_skip
for /f "tokens=2 delims==" %%T in ('wmic os get localdatetime /value 2^>nul ^| find "="') do set "DT=%%T"
set "JFR_TS=!DT:~0,8!-!DT:~8,6!"
set "JFR_SETTINGS_TEST=%JUNO_JFR_SETTINGS%"
if not exist "%JFR_SETTINGS_TEST%" (
  echo [WARN] JFR settings file not found: %JFR_SETTINGS_TEST% -- falling back to the JDK default settings.
  echo [WARN] This run is not comparable with one taken under the Juno settings.
  set "JFR_SETTINGS_TEST=default"
)
set "JFR_FLAG_TEST=-XX:StartFlightRecording=duration=%JFR_DURATION_TEST%,filename=juno-!JFR_TS!.jfr,settings=!JFR_SETTINGS_TEST!,dumponexit=true"
echo [WARN] JFR enabled -- duration=%JFR_DURATION_TEST%  output=juno-!JFR_TS!.jfr
:test_jfr_skip

set "MULTI_TURN_FLAG_TEST="
if not "%MULTI_TURN_MIN_TEST%"=="" set "MULTI_TURN_FLAG_TEST=-Djuno.live.multiTurnMinPromptTokens=%MULTI_TURN_MIN_TEST%"
"%JAVA%" %JVM_BASE% -Xms512m "-Xmx%HEAP%" "-DpType=%PTYPE%" %MULTI_TURN_FLAG_TEST% "-Djuno.node.heap=%HEAP%" %JFR_FLAG_TEST% -cp "%LIVE_JAR%" cab.ml.juno.master.ModelLiveRunner "%MODEL%"
goto :eof

rem ============================================================================
rem  merge — bake a .lora adapter into a new standalone GGUF
rem ============================================================================
:merge

set "MODEL=%MODEL_PATH%"
set "LORA_PATH_VAL="
set "OUTPUT="
rem HEAP left empty on purpose: :heap_for_model derives it from the model file.
rem CPU unless JUNO_USE_GPU=true, as in run.sh: the GPU only puts the CUDA
rem runtime on PATH for the merge.
set "USE_GPU=false"
if /i "%JUNO_USE_GPU%"=="true" set "USE_GPU=true"

:merge_parse
if "%~1"=="" goto :merge_done
if /i "%~1"=="--model-path" ( set "MODEL=%~2"         & shift & shift & goto :merge_parse )
if /i "%~1"=="--lora-path"  ( set "LORA_PATH_VAL=%~2" & shift & shift & goto :merge_parse )
if /i "%~1"=="--output"     ( set "OUTPUT=%~2"        & shift & shift & goto :merge_parse )
if /i "%~1"=="--heap"       ( set "HEAP=%~2"          & shift & shift & goto :merge_parse )
if /i "%~1"=="--help" ( goto :merge_help )
if /i "%~1"=="-h"     ( goto :merge_help )
echo [ERR] Unknown merge flag: %~1
echo       Run: run.bat merge --help
exit /b 1

:merge_help
echo.
echo   Usage: run.bat merge --model-path PATH [options]
echo.
echo   Options:
echo     --model-path PATH    Source GGUF or llamafile (required)
echo     --lora-path PATH     Trained .lora checkpoint (default: ^<model^>.lora)
echo     --output PATH        Output GGUF path (default: ^<model^>-merged.gguf)
echo     --heap SIZE          JVM heap, e.g. 4g (default: derived from model size)
echo.
echo   Example:
echo     run.bat merge --model-path C:\models\tinyllama.gguf
echo     run.bat merge --model-path C:\models\tinyllama.gguf --lora-path my.lora --output merged.gguf
echo.
goto :eof

:merge_done
if "%MODEL%"=="" (
  echo [ERR] Model path is required.
  echo       Usage: run.bat merge --model-path PATH
  exit /b 1
)
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1

call :heap_for_model "%MODEL%"
echo [INFO] Starting LoRA merge  (heap=%HEAP%)

set "LORA_PATH_FLAG_MERGE="
if not "%LORA_PATH_VAL%"=="" set "LORA_PATH_FLAG_MERGE=--lora-path %LORA_PATH_VAL%"
set "OUTPUT_FLAG_MERGE="
if not "%OUTPUT%"=="" set "OUTPUT_FLAG_MERGE=--output %OUTPUT%"

call :prepend_cuda_path

"%JAVA%" "-Xmx%HEAP%" -cp "%JUNO_PLAYER_JAR%" cab.ml.juno.player.LoraMergeMain --model-path "%MODEL%" %LORA_PATH_FLAG_MERGE% %OUTPUT_FLAG_MERGE%
goto :eof

rem ============================================================================
rem  quantize -- write a quantized copy of an F32, F16 or BF16 GGUF
rem ============================================================================
:quantize

set "MODEL=%MODEL_PATH%"
set "QTYPE="
set "OUTPUT="
rem The source is read through a mapping, one chunk of rows at a time: 4g unless HEAP or --heap says otherwise.
if "%HEAP%"=="" set "HEAP=4g"

:quantize_parse
if "%~1"=="" goto :quantize_done
if /i "%~1"=="--model-path" ( set "MODEL=%~2"  & shift & shift & goto :quantize_parse )
if /i "%~1"=="--type"       ( set "QTYPE=%~2"  & shift & shift & goto :quantize_parse )
if /i "%~1"=="--output"     ( set "OUTPUT=%~2" & shift & shift & goto :quantize_parse )
if /i "%~1"=="--heap"       ( set "HEAP=%~2"   & shift & shift & goto :quantize_parse )
if /i "%~1"=="--help" ( goto :quantize_help )
if /i "%~1"=="-h"     ( goto :quantize_help )
echo [ERR] Unknown quantize flag: %~1
echo       Run: run.bat quantize --help
exit /b 1

:quantize_help
echo.
echo   Usage: run.bat quantize --model-path PATH --type TYPE [options]
echo.
echo   Options:
echo     --model-path PATH    Source GGUF or llamafile with F32, F16 or BF16 weights (required)
echo     --type TYPE          Q8_0, Q6_K, Q5_1, Q5_K, Q5_0, Q4_1, Q4_K, Q4_0, Q3_K or Q2_K (required)
echo     --output PATH        Output GGUF path (default: ^<model^>-^<TYPE^>.gguf); never the model file
echo     --heap SIZE          JVM heap, e.g. 4g (default: 4g)
echo.
echo   Every tensor of two or more dimensions is encoded to TYPE, except:
echo     - the output projection gets Q6_K when TYPE has fewer bits per weight;
echo     - Q2_K writes the attention value and output and the feed-forward matrices
echo       in Q3_K, as published Q2_K files do (a small model is unusable otherwise);
echo     - a row length that is not a multiple of 256 takes a 32-weight format
echo       (Q2_K, Q3_K -^> Q4_0; Q4_K -^> Q5_0; Q5_K -^> Q5_1; Q6_K -^> Q8_0), and one
echo       that is not a multiple of 32 keeps its type;
echo     - one-dimensional tensors and expert routers keep their type.
echo   IQ formats are read but not written (they need importance data). A source
echo   whose weights are already quantized is refused.
echo.
echo   Example:
echo     run.bat quantize --model-path C:\models\tinyllama-f16.gguf --type Q4_K
echo.
goto :eof

:quantize_done
if "%MODEL%"=="" (
  echo [ERR] Model path is required.
  echo       Usage: run.bat quantize --model-path PATH --type TYPE
  exit /b 1
)
if "%QTYPE%"=="" (
  echo [ERR] Quantization type is required.
  echo       Usage: run.bat quantize --model-path PATH --type TYPE
  exit /b 1
)
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1
echo [INFO] Starting quantize  (heap=%HEAP%)
if not "%OUTPUT%"=="" goto :quantize_with_output
"%JAVA%" "-Xmx%HEAP%" -cp "%JUNO_PLAYER_JAR%" cab.ml.juno.player.QuantizeMain --model-path "%MODEL%" --type "%QTYPE%"
goto :eof
:quantize_with_output
"%JAVA%" "-Xmx%HEAP%" -cp "%JUNO_PLAYER_JAR%" cab.ml.juno.player.QuantizeMain --model-path "%MODEL%" --type "%QTYPE%" --output "%OUTPUT%"
goto :eof

rem ============================================================================
rem  lora-import — convert a GGUF LoRA adapter into a Juno .lora v2 checkpoint
rem ============================================================================
:lora_import

set "GGUF_IN="
set "LORA_OUT="
set "ALPHA_VAL="
rem HEAP left empty on purpose: :heap_for_model derives it from the model file.

:lora_import_parse
if "%~1"=="" goto :lora_import_done
if /i "%~1"=="--gguf"  ( set "GGUF_IN=%~2"  & shift & shift & goto :lora_import_parse )
if /i "%~1"=="--out"   ( set "LORA_OUT=%~2" & shift & shift & goto :lora_import_parse )
if /i "%~1"=="--alpha" ( set "ALPHA_VAL=%~2" & shift & shift & goto :lora_import_parse )
if /i "%~1"=="--heap"  ( set "HEAP=%~2"     & shift & shift & goto :lora_import_parse )
if /i "%~1"=="--help" ( goto :lora_import_help )
if /i "%~1"=="-h"     ( goto :lora_import_help )
echo [ERR] Unknown lora-import flag: %~1
echo       Run: run.bat lora-import --help
exit /b 1

:lora_import_help
echo.
echo   Usage: run.bat lora-import --gguf adapter.gguf --out x.lora [options]
echo.
echo   Options:
echo     --gguf PATH    Source GGUF LoRA adapter (required)
echo     --out PATH     Destination .lora v2 checkpoint (required)
echo     --alpha N      Override alpha for every imported adapter (default:
echo                    GGUF metadata if present, else alpha == rank)
echo     --heap SIZE    JVM heap, e.g. 4g (default: derived from model size)
echo.
echo   Example:
echo     run.bat lora-import --gguf hub-adapter.gguf --out hub-adapter.lora
echo.
goto :eof

:lora_import_done
if "%GGUF_IN%"=="" (
  echo [ERR] GGUF adapter path is required.
  echo       Usage: run.bat lora-import --gguf adapter.gguf --out x.lora
  exit /b 1
)
if "%LORA_OUT%"=="" (
  echo [ERR] Output .lora path is required.
  echo       Usage: run.bat lora-import --gguf adapter.gguf --out x.lora
  exit /b 1
)
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1

call :heap_for_model "%GGUF%"
echo [INFO] Importing GGUF LoRA adapter  (heap=%HEAP%)

set "ALPHA_FLAG_IMPORT="
if not "%ALPHA_VAL%"=="" set "ALPHA_FLAG_IMPORT=--alpha %ALPHA_VAL%"

"%JAVA%" "-Xmx%HEAP%" -cp "%JUNO_PLAYER_JAR%" cab.ml.juno.player.LoraImportMain --gguf "%GGUF_IN%" --out "%LORA_OUT%" %ALPHA_FLAG_IMPORT%
goto :eof

rem ============================================================================
rem  gguf-info -- dump a GGUF's full metadata and tensor layout
rem ============================================================================
:gguf_info
set "MODEL="
set "MMPROJ="

:gguf_info_parse
if "%~1"=="" goto :gguf_info_done
if /i "%~1"=="--model-path"  ( set "MODEL=%~2"  & shift & shift & goto :gguf_info_parse )
if /i "%~1"=="--mmproj-path" ( set "MMPROJ=%~2" & shift & shift & goto :gguf_info_parse )
if /i "%~1"=="--help" goto :gguf_info_help
if /i "%~1"=="-h"     goto :gguf_info_help
if "%MODEL%"==""  ( set "MODEL=%~1"  & shift & goto :gguf_info_parse )
if "%MMPROJ%"=="" ( set "MMPROJ=%~1" & shift & goto :gguf_info_parse )
echo [ERR] Unknown gguf-info argument: %~1
echo       Run: run.bat gguf-info --help
exit /b 1

:gguf_info_help
echo.
echo   Usage: run.bat gguf-info --model-path PATH [--mmproj-path PATH]
echo      or: run.bat gguf-info PATH [MMPROJ_PATH]
echo.
echo   Dumps a GGUF file's full metadata (all keys, alphabetical) and full
echo   tensor list (name, shape, quantisation type, declaration order) as
echo   plain text.
echo.
echo   Example:
echo     run.bat gguf-info --model-path C:\models\llava-v1.5-7b-Q4_K.gguf --mmproj-path C:\models\llava-v1.5-7b-mmproj-Q4_0.gguf
echo.
goto :eof

:gguf_info_done
if "%MODEL%"=="" (
  echo [ERR] Model path is required.
  echo       Usage: run.bat gguf-info --model-path PATH [--mmproj-path PATH]
  exit /b 1
)
if not exist "%MODEL%" ( echo [ERR] Model file not found: "%MODEL%" & exit /b 1 )
if not "%MMPROJ%"=="" if not exist "%MMPROJ%" ( echo [ERR] mmproj file not found: "%MMPROJ%" & exit /b 1 )
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1
if not "%MMPROJ%"=="" goto :gguf_info_with_mmproj
"%JAVA%" -cp "%JUNO_PLAYER_JAR%" cab.ml.juno.player.GgufInfoMain "%MODEL%"
goto :eof
:gguf_info_with_mmproj
"%JAVA%" -cp "%JUNO_PLAYER_JAR%" cab.ml.juno.player.GgufInfoMain "%MODEL%" "%MMPROJ%"
goto :eof

rem ============================================================================
rem  ret-eval -- score retrieval modes on your documents (RetrievalEvalMain parses its own flags)
rem ============================================================================
:ret_eval
set "RETRIEVAL_JAR=%DIR%\retrieval\target\retrieval-%JUNO_VERSION%.jar"
call :require_jar "%JUNO_PLAYER_JAR%" "juno-player"
if errorlevel 1 exit /b 1
call :require_jar "%RETRIEVAL_JAR%" "retrieval"
if errorlevel 1 exit /b 1
set "RET_ARGS="
:ret_eval_args
if "%~1"=="" goto :ret_eval_run
set RET_ARGS=%RET_ARGS% "%~1"
shift
goto :ret_eval_args
:ret_eval_run
"%JAVA%" %JVM_BASE% -cp "%JUNO_PLAYER_JAR%;%RETRIEVAL_JAR%" cab.ml.juno.retrieval.eval.RetrievalEvalMain %RET_ARGS%
exit /b %errorlevel%

rem ============================================================================
rem  health -- standalone health-monitor HTTP server (no model required)
rem ============================================================================
rem Accepts node health probes via POST /health/probe and serves a cluster
rem overview via GET /health and per-node circuit states via GET /health/circuits.
:health
set "HEALTH_PORT_VAL=%HEALTH_PORT%"
if "%HEALTH_PORT_VAL%"=="" set "HEALTH_PORT_VAL=8081"
set "HEALTH_STALE_MS_VAL=%HEALTH_STALE_MS%"
if "%HEALTH_STALE_MS_VAL%"=="" set "HEALTH_STALE_MS_VAL=15000"
set "HEALTH_WARN_VAL=%HEALTH_WARN%"
if "%HEALTH_WARN_VAL%"=="" set "HEALTH_WARN_VAL=0.90"
set "HEALTH_CRITICAL_VAL=%HEALTH_CRITICAL%"
if "%HEALTH_CRITICAL_VAL%"=="" set "HEALTH_CRITICAL_VAL=0.98"
set "HEALTH_HEAP=%HEAP%"
if "%HEALTH_HEAP%"=="" set "HEALTH_HEAP=512m"

:health_parse
if "%~1"=="" goto :health_done
if /i "%~1"=="--port"     ( set "HEALTH_PORT_VAL=%~2"     & shift & shift & goto :health_parse )
if /i "%~1"=="--stale-ms" ( set "HEALTH_STALE_MS_VAL=%~2" & shift & shift & goto :health_parse )
if /i "%~1"=="--warn"     ( set "HEALTH_WARN_VAL=%~2"     & shift & shift & goto :health_parse )
if /i "%~1"=="--critical" ( set "HEALTH_CRITICAL_VAL=%~2" & shift & shift & goto :health_parse )
if /i "%~1"=="--heap"     ( set "HEALTH_HEAP=%~2"         & shift & shift & goto :health_parse )
if /i "%~1"=="--help" goto :health_help
echo [ERR] Unknown health flag: %~1
echo       Run: run.bat health --help
exit /b 1

:health_help
echo.
echo   Usage: run.bat health [flags]
echo.
echo   Starts the Juno health-monitor HTTP server.
echo   No model file required.  Nodes push probes; the coordinator polls.
echo.
echo   API:
echo     POST /health/probe           Accept a NodeHealth snapshot
echo     GET  /health                 Cluster overview (status + all nodes)
echo     GET  /health/nodes/{nodeId}  Single-node detail
echo     GET  /health/circuits        Per-node circuit-breaker states
echo.
echo   Flags:
echo     --port N          HTTP listen port                (default: 8081)
echo     --stale-ms N      ms before a node is stale       (default: 15000)
echo     --warn F          VRAM warning threshold 0-1      (default: 0.90)
echo     --critical F      VRAM critical threshold 0-1     (default: 0.98)
echo     --heap SIZE       JVM heap e.g. 256m 512m 1g      (default: 512m)
echo.
echo   Environment variable equivalents:
echo     HEALTH_PORT  HEALTH_STALE_MS  HEALTH_WARN  HEALTH_CRITICAL  HEAP
echo.
echo   Examples:
echo     run.bat health
echo     run.bat health --port 9090 --stale-ms 30000
echo     set HEALTH_PORT=9090 ^&^& run.bat health
echo.
goto :eof

:health_done
call :require_jar "%HEALTH_JAR%" "juno-health"
if errorlevel 1 exit /b 1
echo [INFO] Starting Juno health server  (port=%HEALTH_PORT_VAL%  stale_ms=%HEALTH_STALE_MS_VAL%  warn=%HEALTH_WARN_VAL%  critical=%HEALTH_CRITICAL_VAL%  heap=%HEALTH_HEAP%)
echo.
"%JAVA%" %JVM_BASE% -Xms64m "-Xmx%HEALTH_HEAP%" -jar "%HEALTH_JAR%" --port %HEALTH_PORT_VAL% --stale-ms %HEALTH_STALE_MS_VAL% --warn %HEALTH_WARN_VAL% --critical %HEALTH_CRITICAL_VAL%
goto :eof

rem ============================================================================
rem  Usage
rem ============================================================================
:usage
echo.
echo juno runtime launcher  (Windows, no Maven - uses pre-built jars)
echo   Java:       %JAVA%
echo   juno-player jar: %JUNO_PLAYER_JAR%
echo   juno-master jar: %LIVE_JAR%
echo   health jar:      %HEALTH_JAR%
echo.
echo   Build first (one time):
echo     mvn clean package -DskipTests
echo.
echo   run.bat --model-path PATH            cluster (default)
echo   run.bat cluster --model-path PATH    3-node cluster + REPL
echo   run.bat local   --model-path PATH    in-process REPL (single JVM)
echo   run.bat lora    --model-path PATH    LoRA fine-tuning REPL (adapter kept separate)
echo   run.bat test    --model-path PATH    8 smoke checks
echo   run.bat merge   --model-path PATH    bake a .lora adapter into a new GGUF
echo   run.bat quantize --model-path PATH --type TYPE   quantized copy of an F32/F16/BF16 GGUF
echo   run.bat lora-import --gguf FILE --out x.lora   convert a GGUF LoRA adapter to .lora v2
echo   run.bat gguf-info --model-path PATH  dump a GGUF's full metadata and tensor layout
echo   run.bat ret-eval --docs DIR --questions FILE  score retrieval modes, write report.html
echo   run.bat health                       standalone health-monitor HTTP server
echo.
echo   Backend flags (cluster/local/lora):
echo     --gpu          use GPU when available (default)
echo     --cpu          use CPU only
echo.
echo   Env overrides: MODEL_PATH  DTYPE  MAX_TOKENS  TEMPERATURE  TOP_K  TOP_P  HEAP  NODES
echo                  LORA_PATH  LORA_RANK  LORA_ALPHA  LORA_LR  LORA_STEPS  USE_GPU  API_PORT
echo   --jfr DURATION    Java Flight Recording  e.g. 5m 30s 1h  (all commands)
echo   --api-port N      start REST API server on port N  (cluster, local)
echo   --embeddings      enable POST /v1/embeddings  (cluster, local; cluster fails closed)
echo   --pooling mean^|cls^|last  /v1/embeddings pooling  (default: mean)
echo   --health          start the health-monitor sidecar  (cluster, local, lora)
echo   --health-port N   health sidecar port  (default: 8081, env HEALTH_PORT)
echo.
echo   Run 'run.bat ^<command^> --help' for all flags of that command.
echo.
goto :eof

rem ============================================================================
rem  Helpers
rem ============================================================================

:find_java
if "%JAVA_HOME%"=="" goto :find_java_where
if not exist "%JAVA_HOME%\bin\java.exe" goto :find_java_where
set "JAVA=%JAVA_HOME%\bin\java.exe"
exit /b 0
:find_java_where
for /f "usebackq tokens=* delims=" %%J in (`where java 2^>nul`) do (
  if not defined JAVA set "JAVA=%%J"
)
if not defined JAVA (
  echo [ERR] JDK not found. Install from https://adoptium.net and set JAVA_HOME.
  exit /b 1
)
exit /b 0

:check_java_version
set "JAVAVER_RAW="
set "_JVER_OUT=%TEMP%\juno_jver_%RANDOM%.txt"
"%JAVA%" -version 2>"%_JVER_OUT%"
for /f "usebackq tokens=3 delims= " %%V in ("%_JVER_OUT%") do if not defined JAVAVER_RAW set "JAVAVER_RAW=%%V"
del /f /q "%_JVER_OUT%" >nul 2>&1
if not defined JAVAVER_RAW goto :java_ver_unknown
set "JAVAVER=%JAVAVER_RAW:"=%"
set "JAVAMAJOR="
for /f "tokens=1 delims=." %%M in ("%JAVAVER%") do set "JAVAMAJOR=%%M"
if "%JAVAMAJOR%"=="" goto :java_ver_unknown
if %JAVAMAJOR% LSS 25 goto :java_ver_old
exit /b 0
:java_ver_unknown
echo [WARN] Unable to determine Java version. Continuing.
exit /b 0
:java_ver_old
echo [ERR] JDK 25+ required.
exit /b 1

:require_jar
if not exist %1 (
  echo [ERR] %~2 jar not found: %~1
  echo       Build first: mvn clean package -DskipTests
  exit /b 1
)
exit /b 0