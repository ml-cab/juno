# AGENTS.md

Juno: distributed LLM inference and LoRA fine-tuning in pure Java (Maven multi-module, `cab.ml`).
No Spring (REST is Javalin), no Python. GPU access is Panama FFI, not JNI.

## Toolchain

- JDK 25+, Maven 3.8+. There is no Maven wrapper, no CI workflow, no linter/formatter config: local `mvn` is the only gate.
- Java sources are tab-indented.
- The Vector API is incubating: javac and every JVM that runs the kernels need `--add-modules jdk.incubator.vector` (already set in the root `pom.xml`, `node` surefire, `scripts/run.sh`, `scripts/run.bat`, `ClusterHarness`). Keep these in sync when touching JVM flags.

## Commands

```bash
mvn clean package -DskipTests      # build; required before ./juno (launcher uses jars in */target, no Maven)
mvn test -pl tokenizer,lora,node,coordinator,sampler,kvcache,health,registry,vision,metrics,juno-player
                                   # unit tests: no model, no GPU
mvn test -pl node -am -Dtest=GgufQuantizerTest -Dsurefire.failIfNoSpecifiedTests=false
                                   # one test class (-am builds sibling modules; flag stops them failing on "no tests")
mvn verify -pl juno-master         # integration tests (*IT, failsafe): forks 3 node JVMs in stub mode
mvn verify -pl juno-master -Pintegration -DMODELS=/abs/a.gguf,/abs/b.gguf   # ModelLiveRunnerIT only
mvn verify -pl juno-master -Pgpu -Dit.model.path=/abs/model.gguf            # CUDA ITs only
mvn test -pl node -Dgroups=gpu     # CUDA unit tests (@Tag("gpu")); -Dgroups=rocm for AMD
./juno test --model-path /abs/model.gguf   # the same 12 live checks as ModelLiveRunnerIT, exits 0/1
```

- `-pl <module>` without `-am` resolves sibling modules from `~/.m2`; use `-am` or `mvn install -DskipTests` first after changing an upstream module.
- `*LiveTest` classes look for GGUF files under `models/` at the repo root (git-ignored) and skip when absent. A green run without models has not exercised them.
- GPU tests skip through JUnit assumptions when no device or library is found, and the build stays green: read the skipped counts in `node/target/surefire-reports`.
- `./juno test` takes extra JVM options from `JUNO_JVM_OPTS`. To force the AMD backend: `JUNO_JVM_OPTS='-DJUNO_USE_GPU=true -Djuno.gpu.backend=rocm'`; `-DJUNO_USE_GPU=false` runs on the CPU. `JUNO_GPU_LAYERS=N` (environment) limits the layers each node puts on the GPU; the tensor-parallel checks load the whole model in each of 3 nodes.
- `juno-master` profiles use `<excludes combine.self="override" />`; a plain empty `<excludes/>` merges with the default exclusions and failsafe runs nothing while reporting success.

## Layout

- Dependency direction: `juno-master`/`juno-node` (shaded deploy jars) -> `juno-player` (CLI `ConsoleMain`, cluster harness, `JunoPlayer`/`LoraTrainer`/`JunoHttpClient` facades) -> `coordinator` (scheduler, generation loop, REST) -> `node` (GGUF, transformer handlers, CPU kernels, CUDA/ROCm FFI) -> `lora`, `kvcache`, `registry`, `api`. `vision` depends on `node`, `registry`, `tokenizer`.
- `api` is generated code: edit `api/src/main/resources/openapi.yaml` and the `.proto` under `api/src/main/proto`, never `target/generated-sources`. Generation is skipped when inputs are unchanged; after changing `protobuf.version` or `grpc.version` run `mvn clean`.
- CUDA kernels: sources in `node/src/main/cuda/*.cu`, compiled PTX committed in `node/src/main/resources/cab/ml/juno/node/*.ptx`. The build does not run `nvcc`; after editing a `.cu`, regenerate its `.ptx` with the `nvcc -ptx -arch=compute_61 -O3` command in that file's header and commit both.
- `./juno` -> `scripts/run.sh` (Linux/macOS) or `scripts/run.bat` (Windows). They are parallel implementations: a new command or flag goes into both.
- A new module must be added to the root `pom.xml` (`<modules>` and `dependencyManagement`) and to `juno-bom/pom.xml`.
- The hardware validation kit, AWS scripts and regression gates live in the separate `juno-test-kit` repo; nothing here depends on it.

## Documentation is part of the change

- `juno-documentation/` (MyST book, published at ml.cab/juno-documentation) describes every flag, endpoint, default and limitation. A change that adds or alters one updates its chapter in the same commit.
- Chapters are `partN/NN-slug.md`, start with a label like `(ch-4-3)=`, and cross-link as `[Chapter 4.3](#ch-4-3)`. A new chapter also goes into `myst.yml`, `index.md` and the neighbours' nav footers. Build: `juno-documentation/build.sh build-only` (needs Node >= 22 or downloads one).
- Doc writing rules: no other inference engines' product names, no internal planning-stage names, no throughput figures in prose, no emoji marks (use dashes), Mermaid instead of ASCII diagrams.
- Root `CLA.md`, `CONTRIBUTORS.md`, `FUNDING.md`, `GOVERNANCE.md`, `Legal.md`, `RELEASE_NOTES.md`, `SECURITY.md` mirror book chapters; edit both.
- `CHANGELOG.md` gets a new `**Session N** - ...` entry at the top for each change (features, corrections, docs touched, tests added). It is ~300 KB: read only the head.

## Git

- `main` is released code only. Work targets the active `release-X.Y.Z` branch via a feature branch `NNN-short-description` (NNN = GitHub issue number).
- Commit messages start with the issue: `#43 fix dots in offending blocks on Windows`. PRs are squash-merged.
- A release branch carries its own version in every pom (`grep -m1 '<version>' pom.xml`); it is set once when the branch is created (`mvn versions:set -DnewVersion=X.Y.Z -DgenerateBackupPoms=false`). Do not change versions as part of other work.
- Releases (`scripts/release.sh`, `-Prelease-sign`, `-Pcentral-publish`) are maintainer-only and need GPG and Central credentials.
