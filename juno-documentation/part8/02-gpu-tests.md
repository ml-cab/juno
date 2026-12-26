(ch-8-2)=
# 8.2. GPU Tests

**GPU tests** (NVIDIA: requires CUDA 12.x and an NVIDIA GPU, Linux):

```bash
mvn test -Dgroups=gpu -pl node -am

mvn verify -Pgpu -Dit.model.path=/path/to/model.gguf -pl juno-master
```

The JVM flags the tests need, native access among them, are set in the modules' `pom.xml`; Maven itself
refuses them on its command line. On a GPU machine leave the device tests out of a CPU run with
`-DexcludedGroups=gpu,rocm`, and run the two one after the other: both open the card.

GPU tests run on Linux only: on Windows Juno has no GPU backend yet ([Chapter 6.3](#ch-6-3)).

**GPU tests** (AMD: requires ROCm 6+ and an AMD GPU):

```bash
mvn test -Dgroups=rocm -pl node -am
```

The CUDA-only kernels (attention, packed weights, the device-resident regions) are tested by the
`gpu` group only, since ROCm has no counterpart for them.

## See also

- [Chapter 8.1 -- Build and Test](#ch-8-1)
- [Chapter 2.4 -- GPU Acceleration](#ch-2-4)
- [Chapter 8.3 -- Hardware Validation Kit](#ch-8-3)

---

[<- 8.1 Build and Test](#ch-8-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [8.3 Hardware Validation Kit ->](#ch-8-3)
