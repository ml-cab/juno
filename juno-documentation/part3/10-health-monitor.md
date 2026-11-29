(ch-3-10)=
# 3.10. Health Monitor

Nodes report their health (heap and, on a GPU, device memory) to a health monitor, which keeps
the latest probe per node, marks a node stale when it stops reporting, and opens a circuit for a
node whose device memory crosses the critical threshold.

## Inside the console JVM (`--health`)

```bash
./juno --model-path /path/to/model.gguf --health
./juno local --model-path /path/to/model.gguf --health --health-port 9091
```

`--health` starts the monitor as a sidecar in the console JVM, on `--health-port` (default
`8081`, env `HEALTH_PORT`); the nodes of a local cluster report to it. A value that is not a port
from 1 to 65535 is refused.

## Standalone (`health` command)

```bash
./juno health --port 8081 --stale-ms 15000 --warn 0.90 --critical 0.98
```

Runs the monitor alone, with no model, for nodes deployed elsewhere.

| Flag | Default | Env | Meaning |
|---|---|---|---|
| `--port N` | `8081` | `HEALTH_PORT` | HTTP listen port |
| `--stale-ms N` | `15000` | `HEALTH_STALE_MS` | Time without a probe after which a node is stale |
| `--warn F` | `0.90` | `HEALTH_WARN` | Device-memory warning threshold (fraction) |
| `--critical F` | `0.98` | `HEALTH_CRITICAL` | Device-memory critical threshold; opens the node's circuit |
| `--heap SIZE` | | `HEAP` | JVM heap |

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/health/probe` | A node posts its probe |
| `GET` | `/health` | Latest state of every node |
| `GET` | `/health/circuits` | Circuit state per node |

The coordinator's own health views (`/health-ui`, `/health-data`, `/v1/cluster/health`) are listed
in [Chapter 5.1](#ch-5-1).

## See also

- [Chapter 3.1 -- Commands](#ch-3-1)
- [Chapter 5.1 -- Juno Native API](#ch-5-1)
- [Chapter 6.1 -- On-Prem Cluster](#ch-6-1)

---

[<- 3.9 Models: Hugging Face, Chat Templates, Inspection](#ch-3-9) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [4.1 Concepts ->](#ch-4-1)
