(ch-6-1)=
# 6.1. On-Prem Cluster

Run `juno-master` as the coordinator and `juno-node` on each worker, connected by gRPC (systemd
or your own process manager). Parallelism modes and byte-order flags match the local cluster
harness behavior described in [Cluster mode](#ch-3-4); topology and
components are in [Distributed inference](#ch-2-2). The AWS
automation under `scripts/aws/` of the public [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit)
repository is optional cloud packaging of the same two roles; see
[AWS deployment](#ch-6-2) if you want that instead of managing hosts directly.

## Roles

- **`juno-master`**: shaded coordinator jar. Runs `RequestScheduler`, `GenerationLoop`, and the
  REST/health surface.
- **`juno-node`**: shaded worker jar. Loads one model shard and serves forward-pass RPCs to the
  coordinator.

## Configuration parity with local cluster mode

All flags, environment variable overrides, and byte-order behavior described in
[CLI flags](#ch-3-2) apply the same way whether the cluster is forked
in-process by `./juno` or deployed as separate `juno-master` / `juno-node` processes on
different hosts. In particular:

- `--pType pipeline|tensor` selects the same two distribution strategies described in
  [Distributed inference](#ch-2-2).
- `--byteOrder BE|LE` must match across every process; propagate it through your process
  manager's environment configuration the same way `ClusterHarness` and `juno-deploy.sh` do
  automatically for the built-in launchers.
- `--lora-play PATH` applies a pre-trained adapter read-only on every node; see
  [Inference with a trained adapter](#ch-4-4).
- Features that need state the nodes do not have fall back or are refused the same way; see the
  table in [Cluster mode](#ch-3-4).

## Node settings

- **Bind address.** A standalone `juno-node` listens on every interface unless
  `-Dnode.bind=<address>` names one. Put the nodes on a private network or bind them to it: the
  gRPC port has no authentication.
- **Sessions.** With `--session-dir`, each node writes its own layers of a saved session under its
  own directory (a standalone node reads `JUNO_SESSION_DIR`) and the coordinator writes the
  manifest. A session restores on the same nodes with the same layer split, or anywhere the
  directories are shared storage. See [Sessions](#ch-13-4).
- **Logs.** Keep each node's standard error, for example with your process manager; for nodes the
  launcher forks, `JUNO_NODE_LOG_DIR` does this (see [Cluster mode](#ch-3-4)).
- **Heap.** Size each node's heap for its shard; the launchers derive it from the model file.
- **Health.** Point the nodes at a `health` monitor ([Chapter 3.10](#ch-3-10)) to see stale nodes
  and device-memory pressure.

## See also

- [Chapter 3.4 -- Cluster Mode](#ch-3-4)
- [Chapter 2.2 -- Distributed Inference](#ch-2-2)
- [Chapter 6.2 -- AWS Deployment](#ch-6-2)
- [Chapter 6.3 -- Windows Notes](#ch-6-3)

---

[<- 5.5 Embeddings API](#ch-5-5) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [6.2 AWS Deployment ->](#ch-6-2)
