(ch-6-2)=
# 6.2. AWS Deployment

`juno-deploy.sh` is the unified cluster lifecycle script for AWS. It handles bootstrap, start,
stop, teardown, and status for a full Juno cluster on EC2. It lives with `launcher.sh` and `make-ami.sh`
in the public [`juno-test-kit`](https://github.com/ml-cab/juno-test-kit) repository under `scripts/aws/`;
clone it beside your `juno` checkout and run the commands below from that folder (`JUNO_ROOT` points
the scripts at another `juno` checkout).

```mermaid
stateDiagram-v2
    [*] --> NoCluster
    NoCluster --> Provisioned: setup
    Provisioned --> Running: start
    Running --> Provisioned: stop
    Provisioned --> NoCluster: teardown
    Running --> NoCluster: teardown
```

```bash
./launcher.sh juno-deploy.sh setup      [options]
./launcher.sh juno-deploy.sh start
./launcher.sh juno-deploy.sh stop
./launcher.sh juno-deploy.sh teardown
./launcher.sh juno-deploy.sh status
./launcher.sh juno-deploy.sh scan-regions
```

`launcher.sh` sets the AWS credentials and the region (default `eu-north-1`) for the script it
runs and prints the identity it runs as. Use the access keys of an IAM user limited to what these
scripts call: EC2 instances, key pairs, security groups, images and tags, and read access to
Service Quotas. Keep the keys out of version control.

## Setup options

| Option | Default | Description |
|--------|---------|-------------|
| `--instance-type TYPE` | `g4dn.xlarge` | EC2 instance type |
| `--node-count N` | `3` | Number of inference nodes |
| `--coordinator node1\|separate` | `node1` | Co-located or separate coordinator |
| `--model-url URL` | TinyLlama Q4_K_M | Model to download during bootstrap |
| `--ptype pipeline\|tensor` | `pipeline` | Parallelism type |
| `--dtype FLOAT32\|FLOAT16` | `FLOAT16` | Activation wire format |
| `--jfr DURATION` | (none) | JFR on all JVMs, for example `5m` |
| `--lora-play PATH` | (none) | Local path to a `.lora` file. Must be absolute or relative to the working directory; resolved via `realpath`. The file is copied via SCP to every node after bootstrap. |

Each instance gets a gp3 root volume of 30 GB on a CPU type and 50 GB on a GPU type (the CUDA and ROCm
toolkits), the sizes `make-ami.sh` bakes the golden AMI with; a launch never uses less than the AMI's own
snapshot.

## AWS hardware quotas

AWS accounts start with conservative default vCPU limits for On-Demand instances. GPU instance
families (`g4dn`, `g4ad`, `g5`, `p3`) consume vCPUs against these per-region quotas, not against
general-purpose ones. A default account is typically capped at 0 or 32 running GPU vCPUs, which
is not enough to provision even a single-node `g4dn.xlarge` cluster (4 vCPUs each). Without a
quota increase the `setup` command will fail with `InsufficientInstanceCapacity` or
`VcpuLimitExceeded` errors at launch time. Request the increase before running `setup`; approval
usually takes a few minutes to a few hours.

An account on the AWS free plan cannot launch GPU instances at all, whatever its quotas: a
`setup` on such an account fails at launch. Upgrade the account to the paid plan first (Billing
and Cost Management console, "Upgrade plan"); remaining free-plan credits still apply to the
bill. GPU instances are billed per hour while running: `stop` the cluster between runs and
`teardown` when done.

Both GPU families count against one per-region quota, `L-DB2E81BA` (Running On-Demand G and VT
instances), in vCPUs: a `g4dn.xlarge` node has 4, a `g4ad.2xlarge` node 8. Request at least the
node count times that figure; `setup` checks this quota before it launches GPU instances. CPU
instance types such as `m7i-flex.large` count against the standard-instance quota `L-1216C47A`
instead. Quota requests need an administrator of the account; the deploy scripts only read the
quota.

For three NVIDIA `g4dn.xlarge` nodes (12 vCPUs):

```
aws service-quotas request-service-quota-increase   --service-code ec2   --quota-code L-DB2E81BA   --desired-value 12   --region eu-north-1
```

For three AMD Radeon `g4ad.2xlarge` nodes (24 vCPUs):

```
aws service-quotas request-service-quota-increase   --service-code ec2   --quota-code L-DB2E81BA   --desired-value 24   --region eu-north-1
```

The response looks like:

```
{
    "RequestedQuota": {
        "Id": "1234567890abcdefghijklmnopqrstuvwxyz0987",
        "ServiceCode": "ec2",
        "ServiceName": "Amazon Elastic Compute Cloud (Amazon EC2)",
        "QuotaCode": "L-DB2E81BA",
        "QuotaName": "Running On-Demand G and VT instances",
        "DesiredValue": 12.0,
        "Status": "PENDING",
        "Created": "2026-06-04T22:17:29.313000+03:00",
        "Requester": "{\"accountId\":\"123456789098\",\"callerArn\":\"arn:aws:iam::123456789098:user/admin\"}",
        "QuotaArn": "arn:aws:servicequotas:eu-north-1:123456789098:ec2/L-DB2E81BA",
        "GlobalQuota": false,
        "Unit": "None",
        "QuotaRequestedAtLevel": "ACCOUNT"
    }
}

```

To follow the request later:

```
aws service-quotas list-requested-service-quota-change-history --service-code ec2 --region eu-north-1 --query "RequestedQuotas[?QuotaCode=='L-DB2E81BA'].[Status,DesiredValue,Created]" --output table
```

outputs:

```
-------------------------------------------------------------
|          ListRequestedServiceQuotaChangeHistory           |
+--------------+-------+------------------------------------+
|  CASE_OPENED |  12.0 |  2026-04-02T01:56:51.160000+03:00  |
+--------------+-------+------------------------------------+
```

## GPU on AWS instances

GPU drivers are pre-installed in the golden AMI by `make-ami.sh`. Node bootstrap runs `lspci` to
detect the GPU vendor and sets `JUNO_USE_GPU=true`; there is no DKMS compilation at boot.

- **NVIDIA (g4dn, g5, g6, p\*):** CUDA 12.3 + nvidia-open. Backend auto-selects CUDA.
- **AMD Radeon (g4ad):** ROCm 7.2.4 + amdgpu-dkms. The AMI sets
  `HSA_OVERRIDE_GFX_VERSION=10.1.0` in `/etc/environment` to work around the missing gfx1011
  rocBLAS kernels on the Radeon Pro V520 (upstream issue ROCm/rocm-libraries#4347); rocBLAS uses
  the gfx1010 dispatch path, which runs correctly on Navi12 silicon. Backend auto-selects ROCm
  when CUDA libraries are absent.

## LoRA deploy flow

```bash
# Train locally
./juno lora --model-path /path/to/model.gguf
you > /train-qa What is my name? A: Dima
you > /save

# Deploy to AWS with adapter
cd ../juno-test-kit/scripts/aws
./launcher.sh juno-deploy.sh setup \
  --instance-type m7i-flex.large \
  --model-url https://huggingface.co/.../tinyllama-1.1b-chat-v1.0-q4_k_m.gguf \
  --lora-play /absolute/path/to/model.lora
```

After all nodes finish bootstrap and before starting the coordinator, `_scp_lora_to_nodes()`
stops each `juno-node.service` synchronously, copies the file to `/opt/juno/models/` via SCP,
patches `JUNO_LORA_PLAY_PATH` in `/etc/juno/node.env`, and restarts the service. The coordinator
only starts after all nodes are confirmed active.

To let each request pick adapters instead (`x_juno_loras`, [Chapter 4.4](#ch-4-4)), copy the
adapter files to every node and set `JUNO_LORA_SERVE=name=/opt/juno/models/name.lora,...` in
`/etc/juno/node.env` and in the coordinator's environment (same names on all of them; not with
`JUNO_SESSION_DIR`).

**Expected coordinator log:**

```
INFO: LoRA inference overlay configured -- nodes will load:
      /opt/juno/models/tinyllama-1.1b-chat-v1.0-q4_k_m.lora
```

**Expected node log:**

```
INFO: Detected architecture: llama  backend=CpuMatVec  file=...  lora=44 adapters
```

![A Juno REPL chat session running against a deployed AWS cluster, showing the coordinator answering a user prompt.](images/aws-chat-deployed.png)

*A cluster deployed with `juno-deploy.sh setup`, answering a chat prompt through the REPL client.*

## AWS cluster JFR

```bash
./launcher.sh juno-deploy.sh setup --jfr 2m ...
# Ctrl+C -> recordings collected from all nodes -> metrics printed -> instances stopped
```

## Validation kit on one instance

`test-kit.sh`, beside `juno-deploy.sh`, runs the hardware validation kit ([Chapter 8.3](#ch-8-3)) on one
EC2 instance and brings its results zip back:

```bash
./launcher.sh test-kit.sh --git release-0.1.3
./launcher.sh test-kit.sh --instance-type g4dn.xlarge --suite gpu --kit-args "--budget 45m"
```

It starts one instance from the same golden AMI as `juno-deploy.sh`, clones `juno` and `juno-test-kit`
side by side at the `--git` branch or tag, runs `./juno-kit.sh --suite <suite> --yes` there, copies the zip
into `juno-kit-results/` of the local kit, then terminates the instance and its security group. Ctrl+C or
a failure also terminates it; `--keep` leaves it running and prints the SSH command.

| Option | Default | Description |
|--------|---------|-------------|
| `--instance-type TYPE` | `m7i-flex.large` | EC2 instance type; a GPU type also runs the GPU probes |
| `--git REF` | `main` | Branch or tag of both repositories |
| `--suite NAME` | `quick` | `quick`, `cpu`, `gpu` or `all` |
| `--kit-args "ARGS"` | (none) | Further `juno-kit.sh` options |
| `--out DIR` | `juno-kit-results/` | Local folder for the zip |
| `--volume GB` | the golden AMI's | Root volume size; never less than the AMI's snapshot |
| `--region REGION` | `eu-north-1` | AWS region |
| `--keep` | off | Leave the instance running |

`m7i-flex.large` has 8 GiB of memory: the `quick` probe that needs 10 GiB is listed as not runnable, and the
rest run. The run on the instance is detached, so a dropped connection does not stop it.

## See also

- [Chapter 6.1 -- On-Prem Cluster](#ch-6-1)
- [Chapter 3.4 -- Cluster Mode](#ch-3-4)
- [Chapter 7.1 -- JFR and Metrics](#ch-7-1)

---

[<- 6.1 On-Prem Cluster](#ch-6-1) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [6.3 Windows Notes ->](#ch-6-3)