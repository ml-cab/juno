# Juno Documentation

*Distributed LLM inference and fine-tuning, written entirely in Java.*

---

**Welcome to Juno - java native inference and fine-tuning engine**

This is an official documentation of the [Juno](https://github.com/ml-cab/juno) project, structured
as a single, cross-linked reference organized around what a reader is trying to do: get
started, understand a concept, complete a task, or look something up.

14 parts, 83 chapters:

- **Part 1 -- Getting Started.** What Juno requires, two ways to get a first model running, and the full model support matrix.
- **Part 2 -- Architecture.** The distributed architecture end to end: how a request moves through the coordinator and nodes, how a GGUF file picks its handler, the GPU backends, the reasoning behind the major engineering choices, and how the modules fit together.
- **Part 3 -- CLI Reference.** Every command, every flag, and every running mode (local, cluster, LoRA, merge, test), how to read diagnostic output, getting and inspecting models, and the health monitor.
- **Part 4 -- LoRA Fine-Tuning.** The math behind LoRA, which architectures support it, the full training and inference workflow, merging a trained adapter into a standalone model, the programmatic Java API, and the pitfalls worth knowing before you start.
- **Part 5 -- REST API.** The OpenAI-compatible REST surface, the Juno-native REST surface, the error envelope, the OpenAPI specification, the embeddings API and the rerank API.
- **Part 6 -- Deployment.** Running a cluster on your own hardware, on AWS, and on Windows.
- **Part 7 -- Observability and Performance.** JFR-based observability, the performance-testing methodology, and how to read the published benchmark report.
- **Part 8 -- Testing.** The build, unit, integration, and GPU test suites, the smoke tests, and the hardware validation kit.
- **Part 9 -- Legal and Compliance.** Licensing and patents, third-party model weights, LoRA/merge licensing, the CLA, trademark policy, export control, and the EU AI Act compliance summary.
- **Part 10 -- Community and Project.** How to contribute, how the project is governed, the security policy, funding, and commercial services.
- **Part 11 -- Releases.** The curated release notes and the detailed engineering changelog.
- **Part 12 -- Vision (Image-to-Text).** Multimodal image-plus-text inference: supported model
  families, loading a two-file or embedded-GGUF vision model, the vision REST API, the request
  pipeline, the debugging history for both supported encoder families, and performance.
- **Part 13 -- Serving and Tuning.** Batching and schedules, the KV cache, long contexts,
  sessions, structured output and tools, GPU and CPU tuning, speculative decoding, and the list of
  known limitations.
- **Part 14 -- Cookbook.** Small, complete applications built on Juno from the public
  `juno-cookbook` repository: in-process chat, LoRA fine-tuning then serving the adapter, a
  Spring Boot service in front of the Juno REST API, an adapter router, private retrieval-augmented
  answers and ticket triage, plus the store of supported models they are tested on.

**Retrieval and adapters (0.1.3).** One JVM can retrieve, rerank, route and answer: embedding models
([Chapter 5.5](#ch-5-5)) find candidates, rerankers ([Chapter 5.6](#ch-5-6)) order them, an adapter profile
written with training ([Chapter 4.3](#ch-4-3)) sends a request to the right LoRA adapter, chosen per request
([Chapter 4.4](#ch-4-4)), and `n` with `logit_bias` ([Chapter 5.2](#ch-5-2)) turns a chat model into a
classifier with a confidence. The cookbook ([Part 14](#ch-14-1)) puts these together in three applications.

Where a diagram helps more than a paragraph, it is drawn with Mermaid so it renders natively
in any viewer that supports it, rather than as fixed-width ASCII art.

---

## Table of Contents

**Part 1. Getting Started**

- **1.1.** [Requirements](part1/01-requirements.md)
- **1.2.** [Quickstart: Local Player](part1/02-quickstart-local.md)
- **1.3.** [Quickstart: JVM Embedding](part1/03-quickstart-jvm-embedding.md)
- **1.4.** [Supported Models](part1/04-supported-models.md)

**Part 2. Architecture**

- **2.1.** [Overview](part2/01-overview.md)
- **2.2.** [Distributed Inference](part2/02-distributed-inference.md)
- **2.3.** [Handler Routing](part2/03-handler-routing.md)
- **2.4.** [GPU Acceleration](part2/04-gpu-acceleration.md)
- **2.5.** [Key Design Decisions](part2/05-key-design-decisions.md)
- **2.6.** [Module Map](part2/06-module-map.md)

**Part 3. CLI Reference**

- **3.1.** [Commands](part3/01-commands.md)
- **3.2.** [Flags](part3/02-flags.md)
- **3.3.** [Local Mode](part3/03-local-mode.md)
- **3.4.** [Cluster Mode](part3/04-cluster-mode.md)
- **3.5.** [LoRA Mode](part3/05-lora-mode.md)
- **3.6.** [Merge Mode](part3/06-merge-mode.md)
- **3.7.** [Test Mode](part3/07-test-mode.md)
- **3.8.** [Diagnostics and Tracing](part3/08-diagnostics-and-tracing.md)
- **3.9.** [Models: Hugging Face, Chat Templates, Inspection](part3/09-models-and-templates.md)
- **3.10.** [Health Monitor](part3/10-health-monitor.md)
- **3.11.** [Model Store](part3/11-model-store.md)

**Part 4. LoRA Fine-Tuning**

- **4.1.** [Concepts](part4/01-concepts.md)
- **4.2.** [Architecture Support](part4/02-architecture-support.md)
- **4.3.** [Training Guide](part4/03-training-guide.md)
- **4.4.** [Inference with a Trained Adapter](part4/04-inference-with-adapter.md)
- **4.5.** [Merging Adapters](part4/05-merging-adapters.md)
- **4.6.** [Programmatic API](part4/06-programmatic-api.md)
- **4.7.** [Common Pitfalls](part4/07-common-pitfalls.md)
- **4.8.** [Testing Checklist](part4/08-testing-checklist.md)

**Part 5. REST API**

- **5.1.** [Juno Native API](part5/01-juno-native-api.md)
- **5.2.** [OpenAI-Compatible API](part5/02-openai-compatible-api.md)
- **5.3.** [Error Handling](part5/03-error-handling.md)
- **5.4.** [OpenAPI Spec](part5/04-openapi-spec.md)
- **5.5.** [Embeddings API](part5/05-embeddings-api.md)
- **5.6.** [Rerank API](part5/06-rerank-api.md)
- **5.7.** [Retrieval](part5/07-retrieval.md)

**Part 6. Deployment**

- **6.1.** [On-Prem Cluster](part6/01-on-prem-cluster.md)
- **6.2.** [AWS Deployment](part6/02-aws-deployment.md)
- **6.3.** [Windows Notes](part6/03-windows.md)

**Part 7. Observability and Performance**

- **7.1.** [JFR and Metrics](part7/01-jfr-and-metrics.md)
- **7.2.** [Performance Methodology](part7/02-performance-methodology.md)
- **7.3.** [Performance Report](part7/03-performance-report.md)

**Part 8. Testing**

- **8.1.** [Build and Test](part8/01-build-and-test.md)
- **8.2.** [GPU Tests](part8/02-gpu-tests.md)
- **8.3.** [Hardware Validation Kit](part8/03-hardware-validation-kit.md)

**Part 9. Legal and Compliance**

- **9.1.** [License and Patents](part9/01-license-and-patents.md)
- **9.2.** [Third-Party Model Weights](part9/02-third-party-models.md)
- **9.3.** [LoRA and Merge Licensing](part9/03-lora-and-merge-licensing.md)
- **9.4.** [Contributor License Agreement](part9/04-contributor-license-agreement.md)
- **9.5.** [Trademark Policy](part9/05-trademark.md)
- **9.6.** [Export Control](part9/06-export-control.md)
- **9.7.** [EU AI Act Compliance](part9/07-eu-ai-act-compliance.md)
- **9.8.** [Disclaimer of Warranties](part9/08-disclaimer.md)

**Part 10. Community and Project**

- **10.1.** [Contributing](part10/01-contributing.md)
- **10.2.** [Governance](part10/02-governance.md)
- **10.3.** [Security Policy](part10/03-security-policy.md)
- **10.4.** [Funding](part10/04-funding.md)
- **10.5.** [Commercial Services](part10/05-commercial-services.md)
- **10.6.** [Contributors](part10/06-contributors.md)

**Part 11. Releases**

- **11.1.** [Release Notes](part11/01-release-notes.md)
- **11.2.** [Changelog](part11/02-changelog.md)

**Part 12. Vision (Image-to-Text)**

- **12.1.** [Overview](part12/01-overview.md)
- **12.2.** [Model Requirements and Loading](part12/02-model-requirements-and-loading.md)
- **12.3.** [REST API](part12/03-rest-api.md)
- **12.4.** [Architecture](part12/04-architecture.md)
- **12.5.** [Known Issues and Fixes](part12/05-known-issues-and-fixes.md)
- **12.6.** [Performance](part12/06-performance.md)
- **12.7.** [Testing](part12/07-testing.md)

**Part 13. Serving and Tuning**

- **13.1.** [Schedules and Batching](part13/01-schedules-and-batching.md)
- **13.2.** [KV Cache](part13/02-kv-cache.md)
- **13.3.** [Context Length](part13/03-context-length.md)
- **13.4.** [Sessions](part13/04-sessions.md)
- **13.5.** [Structured Output and Tools](part13/05-structured-output-and-tools.md)
- **13.6.** [GPU Tuning](part13/06-gpu-tuning.md)
- **13.7.** [CPU Tuning](part13/07-cpu-tuning.md)
- **13.8.** [Speculative Decoding](part13/08-speculative-decoding.md)
- **13.9.** [Known Limitations](part13/09-known-limitations.md)

**Part 14. Cookbook**

- **14.1.** [Cookbook](part14/01-cookbook.md)
- **14.2.** [Local Chat](part14/02-local-chat.md)
- **14.3.** [LoRA Tuner](part14/03-lora-tuner.md)
- **14.4.** [Spring Proxy](part14/04-spring-proxy.md)
- **14.5.** [Adapter Router](part14/05-adapter-router.md)
- **14.6.** [Private RAG](part14/06-private-rag.md)
- **14.7.** [Ticket Triage](part14/07-ticket-triage.md)
