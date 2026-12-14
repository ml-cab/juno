(ch-9-1)=
# 9.1. License and Patents

> This document is not legal advice. It consolidates legal context for contributors,
> operators, and commercial users. Consult a qualified attorney for specific decisions.

## Project license

Juno is licensed under the **Apache License 2.0** (SPDX: `Apache-2.0`). The full text is in
[LICENSE](https://github.com/ml-cab/juno/blob/main/LICENSE). Every source file carries the SPDX header:

```
// SPDX-License-Identifier: Apache-2.0
```

**What Apache 2.0 permits:**

- Use, copy, modify, and distribute the software, in source or binary form, for any purpose
  including commercial production use.
- Sublicense and sell products built on or with Juno.
- Use privately without disclosure of modifications.

**What Apache 2.0 requires:**

- Retain all existing copyright and license notices.
- State significant changes made to the source files.
- Include a copy of the Apache 2.0 license in any redistribution.
- Include the NOTICE file (or its equivalent contents) in redistributions.

**What Apache 2.0 does not require:**

- Contributing modifications back to the project (copyleft is not triggered).
- Payment of royalties or fees to the Juno project.
- Obtaining a separate commercial license.

There is no "Community Edition vs Enterprise Edition" split. The codebase is one, and the
license is Apache 2.0 in full.

## Third-party material

One file of the source tree holds material under another license, kept with its notice:

| File | Material | License |
|---|---|---|
| `node/src/main/java/cab/ml/juno/node/GgufIqGrids.java` | The lookup tables of GGUF's IQ quantization formats (the grids and the IQ4_NL levels), copied from `ggml-common.h` of the GGML tensor library | MIT, Copyright (c) 2023-2026 The ggml authors; the full notice is in the file's header |

The MIT license requires its copyright and permission notice to stay with every copy of the
material. The source keeps it in that file's header; every Juno jar that holds the tables (the
`node` jar and the runnable jars built from it) carries it as `META-INF/THIRD-PARTY-NOTICES.txt`.
A redistribution of Juno keeps both.

## Patent grant

The Apache 2.0 license includes an express patent grant from each contributor for patents that
are necessarily infringed by their contributions. This grant terminates automatically if you
initiate patent litigation alleging that Juno infringes a patent.

Juno does not represent that use of the software is free from third-party patent claims,
particularly in the areas of transformer architectures, GPU matmul, and quantization methods.

## See also

- [Chapter 9.2 -- Third-Party Model Weights](#ch-9-2)
- [Chapter 9.3 -- LoRA and Merge Licensing](#ch-9-3)
- [Chapter 9.4 -- Contributor License Agreement](#ch-9-4)
- [Chapter 9.8 -- Disclaimer of Warranties](#ch-9-8)

---

[<- 8.3 Hardware Validation Kit](#ch-8-3) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [9.2 Third-Party Model Weights ->](#ch-9-2)
