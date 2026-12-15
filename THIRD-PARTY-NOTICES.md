memory-kernel
Copyright 2026 The memory-kernel Authors

The memory_kernel package uses the Python standard library. Retrieval uses
NumPy. The crypto and dense extras install additional runtime dependencies.
The source distribution contains no wheels, third-party source trees or models.

The table records upstream licensing evidence for the projects listed.
Project coordinates identify the source of each licence statement. The original
review was made on 2026-11-16. The cryptography entry uses installed package
metadata. Verify licences of installed versions and transitive dependencies
before distributing a container or a binary bundle.

## 1. Confirmed against an upstream license statement

| Component | Use here | Upstream license (as published) | Evidence type | Source reference | Distribution |
|---|---|---|---|---|---|
| Python standard library | core + tests | PSF License Version 2 (SPDX `PSF-2.0`) — "Python software and documentation are licensed under the Python Software Foundation License Version 2." | upstream LICENSE text | GitHub: python/cpython/blob/main/LICENSE | used at runtime, not bundled |
| `tokenizers` (Hugging Face, Rust) | optional tokenizer runtime for local ONNX encoding | Apache-2.0 — LICENSE opens with "Apache License / Version 2.0, January 2004" | upstream LICENSE file | GitHub: huggingface/tokenizers/blob/main/LICENSE | not distributed |
| `onnxruntime` (Microsoft) | optional local ONNX inference | MIT — "MIT License / Copyright (c) Microsoft Corporation" | upstream LICENSE file | GitHub: microsoft/onnxruntime/blob/main/LICENSE | not distributed |
| `numpy` (NumPy Developers) | optional array math for local tooling | BSD-3-Clause — "Redistribution and use in source and binary forms … are permitted provided that the following conditions are met", including "Neither the name of the NumPy Developers … may be used to endorse or promote products" | upstream LICENSE file | GitHub: numpy/numpy/blob/main/LICENSE.txt | not distributed |
| `BAAI/bge-small-zh-v1.5` (model weights) | optional embedding experiments | MIT — model card metadata `license: mit`; card's License section: "FlagEmbedding is licensed under the MIT License. The released models can be used for commercial purposes free of charge." | upstream model card | Hugging Face: BAAI/bge-small-zh-v1.5 | not distributed |
| `BAAI/bge-base-zh-v1.5` (model weights) | optional embedding experiments (tried, not on the default path) | MIT — model card metadata `license: mit` (same card text as the row above) | upstream model card | Hugging Face: BAAI/bge-base-zh-v1.5 | not distributed |
| `BAAI/bge-reranker-base` (model weights) | optional rerank experiments — negative result, not adopted | MIT — model card metadata `license: mit`; License section text as the embedding rows above | upstream model card | Hugging Face: BAAI/bge-reranker-base | not distributed |

## Additional optional encryption runtime

`cryptography` provides AES-GCM. Version 50.0.2 declares `Apache-2.0 OR BSD-3-Clause`
in its Python package metadata. No cryptography code is bundled in this source tree.

## 2. Unverified — the upstream publishes no license statement for this artifact

| Component | What was checked | Finding | Source reference | Status |
|---|---|---|---|---|
| `Xenova/bge-small-zh-v1.5` (ONNX conversion) | model card text + Hugging Face model metadata | no `license` field and no `license:*` tag; the metadata records only `base_model: BAAI/bge-small-zh-v1.5` and `library_name: transformers.js` | Hugging Face: Xenova/bge-small-zh-v1.5 | unverified |
| `Xenova/bge-reranker-base` (ONNX conversion) | model card text + Hugging Face model metadata | no `license` field and no `license:*` tag; metadata records only `base_model: BAAI/bge-reranker-base` | Hugging Face: Xenova/bge-reranker-base | unverified |
| provenance of the ONNX files used in the experiments | repository inspection (scripts tree, model loader) | no download script and no upstream URL for the weight files is recorded in-tree; only a per-file sha256 appears in experiment notes, so which converter produced the files cannot be determined from the repository | — | unverified |

What is *confirmed* about those two conversion repos is only this: the upstream
base weights they convert are MIT (section 1), and the conversion repositories
themselves publish no license statement. They are therefore not recorded here
as MIT.

## 3. Distribution facts

- No model weights are distributed: the ignore rules exclude the whole data
  tree, and `git ls-files` shows no `.onnx` / `.bin` / `.pt` / `.safetensors`
  file under version control.
- The local model loader takes a filesystem path from its config, verifies a
  sha256, and raises `model not found (no download)` when the file is absent —
  the code performs no download. The weights are therefore a runtime-only
  optional dependency: not distributed with this repository.
- `pyproject.toml` declares NumPy as a required dependency, with `onnxruntime`
  and `tokenizers` in the dense extra and `cryptography` in the crypto extra.
  The service can use local weights subject to the operator's own licence checks.
- Redistribution obligations, if a build ever bundles any of the above, are
  defined by the upstream texts linked in section 1 (for example: MIT requires
  the copyright and permission notice to accompany copies; BSD-3-Clause adds the
  no-endorsement clause; Apache-2.0 requires the license text and any NOTICE
  file).

## 4. Unresolved model provenance

- [ ] 未核实（需人工）: the `Xenova/*` ONNX conversion repositories publish no
      license statement of their own, so their rows stay "unverified". A
      maintainer/legal decision is needed on how to record them, or upstream
      should be re-checked for a later license declaration.
- [ ] 未核实（需网络）: the provenance of the ONNX files used in the
      experiments is not recorded in-tree. If those experiments are re-run,
      record the source URL and the sha256 in the experiment note.
