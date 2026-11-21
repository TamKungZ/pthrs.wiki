# File Formats and Limitations

This page summarizes the formats supported by PTHrs. For byte-level layout
details, see `docs/FORMAT.md` and `docs/FAISS_INDEX.md` in the source
repository.

## PyTorch `.pth`

Supported:

- ZIP/ZIP64 archives with `data.pkl`, `byteorder`, `version`, and storage
  entries in `data/<id>`.
- Stored and deflated ZIP entries.
- The older single-stream checkpoint layout.
- Tensors referencing storage with offsets, shapes, and strides.
- Pickle protocol/data subsets understood by the parser, without executing
  Python globals.

Limitations:

- ZIP compression methods other than stored and deflate are unsupported.
- Legacy single-stream files containing storage views are unsupported.
- Sparse and quantized tensors are unsupported.
- Some pickle opcodes and object types may be unsupported. Unknown globals are
  not imported or instantiated as Python objects.
- The voice-model helper expects a supported positional configuration schema.

Non-tensor pickle data is exposed as inert `Value` data, such as scalars,
sequences, mappings, or unevaluated reduce values.

## FAISS

PTHrs supports `IndexIVFFlat` serialization from little-endian 64-bit builds,
L2 and inner-product metrics, and the recognized full and sparse inverted-list
layouts.

Limitations:

- FAISS formats other than the recognized `IndexIVFFlat` layout are
  unsupported.
- Big-endian and 32-bit serialization are unsupported.
- Metrics other than L2 and inner product are unsupported.
- Retrieval blending is supported only for L2 indexes. Inner-product indexes
  can be searched but cannot be used for blending.

## Memory and Performance

- Opening a checkpoint parses metadata first; tensor bytes are read on demand.
- A deflated ZIP entry is inflated as a whole when read, which may take more
  time and memory than a stored entry.
- Contiguous tensors are read as a range. Strided tensors require reading a
  span and gathering the logical values.
- Bulk checkpoint loading and FAISS `.load()` retain substantial data in
  memory.
- Reusing buffers and workspaces can avoid repeated allocations in loops.

PTHrs validates structures and sizes at multiple points and returns errors for
unsupported or invalid data. Support for these format subsets does not
guarantee compatibility with every file produced by every framework version.
