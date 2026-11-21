# Project Overview

PTHrs is a pure-Rust reader for two file types commonly used in audio and voice
conversion workflows:

1. PyTorch checkpoints written with `torch.save`
2. FAISS `IndexIVFFlat` indexes containing retrieval vectors

The goal is to make these files accessible to Rust programs without invoking
Python or loading the PyTorch/FAISS runtimes.

## Capabilities

### PyTorch checkpoints

- Read ZIP/ZIP64 archives with stored or deflated entries.
- Read the older single-stream checkpoint layout.
- Find state dictionaries under `weight`, `state_dict`, `model`, or a root
  dictionary containing tensors.
- Read tensors lazily or load multiple tensors in a batch.
- Handle tensor offsets and strides, returning values in contiguous row-major
  order.
- Convert supported real-valued numeric tensor data to `f32`.
- Summarize tensor, storage, and data sizes.

### Voice-model metadata

Helpers interpret positional configuration data used by some voice-conversion
inference checkpoints. They can report sample rate, pitch guidance, architecture
labels, and phone-feature width, and validate selected relationships between
configuration fields and tensors.

### FAISS

- Read `IndexIVFFlat` indexes using squared L2 or inner-product metrics.
- Search lazily from disk by reading only the selected inverted lists.
- Load inverted lists into memory for repeated searches.
- Reconstruct vectors by ID and perform inverse-squared-distance blending for
  L2 indexes.
- Reuse search workspaces to reduce allocations during repeated queries.

## Out of Scope

PTHrs does not:

- Train or create models or FAISS indexes.
- Run inference, convert audio, or read/write audio files.
- Replace PyTorch for tensor computation or autograd.
- Support every checkpoint or FAISS serialization format.

Applications are responsible for inference and preprocessing. They can pass
decoded tensors or feature vectors to the appropriate runtime or subsystem.

## Checkpoint Safety

Pickle data is interpreted as inert values. PTHrs does not import or call
Python globals/functions from a checkpoint. Objects outside the supported
tensor reconstruction subset are retained as generic data where possible;
their Python constructors are not executed.

Not executing pickle does not mean every file is readable. Unsupported opcodes
or layouts return errors, and malformed data may be rejected.

## Typical Usage

1. Open a file with `PthArchive` or `FaissIvfFlatIndex`.
2. Inspect metadata and verify expected sizes or dimensions.
3. Read only the required tensors/lists, or explicitly load data in bulk.
4. Handle errors for unsupported formats or malformed files.

See [[Getting Started|Getting-Started]] for Rust examples and build commands.
