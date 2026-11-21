# Reading PyTorch Checkpoints

## Open a File

`PthArchive` opens a path directly or accepts a reader implementing
`Read + Seek`:

```rust
use pthrs::{PthArchive, Result};

fn inspect() -> Result<()> {
    let archive = PthArchive::open("model.pth")?;
    let checkpoint = archive.checkpoint();

    println!("pickle protocol: {}", checkpoint.pickle_protocol());
    println!("tensors: {}", checkpoint.tensor_count());
    for (key, value) in checkpoint.metadata() {
        println!("{key}: {}", value.pretty());
    }
    Ok(())
}
```

`PthArchive::from_reader` is suitable for seekable sources such as `File` or
`Cursor`, not for a forward-only stream.

## Metadata and State Dictionaries

Use `Checkpoint::root()` to access the root as a `Value`, and `get(key)` to
look up a top-level field. `metadata()` iterates top-level fields while
excluding a detected state dictionary, which can otherwise be a large mapping.

Tensor discovery checks these dictionaries in order:

1. `weight`
2. `state_dict`
3. `model`
4. The root dictionary if it directly contains tensors

Use `state_dict()`, `tensors()`, `tensor(name)`, `tensor_names()`, or
`tensors_with_dtype(dtype)` to inspect tensors without reading their payloads.

## Read Tensor Data Lazily

```rust
let tensor = archive.read_tensor("layer.weight")?;
println!("dtype={:?}, shape={:?}", tensor.meta.dtype, tensor.meta.shape);
let values = tensor.to_f32_vec()?;
```

`read_tensor` reads only the named tensor and returns bytes in contiguous
row-major order. If the tensor has non-contiguous strides, PTHrs gathers the
logical tensor into a contiguous representation.

For repeated reads, use `read_tensor_into` with a `TensorReadBuffer` to reuse
storage rather than allocating a new byte buffer each time.

## Load Multiple Tensors

- `load_all_tensors()` — load every tensor as raw bytes with metadata.
- `load_all_f32()` — load every tensor and convert it to `f32`.
- `load_floating_f32()` — load only floating-point tensors.
- `load_f32_where(keep)` — select tensors with a predicate over name and
  `TensorMeta`.

Loading all tensors can require substantial memory for large checkpoints.
Prefer lazy reads or filtering when only part of the checkpoint is needed.

`Checkpoint::summary()` reports tensor/storage counts, total tensor elements,
logical tensor bytes, and storage bytes. Logical tensor bytes can count the
same underlying storage more than once when multiple tensors refer to it.

## Errors

Methods return `Result` and may fail if the file is malformed, the pickle
contains an unsupported opcode, a tensor name is missing, a dtype cannot be
converted to `f32`, or a size is invalid. Propagate or report these errors
instead of substituting empty data.

For storage, pickle, and tensor-view details, see
[[File Formats and Limitations|Formats-and-Limits]].
