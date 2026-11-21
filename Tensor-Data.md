# Tensor Data

## Metadata

`TensorMeta` describes a tensor without requiring its values to be read:

- `dtype` — element type
- `shape` — dimensions as `Vec<u64>`
- `stride` — element offsets along each axis
- `storage` and `storage_offset` — source storage and starting position
- `requires_grad` — flag read from pickle; PTHrs does not implement autograd

Useful metadata methods include `rank()`, `is_scalar()`, `is_empty()`,
`element_count()`, `byte_len()`, `is_contiguous()`, and `shape_usize()`.
`shape_usize()` returns an error if a dimension does not fit the current
platform's `usize`.

## Raw Bytes and `f32`

`read_tensor()` returns `TensorData`, which contains row-major bytes, the
original metadata, and the source byte order:

```rust
let data = archive.read_tensor("layer.weight")?;
let values: Vec<f32> = data.to_f32_vec()?;
```

`read_tensor_f32()` returns an `F32Tensor { meta, values }` directly.
Conversion to `f32` may lose precision for wide numeric types and cannot
preserve every integer exactly.

Raw tensor storage supports the parsed dtype set, including bool, several
integer widths, F16/BF16/F32/F64, and complex types. Conversion to `f32`
supports real-valued numeric types; complex tensors are rejected with an
error.

`F32Tensor::into_shape_and_values()` converts the shape to `Vec<usize>` and
returns it together with the decoded values, a convenient form for constructing
tensors in other libraries.

## Reuse Buffers

```rust
use pthrs::{PthArchive, Result, TensorReadBuffer};

fn read_many() -> Result<()> {
    let mut archive = PthArchive::open("model.pth")?;
    let mut bytes = TensorReadBuffer::new();
    let mut values = Vec::new();

    let meta = archive.read_tensor_f32_into(
        "layer.weight",
        &mut bytes,
        &mut values,
    )?;
    println!("{:?}: {} values", meta.shape, values.len());
    Ok(())
}
```

A `TensorView` borrowed from `read_tensor_into` remains valid while its buffer
is not mutably reused. `TensorReadBuffer::bytes()` exposes the most recent raw
bytes, and `capacity()` reports the retained byte-buffer capacity.

## Strided Tensors

For each coordinate, the storage element is calculated as
`storage_offset + Σ(index[axis] * stride[axis])`. For a non-contiguous tensor,
PTHrs reads the required storage span and gathers it into contiguous order. The
returned shape remains the tensor's logical shape.

## Bulk Loading

Methods such as `load_all_f32()` are convenient when initializing model
weights, but retain the full result in memory. Use `read_tensor*` or
`load_f32_where` when memory usage needs to be constrained.
