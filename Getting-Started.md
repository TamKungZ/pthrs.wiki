# Getting Started

## Requirements

- Rust `1.74` or newer
- Cargo
- No additional Python, PyTorch, FAISS, or native library installation

## Add the Dependency

Add PTHrs to your application's `Cargo.toml`:

```toml
[dependencies]
pthrs = "1.0"
```

The PTHrs library has no external Cargo dependencies.

## Read a Tensor from a Checkpoint

This example prints checkpoint metadata and reads one tensor as `f32`:

```rust
use pthrs::{PthArchive, Result};

fn main() -> Result<()> {
    let mut archive = PthArchive::open("model.pth")?;
    let checkpoint = archive.checkpoint();

    println!("tensor count: {}", checkpoint.tensor_count());
    for (name, tensor) in checkpoint.tensors().take(5) {
        println!("{name}: {:?} {:?}", tensor.dtype, tensor.shape);
    }

    let tensor = archive.read_tensor_f32("enc_p.emb_phone.weight")?;
    println!("shape: {:?}", tensor.meta.shape);
    println!("values: {}", tensor.values.len());
    Ok(())
}
```

Opening an archive parses its structure and metadata first. Tensor data is read
when a `read_tensor_*` method is called. See
[[Reading PyTorch Checkpoints|Checkpoint-Reading]] and [[Tensor Data|Tensor-Data]].

## Open and Search a FAISS Index

```rust
use pthrs::{FaissIvfFlatIndex, Result, SearchOptions, SearchWorkspace};

fn main() -> Result<()> {
    let index = FaissIvfFlatIndex::open("model.index")?.load()?;
    let query = vec![0.0; index.dimension()];
    let mut workspace = SearchWorkspace::new();

    let results = index.search_into(
        &query,
        SearchOptions { k: 8, nprobe: 1 },
        &mut workspace,
    )?;

    for neighbor in results {
        println!("id={} score={}", neighbor.id, neighbor.distance);
    }
    Ok(())
}
```

An L2 index returns squared distances, where lower is closer. An inner-product
index returns similarities, where higher is better.

## Validate Model and Index Dimensions

For a voice-conversion model with a supported configuration, validate its
metadata before pairing it with an index:

```rust
use pthrs::{FaissIvfFlatIndex, PthArchive, Result};

fn main() -> Result<()> {
    let (archive, model) = PthArchive::open_voice_model("model.pth")?;
    let index = FaissIvfFlatIndex::open("model.index")?;
    model.validate_index_dimension(index.dimension())?;
    println!("sample rate: {}", model.config.sample_rate);
    println!("index dimension: {}", index.dimension());
    drop(archive);
    Ok(())
}
```

`open_voice_model` fails if the expected voice configuration is missing or
validation reports errors. Warnings do not cause
`ValidationReport::into_result` to fail.

## Run the Repository's Inspection Tools

From a source checkout:

```text
cargo run --release --bin pthrs-inspect -- model.pth --validate
cargo run --release --bin pthrs-inspect -- model.pth --tensor enc_p.emb_phone.weight --values 8
cargo run --release --bin pthrs-index-inspect -- model.index --query-id 0 --k 8 --nprobe 1
```

See [[Command-Line Tools|Command-Line]] for all options.
