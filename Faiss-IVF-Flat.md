# FAISS IVF-Flat

PTHrs reads FAISS `IndexIVFFlat` files serialized by little-endian 64-bit
builds and supports squared L2 and inner-product metrics.

## Open and Inspect an Index

```rust
use pthrs::{FaissIvfFlatIndex, Result};

fn index_info() -> Result<()> {
    let index = FaissIvfFlatIndex::open("model.index")?;
    println!("dimension: {}", index.dimension());
    println!("vectors: {}", index.len());
    println!("lists: {}", index.nlist());
    println!("default nprobe: {}", index.default_nprobe());
    println!("metric: {:?}", index.metric());
    Ok(())
}
```

Opening reads the header, quantizer centroids, list metadata, and offsets.
Vector data remains in the source until a search reads the selected lists or
`load()` reads all lists. Vector reconstruction is available on the loaded
index. Lazy reads require a `Read + Seek` source.

## Search Lazily

```rust
let mut index = FaissIvfFlatIndex::open("model.index")?;
let query = vec![0.0; index.dimension()];
let neighbors = index.search(&query, 8)?;
```

`search` uses the index's default `nprobe` and returns a `Vec<Neighbor>`.
For repeated searches, use `search_into(query, options, workspace)` to reuse a
workspace. The lazy index reads only the selected lists from the file.

`SearchOptions { k, nprobe }` specifies the number of results and IVF lists to
scan. Increasing `nprobe` can improve coverage at additional computational
cost; the effective value is capped by the number of lists. A zero `k`, zero
`nprobe`, wrong query dimension, or non-finite query value returns an error.

## Metrics and Result Ordering

- `Metric::L2`: `Neighbor.distance` is squared Euclidean distance; lower is
  better.
- `Metric::InnerProduct`: `Neighbor.distance` is similarity; higher is better.

Ties are ordered by ID for deterministic results. IVF search first scores the
centroids, then scans the `nprobe` selected lists. It does not compare the query
against every vector in the index.

## Load into Memory

```rust
let index = FaissIvfFlatIndex::open("model.index")?.load()?;
let mut workspace = index.workspace(8);
let results = index.search_into(
    &query,
    SearchOptions { k: 8, nprobe: 1 },
    &mut workspace,
)?;
```

`LoadedIvfFlatIndex` is intended for repeated low-latency searches, but stores
all inverted lists in memory. A loaded index is `Send + Sync`; multi-threaded
applications can share the index and use a separate `SearchWorkspace` per
thread. Search on a loaded index avoids heap allocations while `k` fits the
workspace capacity.

## Reconstruction and Retrieval Blending

`reconstruct(id)` returns the stored vector slice or `None` if the ID does not
exist. `reconstruct_into` writes the vector into a caller-provided output
buffer.

`search_and_blend` is available only for L2 indexes. If `d` is the squared L2
distance returned by the search, each neighbor's normalized weight is
proportional to `1 / max(d, 1e-12)^2`. The weighted vectors are blended with
the query:

```text
output = retrieved * rate + query * (1 - rate)
```

`rate` must be finite and between 0 and 1. `search_and_blend` returns the
number of neighbors used. `blend_frames` applies the operation to every
row-major frame in a buffer; each frame must have the same width as the index.

## Pair with a Checkpoint

For a voice model, call `VoiceModelInfo::validate_index_dimension` before
passing feature vectors to the index. See
[[Voice Model Metadata|Voice-Models]].
