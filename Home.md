# PTHrs

PTHrs is a pure-Rust reader for PyTorch `.pth` checkpoints and FAISS
`IndexIVFFlat` files. It does not require Python, PyTorch, FAISS, libtorch, or a
C/C++ runtime. It exposes file contents and metadata for Rust applications; it
does not run models or perform inference.

## Documentation

- [[Project Overview|Overview]] — scope, capabilities, and usage model
- [[Getting Started|Getting-Started]] — add the crate and use the Rust API
- [[Reading PyTorch Checkpoints|Checkpoint-Reading]] — archives, metadata, and state dictionaries
- [[Tensor Data|Tensor-Data]] — tensor reads, shapes, strides, and `f32` conversion
- [[Voice Model Metadata|Voice-Models]] — inspect and validate supported voice-model configs
- [[FAISS IVF-Flat|Faiss-IVF-Flat]] — open indexes, search, load, reconstruct, and blend
- [[Command-Line Tools|Command-Line]] — inspect checkpoint and index files
- [[File Formats and Limitations|Formats-and-Limits]] — supported formats and known boundaries
- [[Compatibility and Test Fixtures|Compatibility]] — tested real-world files and fixture coverage

## Project Information

- Current manifest version: `1.0.0`
- Rust edition: 2021; minimum Rust version: `1.74`
- External Cargo dependencies: none
- License: Apache-2.0
- Source: [TamKungZ/pthrs](https://github.com/TamKungZ/pthrs)
- API documentation: [docs.rs/pthrs](https://docs.rs/pthrs)

The documentation describes the current implementation. For byte-level format
details, see `docs/FORMAT.md` and `docs/FAISS_INDEX.md` in the source repository.
