# Command-Line Tools

PTHrs includes two binaries for inspecting files without writing a Rust
program.

## `pthrs-inspect`

```text
pthrs-inspect <model.pth> [--list] [--validate] [--tensor NAME] [--values N]
```

Examples:

```text
pthrs-inspect model.pth --validate
pthrs-inspect model.pth --list
pthrs-inspect model.pth --tensor enc_p.emb_phone.weight --values 8
```

- Prints the pickle protocol, serialization version, byte order, tensor count,
  and top-level metadata.
- `--validate` prints a summary and attempts to read and validate voice-model
  metadata.
- `--list` lists each tensor's dtype, shape, stride, storage, and offset.
- `--tensor NAME` reads the named tensor and prints its metadata.
- `--values N` prints the first N values as `f32` (default: 8). Use `0` to
  suppress tensor values.

Voice-model metadata is optional for general checkpoint inspection. A file
without a recognized voice configuration can still be inspected; the CLI
reports why model metadata could not be read.

## `pthrs-index-inspect`

```text
pthrs-index-inspect <model.index> [--query-id ID] [--k N] [--nprobe N]
```

Examples:

```text
pthrs-index-inspect model.index
pthrs-index-inspect model.index --query-id 0 --k 8 --nprobe 1
```

The command prints the metric, dimension, vector/list counts, default
`nprobe`, and trained status. With `--query-id`, it loads the index into
memory, reconstructs the vector for that ID, and uses it as a query to display
neighbors. It is an index inspection tool, not an audio or feature encoder.

## Build from Source

From the repository:

```text
cargo build --release --bins
cargo run --release --bin pthrs-inspect -- model.pth --validate
```

On file or parsing errors, the CLI prints a message prefixed with `error:` and
exits with a failure status.
