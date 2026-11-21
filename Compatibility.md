# Compatibility and Test Fixtures

This page summarizes fixtures tested during development. Model files are not
included with the crate or this wiki.

## Inference Checkpoints and Indexes

The inference checkpoints below were parsed, validated, and fully decoded to
`f32` without NaN or infinity in the recorded tests. Their indexes were opened
and searched both lazily and in memory, with reconstruction and blending
checked. A stored vector used as a query returned its own ID at distance zero.

| Fixture | Version | Sample rate | Tensors | Vectors | IVF lists |
| --- | --- | ---: | ---: | ---: | ---: |
| Miku (local; source unknown) | v2 | 40 kHz | 457 | 10,170 | 260 |
| Solar V3 (local) | v2 | 40 kHz | 457 | 48,266 | 1,237 |
| Athena Asamiya (local; source unknown) | v2 | 40 kHz | 457 | 43,752 | 1,121 |
| TITAN Medium 32k | v2 | 32 kHz | 457 | 10,000 | 256 |
| Ayaka JP | v1 | 40 kHz | 457 | 85,895 | 2,202 |
| Wanderer JP | v1 | 48 kHz | 516 | 71,988 | 1,845 |
| Diona JP | v2 | 48 kHz | 457 | 167,439 | 4,293 |
| Hatsune Miku default | v2 | 40 kHz | 457 | 173,824 | 4,457 |

Source links and revisions for published fixtures are listed in
`docs/COMPATIBILITY.md` in the source repository.

These examples use F0 and L2 `ilar/full` indexes. Version v2 uses 768 phone
embedding channels; v1 uses 256. The tested v1 files omit the `version` field
and rely on the feature-width fallback.

## Other Checkpoints

| File | Tensors | Elements | dtype |
| --- | ---: | ---: | --- |
| fairseq `hubert_base.pt` | 214 | 94,697,600 | F16 |
| `rmvpe_20231006.pt` | 741 | 90,472,917 | F16 |
| `fcpe_c_v001.pt` | 73 | 10,832,953 | F32 |

`hubert_base.pt` contains an `argparse.Namespace` in `cfg`; PTHrs retains it as
an inert value rather than constructing a Python object. In
`rmvpe_20231006.pt`, `num_batches_tracked` counters are stored as F16 and can
decode to infinity, consistent with the stored data. Consumers that do not
need these counters should filter them by name.

The training checkpoint `pretrained/v1/48k/G48k.pth` was also tested and all
606 tensors loaded. It has no exported `config` field, so
`voice_model_info()` rejects it as expected.

## Generated Test Fixtures

The following cases are covered by generated fixtures rather than real-world
files:

- ZIP64, big-endian data, and the legacy single-stream layout
- Sparse inverted-list layout and inner-product indexes
- Direct maps, strided tensors, integer dtypes, and wide dtypes

A real checkpoint recompressed with deflate was also tested and decoded to the
same tensors as the original.

## Interpreting These Results

This table records tested examples; it is not an exhaustive compatibility
guarantee and does not certify every inference pipeline or framework version.
See [[File Formats and Limitations|Formats-and-Limits]] for the supported
format boundaries.
