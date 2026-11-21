# Voice Model Metadata

PTHrs includes helpers for some voice-conversion inference checkpoints that
store generator configuration as a positional list/tuple and use known tensor
names such as `enc_p.emb_phone.weight`. These helpers inspect and validate
metadata; they do not run the model.

## Read and Validate Configuration

```rust
use pthrs::{PthArchive, Result};

fn model_info() -> Result<()> {
    let (archive, model) = PthArchive::open_voice_model("model.pth")?;
    println!("sample rate: {}", model.config.sample_rate);
    println!("speakers: {}", model.config.speaker_count);
    println!("pitch guidance: {}", model.pitch_guidance);
    println!("phone channels: {:?}", model.phone_feature_channels);
    println!("architecture: {:?}", model.architecture()?);
    drop(archive);
    Ok(())
}
```

`open_voice_model` opens the file, reads the configuration, and validates it.
To control validation separately, use `PthArchive::open`,
`checkpoint().voice_model_info()`, and
`VoiceModelInfo::validate(checkpoint)`.

`VoiceModelConfig` contains spectrogram, segment, channel, attention,
residual-block, upsampling, speaker, and sample-rate fields.
`VoiceModelInfo` adds the architecture label, sample-rate label, pitch-guidance
flag, training information, and phone-feature width when available.

## Validation Behavior

`ValidationReport` separates `errors` and `warnings`:

- `is_valid()` is false when errors are present.
- `into_result()` combines errors into an `Err`; warnings are ignored.
- Checks include upsampling/residual-block parameter counts, sample rate, and
  selected required tensors.
- Phone and speaker embedding shapes are checked when the tensors are present.
- Enabled pitch guidance requires a pitch embedding.
- A sample-rate-label or version/feature-width mismatch is reported as a
  warning when it can be identified.

Missing configuration, a non-sequence config, too few fields, or fields with
unexpected types cause `VoiceModelInfo` construction to fail. A training
checkpoint without an exported `config` may still expose its tensors but cannot
use this helper.

## Architecture and Feature Width

`VoiceModelInfo::architecture()` prefers a recognized `version` label and
otherwise uses the phone width from `enc_p.emb_phone.weight`. The known widths
are:

| Architecture | Phone feature width |
| --- | ---: |
| v1 | 256 |
| v2 | 768 |

`validate()` reports a warning when a recognized version label disagrees with
the phone width.

Use `validate_index_dimension(dimension)` to ensure the FAISS index width
matches the checkpoint's detected phone-feature width:

```rust
let index = pthrs::FaissIvfFlatIndex::open("model.index")?;
model.validate_index_dimension(index.dimension())?;
```

This check verifies the dimension and available checkpoint metadata only. It
does not establish that the checkpoint and index came from the same training
run or that they are suitable for a particular inference pipeline.
