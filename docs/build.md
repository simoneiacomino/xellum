# Build Xenolith from source

Commands run from the repository root. On Arch Linux, install the build tools
and Level Zero runtime dependencies:

```sh
sudo pacman -S --needed gcc make binutils coreutils level-zero-headers level-zero-loader intel-compute-runtime
```

Get Unsloth's [Gemma 4 26B-A4B IT QAT UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf), then build and configure Xenolith:

```sh
make
./xenolith config init --model /absolute/path/model.gguf --ctx 65536
./xenolith chat
```

The build embeds SPIR-V modules in the executable. The offline compiler
uses Xe-LP for the common kernels, DG2 for F16 projections and PVC for
three-stage attention. Level Zero compiles for the selected GPU at startup.
Xenolith selects the XMX paths automatically based on device capabilities and
prefill shape. Dense Q4 projections on the F16 path use 32 × 64 workgroup
tiles for 512-row chunks when the output width is divisible by 64. Shorter
chunks use the general dense kernel. The specialized kernel decodes Q4
weights in FP16 on devices that support denormals, infinity, NaN and
round-to-nearest in FP16. Other XMX devices decode the same tile in FP32.
Both paths accumulate in FP32. The routed experts fuse the gate and up
projections with GELU and multiplication. Their down projection reuses the same
expert row tiles in one indirect launch per layer and FFN chunk. Each workgroup
covers up to 32 assigned rows and 64 output columns, including partial expert
tiles. The shared expert uses the fused gate/up kernel for full 512-row FFN
chunks. Shorter shared chunks use separate
projections. The three-stage path reserves up to 512 MiB of shared scratch
across both surfaces when enabled. `make quality-build-info` lists the embedded
modules. Lines beginning with `XE_QUALITY_DISPATCH` report the selected paths
and the reasons for using common kernels.

Configuration is shared with packaged installations. Initialization does not
download a model or overwrite an existing configuration. Add
`--mmproj /absolute/path/mmproj-F16.gguf` to `config init` to enable vision.
See the [CLI reference](cli.md#native-configuration) for configuration paths
and options.

To install the built command for your user:

```sh
make install
```

By default, `make install` places `xenolith` under `~/.local/bin`. Set
`PREFIX=/chosen/root` to use another installation prefix. Packagers can stage
the command with `make install PREFIX=/usr DESTDIR=/absolute/staging`; `DESTDIR`
is prepended to the install path. The target installs only the `xenolith`
command and refuses to replace a symlink or directory at that command path.

For a Level Zero device/runtime check that does not load model weights, see
[`xenolith check-device`](cli.md#device-check). For all commands and options,
run `./xenolith --help`.

## Mellum 2.1 Instruct

For text inference, build Xenolith and use JetBrains' MXFP4_MOE checkpoint. The following uses the Hugging Face CLI to
download the model. Run from the Xenolith source directory.

```sh
make
model=Mellum2.1-12B-A2.5B-Instruct-MXFP4_MOE.gguf
hf download JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF "$model" \
    --revision a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1 --local-dir models
printf '%s  %s\n' aa9cd4212c79106e2652697cdc957fc317b2740afb87017a167b42683ad3c2a1 "models/$model" | sha256sum -c
./xenolith chat "models/$model" --no-config --ctx 8192
```

Use `run` for a raw text prompt and `chat` for the Instruct template. The
Arc B390 uses XMX projections. Intel Iris Xe uses SIMD16 integer dot products
with blockwise Q8 activations. Gate and up projections store a separate sign
plane, adding about 0.86 GiB to the expert weights on Iris Xe. Down projections
use 17 bytes per block of 32 weights. CPU decode and GPU prefill share these weights.
Mellum defaults to an 8192-token context. Set `--ctx` to select a different
capacity up to 131072 tokens.

To serve the same checkpoint over the Xenolith protocol:

```sh
./xenolith serve "models/$model" --no-config --cache-budget 0 --socket "$XDG_RUNTIME_DIR/xellum.sock"
```

Use `./xenolith wire "models/$model" --no-config` for JSON-lines over
standard input and output. Both commands default to 8192 tokens. See the
[protocol capabilities and classification example](protocol.md#discover-the-service).
