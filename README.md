<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xenolith-paper.svg">
    <img src="assets/xenolith-graphite.svg" alt="Xenolith" width="360">
  </picture>
</p>

<p align="center"><strong>Xellum · Mellum on Intel integrated GPUs.</strong></p>

Xellum is a fork of [Xenolith](https://github.com/simoneiacomino/xenolith) made for our demo of the JetBrains challenge at hackaTUM 2026.
It adds support for JetBrains’ Mellum 2.1 12B-A2.5B Instruct to Xenolith.

The demo runs Mellum locally. The challenge submission uses the organizers’ LiteLLM endpoint.

<p align="center">
  <a href="https://xenolith.it">Xenolith website</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="#gpu-compatibility">GPU compatibility</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

## About

Xenolith is a C inference engine for Linux. It uses the GPU to process the prompt and the CPU to generate the response. The original engine supports Gemma 4 26B-A4B QAT.

## Quick start

From this checkout, build the engine and download the Mellum GGUF with the Hugging Face CLI. The binary is still called `xenolith`. The [build guide](docs/build.md#mellum-21-instruct) has the dependencies and model checksum.

```sh
make
model=Mellum2.1-12B-A2.5B-Instruct-MXFP4_MOE.gguf
hf download JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF "$model" \
    --revision a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1 --local-dir models
./xenolith chat "models/$model" --no-config
```

To use Mellum with the privacy gateway, start the engine on a Unix socket. The model stays loaded between requests.

```sh
./xenolith serve "models/$model" --no-config --socket "$XDG_RUNTIME_DIR/mellum-demo.sock"
```

Here is the original Xenolith demo with Gemma 4:

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/xenolith-three-clients-v2-poster.png">
  <img src="assets/xenolith-three-clients-v2.gif" alt="Xenolith chat writes a checklist, XenoPi reads an image, and CodeXe inspects a local manifest through a tool call.">
</picture>

## Benchmarks

### Mellum 2.1 Instruct

Measured on an HP Envy 17 with a Core i7-13700H, Iris Xe and 32 GB of RAM. Each engine used the same MXFP4_MOE GGUF and two prompts of 256 tokens from CPython and 1,024 tokens from *I promessi sposi*.

| Tokens/s | Xellum | llama.cpp CPU | llama.cpp Vulkan |
|---|---:|---:|---:|
| Prefill, 256 tokens (CPython) | **350.31** | 54.28 | 217.01 |
| Prefill, 1024 tokens (Manzoni) | **357.38** | 52.08 | 256.56 |
| Decode after 256 tokens (CPython) | **21.00** | 19.99 | 15.06 |
| Decode after 1024 tokens (Manzoni) | **19.11** | 16.02 | 14.59 |

Each rate uses the average time of two runs after warmup. Decode covers the last 24 of 28 fixed tokens. Timing excludes model loading, tokenization and sampling. llama.cpp used six P-cores for CPU inference and full GPU offload with Flash Attention for Vulkan. [Samples](bench/mellum-iris-xe-20261128.csv)

### Gemma 4 26B-A4B QAT

These are the original Xenolith results on the same laptop.

| Token/s | Xenolith | llama.cpp CPU | llama.cpp Vulkan |
|---|---:|---:|---:|
| pp512 | **204,27** | 70,59 | 189,07 |
| pp2048 | **171,08** | 51,11 | 160,67 |
| tg128 | **18,39** | 14,66 | 11,96 |

These are medians of three measurements per row on the target laptop. The llama.cpp CPU column uses one profile throughout: six generation threads, twenty batch threads, CPUs 0–19, mmap, and no BLAS. The input is the same fixed synthetic token sequence for all engines; `tg128` starts from an empty context. The measured samples and instructions for checking or repeating the comparison are in [bench/compare_pp_tg.md](bench/compare_pp_tg.md). Results from a new run can vary with system conditions.

Fable and Sol were used to develop and optimize the Xenolith kernels.

## GPU compatibility

Xenolith targets Intel integrated GPUs based on the Xe architecture, on Linux using Level Zero (`intel-compute-runtime`). Compatibility is tracked by GPU device ID. Discrete GPUs are not enabled.

- **Tested:** a successful Xenolith run has been reported on a system with this device ID. This does not imply validation on every system or driver version.
- **Untested:** enabled based on expected compatibility, but a successful Xenolith run has not yet been reported. The engine prints a notice and continues initialization.

All IDs below are hexadecimal and use Intel vendor ID `8086`. IDs not listed are not enabled. A compatible driver and sufficient system memory are required. The table below records tests of the original Xenolith engine. Mellum was tested on Iris Xe (`8086:a7a0`).

| GPU platform | GPU architecture | Tested device IDs | Untested device IDs |
|---|---|---|---|
| **Tiger Lake** | Xe-LP | — | `9a40`, `9a49`, `9a59`, `9a60`, `9a68`, `9a70`, `9a78` |
| **Rocket Lake** | Xe-LP | — | `4c80`, `4c8a`, `4c8b`, `4c8c`, `4c90`, `4c9a` |
| **Alder Lake mobile** | Xe-LP | — | `4626`, `4628`, `462a`, `46a0`, `46a1`, `46a3`, `46a6`, `46a8`, `46aa`, `46b0`, `46b1`, `46b3`, `46c0`, `46c1`, `46c3` |
| **Alder Lake desktop** | Xe-LP | — | `4680`, `4682`, `4688`, `468a`, `468b`, `4690`, `4692`, `4693` |
| **Alder Lake-N / Twin Lake** | Xe-LP | — | `46d0`, `46d1`, `46d2`, `46d3`, `46d4` |
| **Raptor Lake mobile / refresh** | Xe-LP | `a7a0` | `a720`, `a721`, `a7a1`, `a7a8`, `a7a9`, `a7aa`, `a7ab`, `a7ac`, `a7ad` |
| **Raptor Lake desktop / refresh** | Xe-LP | — | `a780`, `a781`, `a782`, `a783`, `a788`, `a789`, `a78a`, `a78b` |
| **Meteor Lake** | Xe-LPG | — | `7d40`, `7d45`, `7d55`, `7dd5` |
| **Arrow Lake** | Xe-LPG / Xe-LPG+ | `7d51` | `7d41`, `7d67`, `7dd1` |
| **Lunar Lake** | Xe2 | `64a0` | `6420`, `64b0` |
| **Panther Lake** | Xe3 | `b080` | `b081`, `b082`, `b083`, `b084`, `b085`, `b086`, `b087`, `b08f`, `b090`, `b0a0`, `b0b0` |
| **Wildcat Lake** | Xe3 | — | `fd80`, `fd81` |
| **Nova Lake (Xe3 GPU)** | Xe3 | — | `d740`, `d741`, `d742`, `d743`, `d744`, `d745` |
| **Nova Lake (Xe3P GPU)** | Xe3P | — | `d74a`, `d74b`, `d750`, `d751`, `d752`, `d753`, `d754`, `d755`, `d756`, `d757`, `d75f` |

Device IDs are based on [Intel Compute Runtime](https://github.com/intel/compute-runtime/blob/master/shared/source/dll/devices/devices_base.inl), with platform names cross-checked against Intel's [i915](https://dgpu-docs.intel.com/overview/supported-hardware/i915-driver-gpus.html) and [Xe](https://dgpu-docs.intel.com/overview/supported-hardware/xe-driver-gpus.html) hardware tables and the [Linux PCI ID definitions](https://github.com/torvalds/linux/blob/master/include/drm/intel/pciids.h). Tested status refers to Xenolith runs, not Intel's driver support status.

Tested configurations:

| GPU device ID | Processor / GPU | Test source |
|---|---|---|
| `8086:a7a0` | Core i7-13700H / Iris Xe, 32 GB RAM | Maintainer's HP Envy 17; [benchmark results](bench/compare_pp_tg.md) |
| `8086:7d51` | Core Ultra 7 255H / Arc 140T | [aziis98's report in PR #2](https://github.com/simoneiacomino/xenolith/pull/2) |
| `8086:64a0` | Core Ultra 7 268V / Arc 140V, 32 GB RAM | [raffaeleedidonna's report in PR #6](https://github.com/simoneiacomino/xenolith/pull/6); Windows 11, Ubuntu 24.04 under WSL2 |
| `8086:b080` | Core Ultra X7 358H / Arc B390 | [CPU worker measurements with full-model prefill](bench/cpu-workers.md) |

If inference works on an untested device, please [open an issue](https://github.com/simoneiacomino/xenolith/issues) or submit a PR with your results so its ID can be marked tested in both the code and this table. If it fails, please open an issue describing the problem. Include the GPU device ID, processor, RAM, OS (including WSL if applicable), driver/runtime versions, Xenolith commit, model, command and relevant output. Device detection alone is not an inference test.

## Protocol

The privacy gateway sends each batch of candidates in an `ephemeral` request over the [Xenolith protocol](docs/protocol.md). Each batch starts with an empty conversation. The same protocol also supports persistent sessions for clients such as [XenoPi](https://github.com/simoneiacomino/xenopi) and [CodeXe](https://github.com/crrisci/codexe).

## Limits

Mellum supports text input and defaults to an 8,192-token context.

## Build from source

On Arch install the build tools, Level Zero, and Intel's GPU runtime:

```sh
sudo pacman -S --needed gcc make binutils coreutils level-zero-headers level-zero-loader intel-compute-runtime
```

Build from the root of this fork with `make`, then follow the [quick start](#quick-start) to run Mellum.

To install the built command for your user:

```sh
make install
```

See the [source build guide](docs/build.md) for dependencies, install prefixes and staging.

## Documentation

See the [documentation index](docs/README.md) for CLI usage, C integration,
vision, tuning and tests.

## Acknowledgments

The hackaTUM demo is by [Simone](https://github.com/simoneiacomino) and [Raffaele](https://github.com/raffaeleedidonna).

Thanks to:

- [Raffaele](https://github.com/raffaeleedidonna), for helping build and maintain Xenolith.
- [Francesco](https://github.com/crrisci), for his work on [CodeXe](https://github.com/crrisci/codexe).
- [@aziis98](https://github.com/aziis98) and [@madduci](https://github.com/madduci), for being the first to try Xenolith on other machines.

This project was inspired by [antirez’s DwarfStar](https://github.com/antirez/ds4). [llama.cpp](https://github.com/ggml-org/llama.cpp) has also been a useful reference throughout its development.
