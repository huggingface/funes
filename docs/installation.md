# Installing funes

funes is a single binary. The installers download the prebuilt binary for your platform, check it
against its release's checksum and version, and install it.

## Linux, macOS

```bash
curl -fsSL "https://huggingface.co/buckets/huggingface/funes/resolve/install.sh" | sh
```

The binary goes to `~/.local/bin`, and the installer tells you if that directory is not on your
`PATH`. Options go after `sh -s --`:

- `-b <dir>` installs it in another directory (or set `FUNES_INSTALL_DIR`).
- `-v <tag>` installs another release than the latest (or set `FUNES_VERSION`).

## Windows

Run this in PowerShell (Windows PowerShell 5.1, which every Windows has, or later):

```powershell
irm "https://huggingface.co/buckets/huggingface/funes/resolve/install.ps1" | iex
```

The binary goes to `~\.local\bin`, and the installer adds that directory to your user `PATH`. It
needs no administrator rights. Set `FUNES_INSTALL_DIR` or `FUNES_VERSION` before running it to
change the directory or the release. Run from a file, the script takes `-InstallDir`, `-Version`
and `-NoPathUpdate`.

The prebuilt binary is for x86-64 Windows 10 and 11. On other processors, build from source.

## Updating

```bash
funes update
```

It replaces the binary with the latest build for your platform, then brings your agent integrations
to their newest release. `funes update --force` reinstalls the current binary. `funes status` tells
you when a new release is out.

Windows does not let a running program be overwritten, and an agent's MCP server is a running
funes. So on Windows, the installer and `funes update` rename the old binary to
`funes.exe.<pid>.old`, and a later run deletes it. Nothing needs to be closed first. Running agents
keep the old funes until they restart.

## Prebuilt binaries

The release binaries and their `SHA256SUMS` manifest are in the
[release bucket](https://huggingface.co/buckets/huggingface/funes):

| Platform | Binary |
| --- | --- |
| Linux x86_64 | `funes-x86_64-linux` |
| Linux aarch64 | `funes-aarch64-linux` |
| macOS Apple Silicon | `funes-arm64-apple-darwin` |
| Windows x86_64 | `funes-x86_64-windows.exe` |

The checksum catches a corrupt, truncated or mismatched download. It does not prove where the
binary comes from, since the checksum sits in the same bucket.

## Building from source

You need a Rust toolchain. On Windows, you also need the MSVC toolchain (the "Desktop development
with C++" workload of Visual Studio or of its Build Tools).

Then build, and run the tests if you want:

```bash
cargo build --release   # the binary is target/release/funes
cargo test              # downloads the embedder and reranker weights on the first run
```

Inference (embedding and reranking) runs on a built-in backend: Accelerate on macOS, pure Rust on
Linux and Windows. So the default build needs no ML runtime, and runs on any glibc 2.35 or later
(Ubuntu 22.04). On macOS 15 or later, indexing and recall run their models on the GPU through
Metal, and fall back to the CPU where no GPU starts.

On Linux and Windows, bulk embedding and reranking use an NVIDIA GPU (T4 or newer) with its
driver and cuBLAS 12 or 13. On Windows, put the directory containing `cublas64_13.dll` or
`cublas64_12.dll` and its matching cuBLASLt DLL on `PATH`. On Linux, NVIDIA's `cuda` runtime
images include cuBLAS. The libraries load at run time, so building funes needs no CUDA toolkit.
If the GPU cannot start or a call fails, funes runs that call and subsequent calls on the CPU.
To use only the CPU, set `CUDA_VISIBLE_DEVICES=-1` before starting funes.

An ONNX Runtime backend is available as an option:

```bash
cargo build --release --no-default-features --features onnx   # ONNX backend instead
cargo run --release --features onnx --example score_models    # score the built-in backend against it
```
