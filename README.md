# Kev context compressor for Hermes Agent

Kev ranks old conversation rows by whether the agent still needs them verbatim. It keeps recent rows and user/system messages, and keeps or drops tool calls with their results. It uses a local model for scoring rather than generating a summary. If scoring fails, Hermes runs its configured stock compressor.

## Run the scorer

Use a [llama.cpp build with System One support](https://github.com/ggml-org/llama.cpp/pull/29818) and the [Kev 0.8B GGUF](https://huggingface.co/ggml-org/Kev-0.8B-GGUF). With a recent `llama-server` built with Hugging Face download support:

```sh
llama-server -hf ggml-org/Kev-0.8B-GGUF:Q8_0 --host 127.0.0.1 --port 8123 --ctx-size 32768 --parallel 1
```

If the model is already downloaded, replace `-hf ggml-org/Kev-0.8B-GGUF:Q8_0` with `--model /path/to/Kev-0.8B-Q8_0.gguf`. Kev is a decision model: use `/v1/systemone`, not `/completion` or `/v1/chat/completions`.

## Install in Hermes

```sh
git clone --branch main --single-branch https://github.com/RendelGadaffi/kev-compressor-plugin-public.git "${HERMES_HOME:-$HOME/.hermes}/plugins/kev"
```

Set this in the Hermes profile's `config.yaml`, then start a new Hermes process:

```yaml
context:
  engine: kev
```

The default scorer URL is `http://127.0.0.1:8123/v1/systemone`. To override it, set `CC_SCORER_URL` in the Hermes process environment. The plugin sends conversation excerpts to the configured scorer. Leave it on loopback unless you trust the destination with that data. `CC_KEEP_RATIO` optionally overrides the retention fraction; its default is `0.30` when no retention setting is present in `compression`.

Requires the Hermes context-engine API with `EngineHost.stock_compressor()`. To run the regression tests from this repository, put a compatible Hermes source checkout on `PYTHONPATH` and run `python -m unittest discover -s tests -v`. The automated tests use a local HTTP fixture and do not require model weights.

This repository is a public snapshot. The development repository is separate and is not synchronized automatically. Model weights are not included.
