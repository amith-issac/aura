# AURA: Universal Restoration Agent

AURA repairs degraded photos through a chat interface. You attach an image and say what is wrong ("remove the haze", "brighten the face"). A group of agents plans the fix, runs the restoration tools in a sensible order, scores the result and undoes any step that made it worse.

It was built as an internship project on agentic image restoration and combines ideas from two papers, [MAIR and IAMAgent](#credits). It is an independent implementation, not the authors' code.

## How it works

1. **Scheduler** finds the degradations and plans the work, using an OpenAI model if a key is set and keyword and image-statistics rules otherwise.
2. **Experts** run the tools in three stages, the reverse of how damage builds up: compression, then imaging (noise, blur, resolution), then scene (rain, haze, low light).
3. **Critique** scores each stage and rolls it back if quality drops.
4. **Region refinement** limits the edit to one area, such as the face, sky or shadows.

| Task | Model | Without the model |
|---|---|---|
| JPEG artifacts | Swin2SR | Bilateral filter |
| Denoising | Restormer, Swin2SR | Non-local means |
| Deblurring | Restormer | Unsharp mask |
| Super-resolution (2x, 4x) | Swin2SR | Bicubic (2x) |
| Deraining | Restormer | Median filter |
| Dehazing | none | Dark channel prior |
| Low light | none | Gamma or histogram equalization |

## Setup

Needs Python 3.9 or newer. A CUDA GPU is optional; development used an 8 GB RTX 4060.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-optional.txt   # Restormer, quality metrics, Gradio, tests
python -m aura.web.server
```

Then open http://127.0.0.1:7860. Swin2SR and Restormer weights download on first use.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | not set | Use an OpenAI model for planning. **Your images are then sent to OpenAI.** |
| `AURA_LLM_MODEL` | `gpt-4o-mini` | Planning model |
| `AURA_DEEP_MODELS` | `1` | `0` uses only the classical tools, with no downloads |
| `AURA_HOST`, `AURA_PORT` | `127.0.0.1`, `7860` | Server address. There is no login, so take care before exposing it. |

A Gradio interface is also available: `python -m aura.web.gradio_app`.

## Project layout

```
aura/
  agents/      scheduler, experts, critique, LLM access
  pipeline/    three-stage pipeline and chat system
  tools/       tool registry, classical filters, region masks
  web/         FastAPI server, frontend, Gradio app
scripts/       diagnose_tools.py runs every tool on one image
tests/
```

Run the tests with `python -m pytest`. They work offline and need no model weights.

## Limitations

- Region masks come from colour and brightness rules, not a segmentation model, so they are approximate.
- The tool named `DehazeFormer_Outdoor` is a classical dark-channel method. It does not use DehazeFormer weights.
- The default quality score only measures brightness and sharpness, so it can undo good denoising or deraining.
- The real-world Swin2SR model (`Swin2SR_SR_GAN`) needs PyTorch 2.6 or newer; older versions fall back to bicubic.
- Results have not been benchmarked against the papers.
- Conversations are kept in memory and are lost when the server stops.

## Credits

- X. Jiang, G. Li, B. Chen, J. Zhang. "Multi-Agent Image Restoration" (MAIR). *International Journal of Computer Vision*, 134:205, 2026. [doi:10.1007/s11263-026-02792-5](https://doi.org/10.1007/s11263-026-02792-5)
- Y. Wei et al. "IAMAgent: Toward an Interactive and Adaptive Multi-Agent System for Image Restoration". *IEEE Transactions on Image Processing*, vol. 35, 2026. [doi:10.1109/TIP.2026.3671594](https://doi.org/10.1109/TIP.2026.3671594)
- Models: [Swin2SR](https://huggingface.co/caidas) and Restormer, through [DeepInverse](https://github.com/deepinv/deepinv).

Bundled frontend libraries are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Acknowledgements

Thanks to Aswik Bal K M for discussing ideas on the same papers during the internship. We each built our own separate implementation.
