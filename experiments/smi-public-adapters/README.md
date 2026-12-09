# Public SMI LoRA adapters on GLM 5.3 Flash

Three public LoRA adapters hosted on [Fireworks Specialized Model Inference (SMI)](https://docs.fireworks.ai/serverless/specialized-model-inference/overview), compared one by one against untuned `accounts/fireworks/models/glm-5p3-flash`. No training or `load-lora` step is needed: every adapter is already live on serverless and billed per token at GLM 5.3 Flash Standard rates ($0.15 / 1M input, $0.50 / 1M output).

| Adapter | Model ID | Target behavior | Result on vibe prompt |
|---|---|---|---|
| **Caveman** | `accounts/fireworks/models/glm5p3-flash-us-caveman-lora` | Terse developer answers (documented public SMI adapter) | 271 -> 32 words (−88%), 457 -> 62 output tokens (−86%) |
| **E-vasion** | `accounts/fireworks/models/glm53-flash-evasion` | Lipogrammatic writing without the letter `e` | 12.6 -> 0.0 `e`/`E` per 100 letters (0 in 192 letters) |
| **Taste** | `accounts/fireworks/models/glm53-flash-taste` | Front-end web UI design | 960 -> 3,627 output tokens; adds drafting grid, animated SVG pavilion, responsive layout |

Full code, prompts, and cached outputs live in [`smi_public_adapters.ipynb`](smi_public_adapters.ipynb).

## Caveman: backup failure triage

Prompt: failed daily 02:00 UTC backup, error log at `/var/log/backup/latest.err`, retry with `backupctl run --now`.

![Caveman vs base visible word count](figures/caveman_words.png)

Caveman cut visible words from 271 to 32 (and output tokens from 457 to 62) while keeping the three requested facts: tomorrow's 02:00 UTC schedule, `cat /var/log/backup/latest.err`, and `backupctl run --now`. It dropped the scheduler checks (`crontab -l`, `systemctl list-timers`), disk/mount checks, and the warning against blind-retrying into a full disk. First-call latency was 16.1s vs. 4.8s for base (cold-adapter load).

## E-vasion: fox and the lost hat

Prompt: *"Write a short story about a fox finding a lost hat."* Neither model was asked to avoid `e`.

![E-vasion vs base e/E per 100 letters](figures/evasion_e_rate.png)

Base used 182 `e`/`E` across 1,446 letters (12.6 per 100) in a 354-word story. E-vasion used 0 across 192 letters:

> A cunning crimson fox, out at dawn, found a soft gray hat in a glinting brook, caught on a branch. Sniffing at it, fox was curious, so fox put it on, did a small twirl, and did pass it on to a timorous old mous, who thank-fully slid it on as a warm burrow.

It held zero `e` at the cost of length (54 words, two sentences) and spelling (`mous`, `thank-fully`).

## Taste: Form & Field studio hero

Prompt: standalone HTML + inline CSS hero section for an independent architecture studio named *Form & Field*, with no external dependencies.

![Base vs Taste rendered HTML hero pages](figures/taste_hero_comparison.png)

Base produced a single-column editorial hero in 960 output tokens (4.9s). Taste spent 3,627 tokens (14.3s) to build a drafting-vellum layout with a subtle grid, hairline header/footer, responsive breakpoint, and an inline one-point-perspective SVG pavilion whose strokes animate in. Two prompt deviations on Taste's side: it added a small `<script>` for cursor parallax and appended a **Design notes** section after `</html>`, whereas base returned HTML only.

## Run it

```bash
# repo root .env needs FIREWORKS_API_KEY
jupyter notebook experiments/smi-public-adapters/smi_public_adapters.ipynb
```

All six calls cost roughly $0.003 total at Standard rates and cache to `runs/public_adapters_cache.json`.

## Caveats

- **Single-prompt vibe checks, not benchmarks.** Each adapter was tested on one prompt matched to its specialty at `reasoning_effort="low"`.
- **Undocumented endpoints.** Only `glm5p3-flash-us-caveman-lora` is listed in Fireworks' public SMI docs; `glm53-flash-evasion` and `glm53-flash-taste` are live on `/inference/v1/chat/completions` as of Dec 9, 2026, and could change or be retired without notice.
- **Control-plane metadata returns 404.** Calling `fw.models.get(..., account_id="fireworks")` returns 404 for all three public adapters; call them directly on `/inference/v1/chat/completions`.
