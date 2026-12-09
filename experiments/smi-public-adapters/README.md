# Public SMI LoRA adapters on GLM 5.3 Flash

Three public LoRA adapters hosted on [Fireworks Specialized Model Inference (SMI)](https://docs.fireworks.ai/serverless/specialized-model-inference/overview), compared one by one against untuned `accounts/fireworks/models/glm-5p3-flash`. No training or `load-lora` step is needed: every adapter is already live on serverless and billed per token at GLM 5.3 Flash Standard rates ($0.15 / 1M input, $0.50 / 1M output).

| Adapter | Model ID | Target behavior | Result on vibe prompt |
|---|---|---|---|
| **Caveman** | `accounts/fireworks/models/glm5p3-flash-us-caveman-lora` | Terse developer answers (documented public SMI adapter) | 271 -> 32 words (−88%), 457 -> 62 output tokens (−86%) |
| **E-vasion** | `accounts/fireworks/models/glm53-flash-evasion` | Lipogrammatic writing without the letter `e` | 12.6 -> 0.0 `e`/`E` per 100 letters (0 in 192 letters) |
| **Taste** | `accounts/fireworks/models/glm53-flash-taste` | Front-end web UI design | 960 -> 3,627 output tokens; adds drafting grid, animated SVG pavilion, responsive layout |

Full code, prompts, and cached outputs live in [`smi_public_adapters.ipynb`](smi_public_adapters.ipynb) (all six calls cost roughly $0.003 total at Standard rates).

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
