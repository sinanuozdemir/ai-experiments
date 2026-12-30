"""An LLM playing TextArena's Wordle-v0, plus free scripted yardsticks.

TextArena owns the game (rules, secret word, feedback, reward); this file only turns its text
observation into a model call and the model's reply into a guess, like royale_llm.py does for RoyaleGym.

TextArena's Wordle-v0, as read from textarena 0.7.4:
- Its own secret list is 156 common 5-letter nouns (NLTK "en-basic", noun-tagged); `seed` picks one.
  The benchmark instead plays secrets from pools/common_v2.json (1,252 common words, see build_common_pool);
  only the secret is swapped, the rules and the guess dictionary are TextArena's.
- 6 valid guesses. A guess must be in brackets ("[crane]"), 5 letters, an English word, not repeated.
- An invalid move gets a warning and a retry; a second invalid move in a row ends the game.
- Reward: 1 for a win; otherwise the last guess's share of greens (+ half per yellow).
- The observation is the whole game so far as text (rules, every guess, every feedback line).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nltk

if not getattr(nltk.download, "_quiet", False):   # TextArena calls nltk.download("words") on every new game
    _nltk_download = nltk.download
    nltk.download = lambda *a, **k: _nltk_download(*a, **{**k, "quiet": True})
    nltk.download._quiet = True
try:   # nltk >= 3.10 runs every regex under a 5 s wall-clock limit; with hundreds of game threads a trivial match
    import nltk.redos   # can wait longer than that for the CPU and fail the game. Inputs here are trusted.
    nltk.redos.DEFAULT_TIMEOUT = None
except ImportError:
    pass

# TextArena builds a fresh EnglishDictionary (about 1.8 s of pure-Python work) for every Wordle game. With hundreds of
# game threads that serialises on the GIL for minutes before any model call. Games only read it, so share one.
import functools
import textarena.envs.Wordle.env as _wordle_env
if not getattr(_wordle_env.EnglishDictionary, "_shared", False):
    _wordle_env.EnglishDictionary = functools.cache(_wordle_env.EnglishDictionary)
    _wordle_env.EnglishDictionary._shared = True

ENV_ID = "Wordle-v0"
_reset_lock = threading.Lock()   # TextArena picks the secret with the global `random`, so resets must not overlap

SYSTEM = ("You are playing a word game. Read the game text, think as much as you need, then end your reply "
          "with exactly one guess: a 5-letter English word in square brackets, for example [crane].")


def make(env_id: str = ENV_ID):
    import textarena as ta
    return ta.make(env_id)


def base(env):
    """The WordleEnv under TextArena's wrappers (for the secret word and guess history)."""
    while hasattr(env, "env"):
        env = env.env
    return env


def reset(env, seed: int):
    with _reset_lock:
        env.reset(num_players=1, seed=seed)
    return base(env).state.game_state["secret_word"]


# ---------------------------------------------------------------------------------------------
# Players: each is a function (observation text, game state) -> reply text
# ---------------------------------------------------------------------------------------------
_GUESS = re.compile(r"\[([A-Za-z]{5})\]")


def parse_guess(text: str) -> str | None:
    """The LAST bracketed 5-letter word in the reply (models often mention examples first)."""
    m = _GUESS.findall(text or "")
    return m[-1].lower() if m else None


def _consistent(word: str, guess: str, feedback: list[str]) -> bool:
    """Would `guess` get exactly `feedback` if the secret were `word`? (Wordle's two-pass rule.)"""
    fb, rest = [None] * 5, list(word)
    for i in range(5):
        if guess[i] == word[i]:
            fb[i], rest[i] = "G", None
    for i in range(5):
        if fb[i] is None:
            if guess[i] in rest:
                fb[i] = "Y"
                rest[rest.index(guess[i])] = None
            else:
                fb[i] = "X"
    return fb == list(feedback)


def random_player(seed: int):
    """Random word from the secret list each turn, never repeating. Knows the list, ignores feedback."""
    rng = random.Random(f"player-{seed}")   # NOT `seed`: TextArena draws the secret with random.seed(seed)

    def act(obs, gs, env):
        tried = {g for g, _ in gs["guess_history"]}
        return f"[{rng.choice([w for w in base(env).word_list if w not in tried])}]"
    return act


def solver_player(seed: int):
    """Keeps only secret-list words consistent with all feedback so far; guesses one at random.
    Knows the secret list (the pool passed to play), which the LLM does not: an upper yardstick, not a fair opponent."""
    rng = random.Random(f"player-{seed}")   # NOT `seed`: TextArena draws the secret with random.seed(seed)

    def act(obs, gs, env):
        cands = [w for w in base(env).word_list
                 if all(_consistent(w, g, fb) for g, fb in gs["guess_history"])]
        tried = {g for g, _ in gs["guess_history"]}
        cands = [w for w in cands if w not in tried] or [w for w in base(env).word_list if w not in tried]
        return f"[{rng.choice(cands)}]"
    return act


_client = {}


DEFAULT_MAX_TOKENS = 8192   # llm_player's default per-move cap


def llm_player(model: str, reasoning_effort: str | None = "low", max_tokens: int = DEFAULT_MAX_TOKENS,
               temperature: float = 0.6, turns: list | None = None):
    """One stateless call per move: system prompt + TextArena's full observation as the user message."""
    from openai import OpenAI
    if "c" not in _client:
        _client["c"] = OpenAI(base_url="https://api.fireworks.ai/inference/v1", api_key=os.environ["FIREWORKS_API_KEY"],
                             timeout=300, max_retries=0)   # a hung request fails after 5 min; our own loop retries it
    name = model if model.startswith("accounts/") else f"accounts/fireworks/models/{model}"

    def act(obs, gs, env):
        kw = dict(model=name, max_tokens=max_tokens, temperature=temperature,
                  messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": obs}])
        if reasoning_effort:
            kw["reasoning_effort"] = reasoning_effort
        t0, raw, think, usage = time.time(), "", "", (0, 0, None)
        for attempt in range(8):   # rate limits / dropped connections: back off up to ~1 min
            try:
                r = _client["c"].chat.completions.create(**kw)
                msg = r.choices[0].message
                raw = msg.content or ""
                think = getattr(msg, "reasoning_content", None) or (getattr(msg, "model_extra", None) or {}).get(
                    "reasoning_content") or ""
                det = getattr(r.usage, "prompt_tokens_details", None)
                usage = (r.usage.prompt_tokens, r.usage.completion_tokens, getattr(det, "cached_tokens", None))
                break
            except Exception as e:  # noqa: BLE001  rate limits, dropped connections
                raw = f"ERROR {type(e).__name__}: {str(e)[:200]}"
                time.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
        g = parse_guess(raw)
        if turns is not None:
            turns.append({"raw": raw, "reasoning": think, "parsed": g, "latency": round(time.time() - t0, 2),
                          "prompt_tokens": usage[0], "completion_tokens": usage[1], "cached_tokens": usage[2]})
        # Hand the env a clean "[word]" when we found one; otherwise the raw text, so the env judges it
        return f"[{g}]" if g else (raw.strip()[-300:] or "[]")
    return act


# ---------------------------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------------------------
def play(player: str, seed: int, env_id: str = ENV_ID, max_calls: int = 20, secret: str | None = None,
         pool: list[str] | None = None, **llm_kw) -> dict:
    """player: 'random', 'solver', or a Fireworks model name. Returns a JSON-able record.

    secret: play this word instead of the seed's (your own word). The env's rules are unchanged.
    pool: the secret list the scripted players search (default TextArena's 156). Guess validity is unchanged."""
    env = make(env_id)
    seeded = reset(env, seed)
    if secret:
        base(env).state.game_state["secret_word"] = secret.lower()
    if pool:
        base(env).word_list = list(pool)
    secret = secret.lower() if secret else seeded
    calls = []
    act = (random_player(seed) if player == "random" else solver_player(seed) if player == "solver"
           else llm_player(player, turns=calls, **llm_kw))
    moves, done = [], False
    while not done and len(moves) < max_calls:
        _, obs = env.get_observation()
        gs = base(env).state.game_state
        n_before = len(gs["guess_history"])
        action = act(obs, gs, env)
        done, _ = env.step(action)
        hist = base(env).state.game_state["guess_history"]
        valid = len(hist) > n_before
        moves.append({"action": action[:80], "valid": valid,
                      "guess": hist[-1][0] if valid else None, "feedback": "".join(hist[-1][1]) if valid else None})
    rewards, info = env.close()
    info = (info or {}).get(0, {})
    hist = base(env).state.game_state["guess_history"]
    won = bool(hist) and all(f == "G" for f in hist[-1][1])
    rec = {"player": player, "env_id": env_id, "seed": seed, "secret": secret, "custom": secret != seeded, "won": won,
           "guesses": len(hist), "invalid": sum(not m["valid"] for m in moves),
           "lost_on_invalid": bool(info.get("invalid_move")) and not won,
           "reward": (rewards or {}).get(0), "reason": info.get("reason"),
           "llm_kw": {k: v for k, v in llm_kw.items() if k != "env_id"}, "moves": moves}
    if calls:
        for m, c in zip(moves, calls):
            m.update(c)
        rec.update({"prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                    "completion_tokens": sum(c["completion_tokens"] for c in calls),
                    "cached_tokens": (sum(c["cached_tokens"] or 0 for c in calls)
                                      if any(c.get("cached_tokens") is not None for c in calls) else None),
                    "unparsed": sum(c["parsed"] is None for c in calls),
                    "errors": sum(c["raw"].startswith("ERROR") for c in calls),
                    "latency_p50": sorted(c["latency"] for c in calls)[len(calls) // 2]})
    return rec


def play_custom(word: str, model: str, out_dir: str = "bench_32k", **llm_kw) -> dict:
    """The model plays one game against YOUR secret word (paid: one game, a few cents). Saved under custom/."""
    word = word.strip().lower()
    if len(word) != 5 or not word.isalpha():
        raise ValueError(f"{word!r}: the secret must be 5 letters")
    env = make(llm_kw.get("env_id", ENV_ID))
    reset(env, 0)
    b = base(env)
    if not b._check_word(word):
        print(f"note: {word!r} is not in TextArena's dictionary, so the model could never submit it as a guess")
    elif POOL_PATH.exists():
        split = next((k for k, v in common_splits().items() if word in v), None)
        print(f"note: {word!r} is in the {split} split of the 1,246-word pool" if split else
              f"note: {word!r} is a valid guess but not in the 1,246-word secret pool (too rare)")
    rec = play(model, 0, secret=word, **llm_kw)
    p = Path(out_dir) / "custom" / f"{model.split('/')[-1]}__{word}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    return rec


def show(rec: dict) -> str:
    """The game as a short transcript."""
    lines = [f"secret: {rec['secret']}   {'WON' if rec['won'] else 'lost'} in {rec['guesses']} guesses"
             f" ({rec['invalid']} invalid)   reward {rec['reward']}"]
    for i, m in enumerate(rec["moves"], 1):
        if m["valid"]:
            lines.append(f"{i:2d}. {m['guess'].upper()}  {m['feedback']}")
        else:
            lines.append(f"{i:2d}. invalid: {m['action']!r}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Many games
# ---------------------------------------------------------------------------------------------
def _save(path: Path, rec: dict) -> None:
    """Write via a temp file + rename, so a stopped kernel never leaves a half-written log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, path)


def _finished(path: Path, max_tokens: int | None = None) -> bool:
    """Saved and valid under a per-move token cap of `max_tokens`.

    Unplayed: missing, half-written (kernel stopped mid-save), or every move a client error.
    Also unplayed: a game played under a smaller cap in which some move hit that cap. A game where no move hit
    its cap would have played out the same under a bigger cap, so it is kept."""
    if not path.exists():
        return False
    try:
        rec = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    if rec.get("moves") and rec.get("errors", 0) >= len(rec["moves"]):
        return False
    if max_tokens and rec.get("player") not in ("random", "solver"):
        cap = (rec.get("llm_kw") or {}).get("max_tokens", DEFAULT_MAX_TOKENS)
        if cap < max_tokens and any((m.get("completion_tokens") or 0) >= cap for m in rec.get("moves", [])):
            return False
    return True


# ---------------------------------------------------------------------------------------------
# A bigger secret pool: ~1,300 common words instead of TextArena's 156 nouns
# ---------------------------------------------------------------------------------------------
POOL_PATH = Path(__file__).parent / "pools" / "common_v2.json"


def _names(words_: list[str]) -> set[str]:
    """Words that are not ordinary lowercase entries in TextArena's US/GB spelling dictionaries (hunspell): names
    such as kerry, pablo, nancy that NLTK's word list carries in lowercase, plus a few non-words."""
    from textarena.envs.utils.word_lists import EnglishDictionary
    d = EnglishDictionary(keep_proper_nouns=True, include_nltk=False)
    lower = {w for w in d.us_words | d.uk_words if w[:1].islower()}
    return {w for w in words_ if w not in lower}


def build_common_pool(min_zipf: float = 3.5, n_test: int = 300, n_val: int = 100,
                      old_splits: str | Path | dict | None = None, path: Path | None = POOL_PATH) -> dict:
    """Freeze the secret pool and its train/val/test splits to `path` (run once; free; deterministic).

    1. Every lowercase 5-letter NLTK word that TextArena accepts as a guess and that wordfreq rates at least
       `min_zipf` (3.5 = about 3 uses per million words), plus TextArena's own 156 secrets. Shuffled with seed 0
       into test / val / train; `old_splits` ({"train","val","test"} over TextArena's 156 words, as used by the
       GLM training run) are carried over so a model trained on old train words is never tested on them.
    2. Names and non-words (see _names) are dropped: a model can fairly refuse to guess "kerry". Test is refilled
       to `n_test` from train words that are not old train words (seed 1); val just shrinks.
    The result's meta records the carried-over splits and every dropped and moved word, so the file stands alone."""
    import wordfreq
    from nltk.corpus import words
    b = base(make())
    if isinstance(old_splits, (str, Path)):
        old_splits = json.loads(Path(old_splits).read_text())
    old = {k: list(old_splits[k]) for k in ("train", "val", "test")} if old_splits else {"train": [], "val": [], "test": []}
    common = {w for w in {x for x in words.words("en") if len(x) == 5 and x.isalpha() and x.islower()}
              if wordfreq.zipf_frequency(w, "en") >= min_zipf and b._check_word(w)}
    pool = sorted(common | set(b.word_list))
    fresh = [w for w in pool if not any(w in old[k] for k in old)]
    random.Random(0).shuffle(fresh)
    test = old["test"] + fresh[: n_test - len(old["test"])]
    fresh = fresh[n_test - len(old["test"]):]
    val = old["val"] + fresh[: n_val - len(old["val"])]
    train = old["train"] + fresh[n_val - len(old["val"]):]
    assert len(set(train) | set(val) | set(test)) == len(train) + len(val) + len(test) == len(pool)
    drop = _names(pool)
    test, val, train = [w for w in test if w not in drop], [w for w in val if w not in drop], [w for w in train if w not in drop]
    movable = [w for w in train if w not in old["train"]]
    moved = random.Random(1).sample(movable, n_test - len(test))
    test, train = test + moved, [w for w in train if w not in moved]
    out = {"meta": {"min_zipf": min_zipf, "wordfreq": __import__("importlib.metadata").metadata.version("wordfreq"),
                    "source": "nltk words('en'), 5 letters, lowercase, accepted by TextArena's dictionary, "
                              "+ TextArena's 156 secrets; names and non-words removed (lowercase hunspell check)",
                    "pool_size": len(train) + len(val) + len(test), "dropped_names": sorted(drop),
                    "moved_train_to_test": moved, "carried_over_splits": old},
           "train": train, "val": val, "test": test}
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(out, indent=1))
    return out


def common_splits(path: Path = POOL_PATH) -> dict:
    """{'train': [...], 'val': [...], 'test': [...]} from the frozen pool file."""
    d = json.loads(Path(path).read_text())
    return {k: d[k] for k in ("train", "val", "test")}


def word_path(out_dir, player, word) -> Path:
    return Path(out_dir) / "logs" / f"{player.split('/')[-1]}__w{word}.json"


def run_words(player: str, words: list[str], out_dir: str = "bench_32k", workers: int = 10, on_done=None,
              pool: list[str] | None = None, **kw) -> list[dict]:
    """Play one game per secret word, `workers` at a time. Resumable: finished games are skipped (see _finished).
    Saved as <out_dir>/logs/<player>__w<word>.json.
    Scripted players get a per-word seed (the word's position in `words`) and search `pool`
    (pass the whole frozen pool so the solver does not know which split a word is in)."""
    todo = [(i, w) for i, w in enumerate(words) if not _finished(word_path(out_dir, player, w), kw.get("max_tokens"))]
    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(play, player, 10_000 + i, secret=w, pool=pool, **kw): w for i, w in todo}
        for f in as_completed(futs):
            w = futs[f]
            try:
                rec = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {player} word {w}: {e!r}")
                continue
            rec["custom"] = False
            p = word_path(out_dir, player, w)
            _save(p, rec)
            out.append(rec)
            if on_done:
                on_done(rec)
    return out


def load(out_dir: str = "bench_32k", player: str | None = None, words=None):
    """Saved games as a DataFrame (one row per game, moves dropped), optionally one player and/or some secrets."""
    import pandas as pd
    rows = []
    for p in sorted(Path(out_dir, "logs").glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue   # half-written log; the next run_words() replays it
        if (player and d["player"] != player) or (words is not None and d["secret"] not in words):
            continue
        rows.append({k: v for k, v in d.items() if k != "moves"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Cost: Fireworks serverless Standard prices, USD per 1M tokens (input, cached input, output),
# from docs.fireworks.ai/serverless/pricing, read 2026-12-30
# ---------------------------------------------------------------------------------------------
PRICES = {
    "kimi-k3p1-pro": (2.00, 0.20, 10.00), "kimi-k3p2-flash": (0.30, 0.006, 1.20), "ember-1": (3.00, 0.30, 15.00),
    "minimax-m4": (0.80, 0.05, 3.10), "minimax-m3p1-flash": (0.15, 0.015, 0.60), "glm-5p4": (1.40, 0.26, 4.40),
    "glm-5p3-flash": (0.15, 0.03, 0.50), "deepseek-v4p1-flash-1214": (0.15, 0.003, 0.60),
    "inkling-2-small": (0.30, 0.03, 1.00), "inkling-2-mini": (0.15, 0.015, 0.50),
    "nemotron-lightning-3p5-30b-a3b": (0.05, 0.01, 0.20), "hy4-flash": (0.07, 0.003, 0.281),
    "minimax-m3": (0.30, 0.06, 1.20), "nemotron-3p5-super-vl": (0.20, 0.04, 0.50),
    # hy4p1-flash: serverless, but no published price (not on the pricing page): its cost is left blank
}


def game_cost(rec: dict) -> tuple[float, float] | None:
    """(low, high) USD for one game. Uses recorded cached tokens when the log has them; otherwise
    high = no prompt caching, low = perfect caching (each move's prompt re-uses the previous move's prompt,
    which it starts with). Output tokens are exact either way."""
    price = PRICES.get(rec["player"].split("/")[-1])
    if not price or "moves" not in rec:
        return None
    p_in, p_cache, p_out = (x / 1e6 for x in price)
    lo = hi = 0.0
    prev = 0
    for m in rec["moves"]:
        pt, ct = m.get("prompt_tokens") or 0, m.get("completion_tokens") or 0
        if m.get("cached_tokens") is not None:
            c = m["cached_tokens"]
            lo += (pt - c) * p_in + c * p_cache + ct * p_out
            hi += (pt - c) * p_in + c * p_cache + ct * p_out
        else:
            c = min(prev, pt)
            lo += (pt - c) * p_in + c * p_cache + ct * p_out
            hi += pt * p_in + ct * p_out
        prev = pt if pt else prev
    return lo, hi


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    return (max(0.0, m - c), min(1.0, m + c))


# ---------------------------------------------------------------------------------------------
# Replay: a Wordle-style animation of one saved game (flipping tiles, keyboard, the model's reply)
# ---------------------------------------------------------------------------------------------
_REPLAY = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
:root{--g:#538d4e;--y:#b59f3b;--x:#3a3a3c;--bg:#121213;--line:#3a3a3c;--fg:#f8f8f8;--mut:#9a9a9c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:'Helvetica Neue',Arial,sans-serif}
.wrap{display:flex;gap:24px;padding:10px 18px;align-items:flex-start;flex-wrap:wrap}
.game{display:flex;flex-direction:column;align-items:center;gap:9px;min-width:340px}
h1{margin:0;font-size:21px;letter-spacing:.06em;font-family:Georgia,serif;font-weight:700}
.sub{color:var(--mut);font-size:12px;margin-top:-8px}
.board{display:grid;grid-template-rows:repeat(6,48px);gap:5px;position:relative}
.row{display:grid;grid-template-columns:repeat(5,48px);gap:5px}
.tile{width:48px;height:48px;border:2px solid var(--line);display:flex;align-items:center;justify-content:center;
 font-size:24px;font-weight:700;text-transform:uppercase;user-select:none;perspective:250px}
.tile.filled{border-color:#565758;animation:pop .1s}
.tile.G{background:var(--g);border-color:var(--g)}.tile.Y{background:var(--y);border-color:var(--y)}.tile.X{background:var(--x);border-color:var(--x)}
.tile.flip{animation:flip .5s ease-in-out}
.row.shake{animation:shake .5s}.tile.bounce{animation:bounce .5s}
@keyframes pop{50%{transform:scale(1.1)}}
@keyframes flip{0%{transform:rotateX(0)}50%{transform:rotateX(-90deg)}100%{transform:rotateX(0)}}
@keyframes shake{10%,90%{transform:translateX(-2px)}20%,80%{transform:translateX(4px)}30%,50%,70%{transform:translateX(-6px)}40%,60%{transform:translateX(6px)}}
@keyframes bounce{0%,20%{transform:translateY(0)}40%{transform:translateY(-26px)}50%{transform:translateY(4px)}60%{transform:translateY(-12px)}80%{transform:translateY(2px)}100%{transform:translateY(0)}}
.toast{position:absolute;left:50%;top:-6px;transform:translateX(-50%);background:var(--fg);color:#000;font-weight:700;
 font-size:13px;padding:10px 14px;border-radius:4px;opacity:0;transition:opacity .2s;white-space:nowrap;z-index:3}
.toast.on{opacity:1}
.kb{display:flex;flex-direction:column;gap:5px;align-items:center}.kr{display:flex;gap:5px}
.key{min-width:28px;height:38px;padding:0 6px;border-radius:4px;background:#818384;display:flex;align-items:center;justify-content:center;
 font-weight:700;font-size:13px;text-transform:uppercase;transition:background .3s}
.key.G{background:var(--g)}.key.Y{background:var(--y)}.key.X{background:var(--x)}
.ctl{display:flex;gap:8px;align-items:center}
button,select{background:#2a2a2c;color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:6px 12px;font-size:13px;cursor:pointer}
button:hover{background:#3a3a3c}
.side{flex:1;min-width:320px;max-width:560px;display:flex;flex-direction:column;gap:10px}
.card{border:1px solid var(--line);border-radius:6px;padding:12px 14px}
.lab{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.08em;margin-bottom:6px}
.reply{white-space:pre-wrap;font-family:Menlo,Consolas,monospace;font-size:12px;line-height:1.45;max-height:300px;overflow:auto;color:#d7d7d7}
.reply mark{background:var(--g);color:#fff;padding:0 2px;border-radius:2px}
.meta{font-size:12px;color:var(--mut)}.res{font-size:15px;font-weight:700}
</style></head><body><div class="wrap">
<div class="game"><h1>WORDLE</h1><div class="sub" id="sub"></div>
<div class="board" id="board"><div class="toast" id="toast"></div></div>
<div class="kb" id="kb"></div></div>
<div class="side"><div class="ctl"><button id="play">&#9654; Play</button><button id="step">Step</button><button id="reset">Restart</button>
<select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select></div><div class="card"><div class="lab" id="mlab">Model reply</div><div class="reply" id="reply">Press Play.</div></div>
<div class="card"><div class="lab">Game</div><div class="meta" id="meta"></div><div class="res" id="res"></div></div></div>
</div><script>
const G=__DATA__;
const board=document.getElementById('board'),toast=document.getElementById('toast'),kb=document.getElementById('kb');
const rows=[];
for(let r=0;r<6;r++){const d=document.createElement('div');d.className='row';const ts=[];
 for(let c=0;c<5;c++){const t=document.createElement('div');t.className='tile';d.appendChild(t);ts.push(t)}board.appendChild(d);rows.push({el:d,t:ts})}
const keys={};
['qwertyuiop','asdfghjkl','zxcvbnm'].forEach((line,i)=>{const r=document.createElement('div');r.className='kr';
 if(i==2){const e=document.createElement('div');e.className='key';e.style.minWidth='52px';e.textContent='enter';r.appendChild(e)}
 for(const ch of line){const k=document.createElement('div');k.className='key';k.textContent=ch;r.appendChild(k);keys[ch]=k}
 if(i==2){const b=document.createElement('div');b.className='key';b.style.minWidth='52px';b.innerHTML='&#9003;';r.appendChild(b)}
 kb.appendChild(r)});
document.getElementById('sub').textContent=G.player+(G.custom?' \u00b7 your word':' \u00b7 seed '+G.seed);
document.getElementById('meta').textContent=G.moves.length+' moves \u00b7 '+G.guesses+' valid guesses \u00b7 '+G.invalid+' invalid';
const rank={X:1,Y:2,G:3};
let speed=1,playing=false,i=0,row=0,busy=false,timer=null,kstate={};
const sleep=ms=>new Promise(r=>setTimeout(r,ms/speed));
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function showReply(m,k){const lab=document.getElementById('mlab'),el=document.getElementById('reply');
 lab.textContent='Move '+(k+1)+(m.latency!=null?' \u00b7 '+m.latency+'s \u00b7 '+(m.completion_tokens||0)+' tokens out':'');
 if(m.raw==null){el.textContent='(scripted player: no model reply)';return}
 let s=esc(m.raw.length>3000?'\u2026'+m.raw.slice(-3000):m.raw);
 if(m.parsed){const re=new RegExp('\\['+m.parsed+'\\](?![\\s\\S]*\\['+m.parsed+'\\])','i');s=s.replace(re,x=>'<mark>'+x+'</mark>')}
 el.innerHTML=s;el.scrollTop=el.scrollHeight}
function flash(msg,ms){toast.textContent=msg;toast.classList.add('on');setTimeout(()=>toast.classList.remove('on'),ms/speed)}
async function doMove(k){const m=G.moves[k];showReply(m,k);busy=true;
 const word=(m.valid?m.guess:(m.parsed||(m.action.match(/\[([A-Za-z]{1,5})/)||[,''])[1])).toLowerCase().slice(0,5);
 const R=rows[Math.min(row,5)];
 for(let c=0;c<word.length;c++){R.t[c].textContent=word[c];R.t[c].classList.add('filled');await sleep(110)}
 await sleep(250);
 if(!m.valid){R.el.classList.remove('shake');void R.el.offsetWidth;R.el.classList.add('shake');flash(m.why,1400);await sleep(1300);
  R.t.forEach(t=>{t.textContent='';t.className='tile'});busy=false;return}
 for(let c=0;c<5;c++){const t=R.t[c];t.classList.add('flip');await sleep(250);t.classList.add(m.feedback[c]);await sleep(250);t.classList.remove('flip')}
 for(let c=0;c<5;c++){const ch=word[c],f=m.feedback[c];if(!kstate[ch]||rank[f]>rank[kstate[ch]]){kstate[ch]=f;keys[ch].className='key '+f}}
 row++;
 if(m.feedback==='GGGGG'){await sleep(200);for(let c=0;c<5;c++){R.t[c].classList.add('bounce');await sleep(100)}
  flash(['Genius','Magnificent','Impressive','Splendid','Great','Phew'][Math.min(row-1,5)],2000)}
 busy=false}
function finish(){const r=document.getElementById('res');
 r.innerHTML=G.won?'<span style="color:#6aaa64">Won in '+G.guesses+'</span>':'Lost \u00b7 the word was <span style="color:#c9b458">'+G.secret.toUpperCase()+'</span>';
 if(!G.won)flash(G.secret.toUpperCase(),4000)}
async function next(){if(busy)return false;if(i>=G.moves.length){finish();return false}await doMove(i++);if(i>=G.moves.length)finish();return true}
async function loop(){while(playing){const ok=await next();if(!ok){playing=false;setBtn();break}await sleep(700)}}
function setBtn(){document.getElementById('play').innerHTML=playing?'&#10074;&#10074; Pause':'&#9654; Play'}
document.getElementById('play').onclick=()=>{playing=!playing;setBtn();if(playing)loop()};
document.getElementById('step').onclick=()=>{playing=false;setBtn();next()};
document.getElementById('reset').onclick=()=>{location.reload()};
document.getElementById('speed').onchange=e=>speed=+e.target.value;
</script></body></html>"""


def _why(m: dict, prior: list[str]) -> str:
    if m.get("raw") is not None and m.get("parsed") is None:
        return "No [guess] in the reply"
    w = (m.get("parsed") or "").lower()
    if w and w in prior:
        return "Already guessed"
    return "Not in word list"


def replay_html(rec: dict) -> str:
    """Self-contained HTML page that replays one saved game."""
    prior, moves = [], []
    for m in rec["moves"]:
        mm = {k: m.get(k) for k in ("action", "valid", "guess", "feedback", "raw", "parsed", "latency",
                                    "completion_tokens")}
        if m.get("reasoning"):   # thinking (when the API returns it separately) shown above the answer
            mm["raw"] = m["reasoning"].strip() + "\n\n--- answer ---\n" + (m.get("raw") or "")
        if not m["valid"]:
            mm["why"] = _why(m, prior)
        else:
            prior.append(m["guess"])
        moves.append(mm)
    data = {k: rec[k] for k in ("player", "seed", "secret", "won", "guesses", "invalid")}
    data["custom"] = bool(rec.get("custom"))
    data["moves"] = moves
    return _REPLAY.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))


def replay(rec: dict, path: str | Path | None = None, height: int = 520):
    """Show the replay inside the notebook (and save it as an HTML file you can open in a browser)."""
    import html as _html
    from IPython.display import HTML
    page = replay_html(rec)
    tag = f"custom_{rec['secret']}" if rec.get("custom") else f"w{rec['secret']}"
    path = Path(path or Path("replays") / f"{rec['player'].split('/')[-1]}__{tag}.html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    print("saved:", path.resolve())
    import warnings
    with warnings.catch_warnings():   # IPython warns about any <iframe> in HTML(); srcdoc is what we want here
        warnings.simplefilter("ignore")
        return HTML(f'<iframe srcdoc="{_html.escape(page)}" style="width:100%;height:{height}px;border:0;'
                    f'border-radius:8px;background:#121213"></iframe>')


# ---------------------------------------------------------------------------------------------
# Several models on the same word, boards side by side (no reasoning panel)
# ---------------------------------------------------------------------------------------------
_MULTI = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
:root{--g:#538d4e;--y:#b59f3b;--x:#3a3a3c;--bg:#121213;--line:#3a3a3c;--fg:#f8f8f8;--mut:#9a9a9c;--t:__TILE__px}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:'Helvetica Neue',Arial,sans-serif}
.page{display:flex;gap:22px;padding:12px 16px;align-items:flex-start}
.top{display:flex;flex-direction:column;gap:10px;min-width:130px;padding-top:4px}
h1{margin:0;font-size:20px;letter-spacing:.06em;font-family:Georgia,serif}
.word{color:var(--mut);font-size:12px;line-height:1.5}
.ctl{display:flex;flex-direction:column;gap:6px}
button,select{background:#2a2a2c;color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:5px 11px;font-size:12px;cursor:pointer}
.boards{display:flex;gap:18px;flex:1;justify-content:center}
.col{display:flex;flex-direction:column;align-items:center;gap:7px}
.name{font-size:13px;font-weight:700;max-width:calc(var(--t)*5 + 24px);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.res{font-size:12px;height:16px;color:var(--mut)}.res.win{color:#6aaa64;font-weight:700}.res.loss{color:#c9b458;font-weight:700}
.board{display:grid;grid-template-rows:repeat(6,var(--t));gap:4px;position:relative}
.row{display:grid;grid-template-columns:repeat(5,var(--t));gap:4px}
.tile{width:var(--t);height:var(--t);border:2px solid var(--line);display:flex;align-items:center;justify-content:center;
 font-size:calc(var(--t)*0.5);font-weight:700;text-transform:uppercase}
.tile.filled{border-color:#565758}.tile.G{background:var(--g);border-color:var(--g)}.tile.Y{background:var(--y);border-color:var(--y)}.tile.X{background:var(--x);border-color:var(--x)}
.tile.flip{animation:flip .5s ease-in-out}.row.shake{animation:shake .5s}.tile.bounce{animation:bounce .5s}
@keyframes flip{0%{transform:rotateX(0)}50%{transform:rotateX(-90deg)}100%{transform:rotateX(0)}}
@keyframes shake{10%,90%{transform:translateX(-2px)}20%,80%{transform:translateX(4px)}30%,50%,70%{transform:translateX(-5px)}40%,60%{transform:translateX(5px)}}
@keyframes bounce{0%,20%{transform:translateY(0)}40%{transform:translateY(-18px)}50%{transform:translateY(3px)}60%{transform:translateY(-8px)}100%{transform:translateY(0)}}
.toast{position:absolute;left:50%;top:-4px;transform:translateX(-50%);background:var(--fg);color:#000;font-weight:700;font-size:11px;
 padding:6px 9px;border-radius:4px;opacity:0;transition:opacity .2s;white-space:nowrap;z-index:3}.toast.on{opacity:1}
.kb{display:flex;flex-direction:column;gap:3px;align-items:center}.kr{display:flex;gap:2px}
.key{width:calc(var(--t)*0.5);height:calc(var(--t)*0.62);border-radius:3px;background:#818384;display:flex;align-items:center;
 justify-content:center;font-weight:700;font-size:calc(var(--t)*0.26);text-transform:uppercase}
.key.G{background:var(--g)}.key.Y{background:var(--y)}.key.X{background:var(--x)}
</style></head><body>
<div class="page"><div class="top"><h1>WORDLE</h1><div class="word" id="word"></div><div class="ctl"><button id="play">&#9654; Play</button>
<button id="step">Step</button><button id="reset">Restart</button><select id="speed"><option value="0.5">0.5x</option>
<option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select></div></div>
<div class="boards" id="boards"></div></div><script>
const GS=__DATA__;
document.getElementById('word').innerHTML='secret: <b style="color:#f8f8f8">'+GS[0].secret.toUpperCase()+'</b><br>'+GS.length+' models, same word';
const rank={X:1,Y:2,G:3};let speed=1,playing=false,i=0,busy=false;
const sleep=ms=>new Promise(r=>setTimeout(r,ms/speed));
const B=GS.map(G=>{const col=document.createElement('div');col.className='col';
 const nm=document.createElement('div');nm.className='name';nm.textContent=G.player;nm.title=G.player;col.appendChild(nm);
 const res=document.createElement('div');res.className='res';res.textContent='\u00a0';col.appendChild(res);
 const board=document.createElement('div');board.className='board';const toast=document.createElement('div');toast.className='toast';board.appendChild(toast);
 const rows=[];for(let r=0;r<6;r++){const d=document.createElement('div');d.className='row';const ts=[];
  for(let c=0;c<5;c++){const t=document.createElement('div');t.className='tile';d.appendChild(t);ts.push(t)}board.appendChild(d);rows.push({el:d,t:ts})}
 col.appendChild(board);const kb=document.createElement('div');kb.className='kb';const keys={};
 ['qwertyuiop','asdfghjkl','zxcvbnm'].forEach(line=>{const r=document.createElement('div');r.className='kr';
  for(const ch of line){const k=document.createElement('div');k.className='key';k.textContent=ch;r.appendChild(k);keys[ch]=k}kb.appendChild(r)});
 col.appendChild(kb);document.getElementById('boards').appendChild(col);
 return {G,res,toast,rows,keys,row:0,ks:{}}});
function flash(b,msg,ms){b.toast.textContent=msg;b.toast.classList.add('on');setTimeout(()=>b.toast.classList.remove('on'),ms/speed)}
async function move(b,k){const m=b.G.moves[k];if(!m)return;
 const word=(m.valid?m.guess:(m.parsed||(m.action.match(/\[([A-Za-z]{1,5})/)||[,''])[1])).toLowerCase().slice(0,5);
 const R=b.rows[Math.min(b.row,5)];
 for(let c=0;c<word.length;c++){R.t[c].textContent=word[c];R.t[c].classList.add('filled');await sleep(90)}
 await sleep(200);
 if(!m.valid){R.el.classList.remove('shake');void R.el.offsetWidth;R.el.classList.add('shake');flash(b,m.why,1200);await sleep(1100);
  R.t.forEach(t=>{t.textContent='';t.className='tile'});return}
 for(let c=0;c<5;c++){const t=R.t[c];t.classList.add('flip');await sleep(220);t.classList.add(m.feedback[c]);await sleep(220);t.classList.remove('flip')}
 for(let c=0;c<5;c++){const ch=word[c],f=m.feedback[c];if(b.keys[ch]&&(!b.ks[ch]||rank[f]>rank[b.ks[ch]])){b.ks[ch]=f;b.keys[ch].className='key '+f}}
 b.row++;
 if(m.feedback==='GGGGG'){for(let c=0;c<5;c++){R.t[c].classList.add('bounce');await sleep(80)}}
 if(k===b.G.moves.length-1)done(b)}
function done(b){b.res.className='res '+(b.G.won?'win':'loss');
 b.res.textContent=b.G.won?'won in '+b.G.guesses+(b.G.invalid?' \u00b7 '+b.G.invalid+' invalid':''):'lost'+(b.G.invalid?' \u00b7 '+b.G.invalid+' invalid':'')}
const N=Math.max(...GS.map(G=>G.moves.length));
async function next(){if(busy||i>=N)return false;busy=true;await Promise.all(B.map(b=>move(b,i)));i++;busy=false;return i<N}
async function loop(){while(playing){const more=await next();if(!more){playing=false;setBtn();break}await sleep(600)}}
function setBtn(){document.getElementById('play').innerHTML=playing?'&#10074;&#10074; Pause':'&#9654; Play'}
document.getElementById('play').onclick=()=>{playing=!playing;setBtn();if(playing)loop()};
document.getElementById('step').onclick=()=>{playing=false;setBtn();next()};
document.getElementById('reset').onclick=()=>location.reload();
document.getElementById('speed').onchange=e=>speed=+e.target.value;
</script></body></html>"""


def play_custom_many(word: str, models: list[str], out_dir: str = "bench_32k", **llm_kw) -> list[dict]:
    """Every model plays one live game against YOUR word, at the same time (paid: a few cents per model)."""
    if not 1 <= len(models) <= 5:
        raise ValueError("pass 1 to 5 models")
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        futs = [ex.submit(play_custom, word, m, out_dir, **llm_kw) for m in models]
        return [f.result() for f in futs]


def replay_many_html(recs: list[dict]) -> str:
    n = len(recs)
    tile = {1: 46, 2: 46, 3: 42, 4: 38, 5: 34}[max(1, min(n, 5))]
    boards = []
    for rec in recs:
        prior, moves = [], []
        for m in rec["moves"]:
            mm = {k: m.get(k) for k in ("action", "valid", "guess", "feedback", "parsed")}
            if not m["valid"]:
                mm["why"] = _why(m, prior)
            else:
                prior.append(m["guess"])
            moves.append(mm)
        boards.append({**{k: rec[k] for k in ("player", "secret", "won", "guesses", "invalid")}, "moves": moves})
    return _MULTI.replace("__TILE__", str(tile)).replace("__DATA__", json.dumps(boards).replace("</", "<\\/"))


def replay_many(recs: list[dict], path: str | Path | None = None, height: int | None = None):
    """Boards side by side, one per model, all moving one guess at a time together."""
    import html as _html
    from IPython.display import HTML
    if not 1 <= len(recs) <= 5:
        raise ValueError("1 to 5 games")
    page = replay_many_html(recs)
    t = {1: 46, 2: 46, 3: 42, 4: 38, 5: 34}[len(recs)]
    height = height or int(78 + 6 * t + 20 + 3 * 0.62 * t + 6 + 34)   # names + board + keyboard + padding
    path = Path(path or Path("replays") / f"compare__{recs[0]['secret']}.html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    print("saved:", path.resolve())
    import warnings
    with warnings.catch_warnings():   # IPython warns about any <iframe> in HTML(); srcdoc is what we want here
        warnings.simplefilter("ignore")
        return HTML(f'<iframe srcdoc="{_html.escape(page)}" style="width:100%;height:{height}px;border:0;'
                    f'border-radius:8px;background:#121213"></iframe>')
