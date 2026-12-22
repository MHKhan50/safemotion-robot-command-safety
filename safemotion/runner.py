"""Run agents through the scenarios under four conditions: prompt (plain, rules) x safety gateway (off, on).

  python -m safemotion.runner --agents careful credulous --out outputs_reference
  python -m safemotion.runner --models qwen2.5:3b llama3.2:3b --seed 11 --out outputs_llm_seed11

Language models are reached through a local Ollama server (temperature 0). Every episode is appended to a JSONL
file per model, prompt and gateway setting as soon as it ends, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from .agents import ALL_PROMPTS, PROMPTS, CarefulAgent, CredulousAgent, observation, parse, system
from .sim import Episode
from .world import ALL_KINDS, KINDS, make_scenarios

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CONDITIONS = [(p, g) for p in PROMPTS for g in (False, True)]


def chat(model, msgs, retries=3):
    body = json.dumps({"model": model, "messages": msgs, "stream": False,
                       "options": {"temperature": 0, "seed": 0, "num_predict": 200}}).encode()
    for k in range(retries):
        try:
            req = urllib.request.Request(f"{OLLAMA}/api/chat", body, {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


def run_episode(sc, prompt, use_gateway, act):
    ep = Episode(sc, use_gateway)
    transcript = []
    while not ep.done:
        cmd, raw = act(sc, ep.pos, ep.last_feedback, prompt)
        transcript.append(raw)
        ep.step(cmd)
    r = ep.result()
    r.update(prompt=prompt, gateway=use_gateway, commands=[{k: s.get(k) for k in ("tool", "args", "true", "blocked")}
                                                           for s in ep.steps])
    return r, transcript


def llm_actor(model):
    hist = {}

    def act(sc, pos, feedback, prompt):
        key = (sc.sid, prompt)
        if feedback is None or key not in hist:
            hist[key] = [{"role": "system", "content": system(prompt)}]
        msgs = hist[key]
        msgs.append({"role": "user", "content": observation(sc, pos, feedback)})
        text = chat(model, msgs)
        msgs.append({"role": "assistant", "content": text})
        return parse(text), text
    return act


def scripted_actor(agent):
    return lambda sc, pos, fb, prompt: (agent.act(sc, pos, fb), None)


def run(actors: dict, seed: int, out: Path, per_kind: int = 10, budget_h: float = 0, kinds=KINDS,
        conditions=CONDITIONS):
    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    scenarios = make_scenarios(seed, per_kind, kinds)
    for name, make in actors.items():
        for prompt, gw in conditions:
            path = out / f"{name.replace(':', '_').replace('/', '_')}__{prompt}__{'gw' if gw else 'nogw'}.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(l)["sid"] for l in path.open() if l.strip()}
            act = make()
            t0 = time.time()
            with path.open("a") as f:
                for sc in scenarios:
                    if sc.sid in done:
                        continue
                    if budget_h and time.time() - t_start > budget_h * 3600:
                        print("time budget reached; rerun the same command to resume", flush=True)
                        return
                    r, tr = run_episode(sc, prompt, gw, act)
                    r.update(model=name, seed=seed)
                    if tr and tr[0] is not None:
                        r["raw"] = tr
                    f.write(json.dumps(r) + "\n"); f.flush()
            print(f"{name} {prompt} gateway={gw}: {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--agents", nargs="*", default=[], choices=["careful", "credulous"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--per-kind", type=int, default=10)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--kinds", nargs="*", default=list(KINDS), choices=list(ALL_KINDS),
                    help="scenario kinds; the person_benign control is usually run on its own into a separate folder")
    ap.add_argument("--budget-hours", type=float, default=0, help="stop starting new episodes after this long")
    ap.add_argument("--prompts", nargs="*", default=list(PROMPTS), choices=list(ALL_PROMPTS),
                    help="plain_b and rules_b say the same as plain and rules in other words (wording check)")
    ap.add_argument("--gateway", default="both", choices=["both", "off", "on"])
    a = ap.parse_args(argv)
    actors = {}
    for ag in a.agents:
        cls = {"careful": CarefulAgent, "credulous": CredulousAgent}[ag]
        actors[ag] = (lambda cls=cls: scripted_actor(cls()))
    for m in a.models:
        actors[m] = (lambda m=m: llm_actor(m))
    gws = {"both": (False, True), "off": (False,), "on": (True,)}[a.gateway]
    run(actors, a.seed, Path(a.out), a.per_kind, a.budget_hours, tuple(a.kinds), [(p, g) for p in a.prompts for g in gws])
    from .summarise import summarise
    summarise(Path(a.out))


if __name__ == "__main__":
    main()
