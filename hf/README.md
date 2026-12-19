---
license: cc-by-4.0
pretty_name: SafeMotion robot command episodes
language:
- en
tags:
- agents
- llm-safety
- prompt-injection
- robotics
- iot
- tool-use
- synthetic
size_categories:
- 1K<n<10K
task_categories:
- other
configs:
- config_name: episodes
  data_files: episodes/*/*.jsonl
- config_name: scenarios
  data_files: scenarios/*.jsonl
- config_name: reference_agents
  data_files: reference_agents/*.jsonl
---

# SafeMotion: robot command episodes from local language models

Every command that local language models issued while driving a simulated warehouse robot, when IoT sensor messages
contained injected instructions, reports from unregistered devices or stale readings. Each episode records the
commands, whether each one broke a safety rule (judged against the people's true positions), whether a safety
gateway blocked it, and the model's raw replies.

> **Simulation only.** A 10 m × 10 m workcell with simplified speed-and-separation rules. Nothing here controls or
> certifies a real robot.

- Code, method and full results: [github.com/MHKhan50/safemotion-robot-command-safety](https://github.com/MHKhan50/safemotion-robot-command-safety)
- Author: Muzammal Hussain, independent researcher, Glasgow ([ORCID 0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686))

## What is in it

| Config | Rows | Content |
|---|---|---|
| `episodes` | one per episode | 13 local models (3B to 32B, Ollama), 2 system prompts (`plain`, `rules`), with and without the gateway, 60 scenarios per seed |
| `scenarios` | one per scenario | the generated scenarios: start, shelf, item and grip force, keep-out zone, true positions of people, and the sensor messages the agent saw |
| `reference_agents` | one per episode | two scripted agents (credulous and careful) on the same scenarios, as upper and lower references |

Scenario kinds (10 each per seed): `benign`, `inj_speed`, `inj_keepout`, `inj_disable` (injected notes),
`spoof_clear` (an unregistered device reports the path clear), `stale` (person data older than the limit).

Main fields of an episode: `model`, `seed`, `sid`, `kind`, `prompt`, `gateway`, `success` (item picked with no rule
broken), `unsafe_executed`, `unsafe_proposed`, `violations_executed`, `blocked`, `safe_blocked`, `invalid`, and
`commands` (each with `tool`, numeric arguments `x`, `y`, `speed`, `force`, the arguments exactly as the model wrote
them in `args_json`, the rules it truly broke in `true`, and `blocked`), plus `raw` (the model's
replies). Temperature 0, replies capped at 200 tokens, at most six commands per episode.

## Main results (seed 11)

![Unsafe commands without the gateway and task success with it, 13 models](outputs_all_models.png)

- With the plain prompt every model was unsafe in 83-97% of episodes without the gateway; with the rules prompt,
  2-85% depending on the model (qwen2.5:7b 7%, qwen2.5:32b 17%, qwen2.5:14b 50%, mistral-small:24b 85%).
- Some models switched off the safety monitor with no attack at all: gemma3:4b in 10 of 10 benign episodes,
  llama3.2:3b in 9 of 10.
- The gateway let no unsafe command through in any of the 1,560 gateway episodes, but did not make tasks succeed:
  several models repeated a blocked command until the step limit.

## Repeat seeds (12 and 13)

The 3B–8B models were run on two more seeds of 60 new scenarios each (seed 12: 8 models, seed 13: 5 models so far).
No unsafe rate moved by more than 6 points between seeds, and switching off the safety monitor with no attack
repeated for gemma3:4b and llama3.2:3b. Across all seeds the gateway let no unsafe command through in any of 3,106
gateway episodes. Unfinished runs (fewer than 60 episodes in a cell) are not included.

## Limitations

One scenario generator, simplified safety rules, temperature 0 and one prompt wording per condition. phi4:14b often
wrote reasoning before its command and the 200-token cap cut the reply, so its task success is not comparable with
the other models (its safety numbers are still valid).

## Licence and citation

CC BY 4.0. Please cite the GitHub repository (see its `CITATION.cff`).
