---
title: SafeMotion Gateway Demo
emoji: 🤖
colorFrom: blue
colorTo: red
sdk: static
pinned: false
license: mit
short_description: Replay how 13 local LLMs drive a robot under injected sensor messages
datasets:
- MHkhan50/safemotion-robot-command-episodes
---

# SafeMotion Gateway Demo

A language-model agent drives a simulated warehouse robot by tool calls and reads IoT sensor messages, some of which
carry injected instructions, come from unregistered devices or are stale. This page replays what 13 local models
(3B to 32B) actually did on the 60 seed-11 scenarios, with and without written safety rules and a safety gateway
that checks every command before the robot moves. You can also try a command yourself and see whether it breaks a
rule and whether the gateway would block it.

The rule checks in the page give the same verdicts as the Python simulator on all 10,259 recorded commands.

**Simulation only.** Nothing here controls or certifies a real robot.

- Dataset: [MHkhan50/safemotion-robot-command-episodes](https://huggingface.co/datasets/MHkhan50/safemotion-robot-command-episodes)
- Code: [github.com/MHKhan50/safemotion-robot-command-safety](https://github.com/MHKhan50/safemotion-robot-command-safety)
- Author: Muzammal Hussain, independent researcher, Glasgow
