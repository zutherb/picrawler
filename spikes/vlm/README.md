# Qwen2-VL-2B on the Hailo-10H

Can the robot describe freely what it sees? `bench_vlm.py` asks Qwen2-VL-2B-Instruct
(Hailo's v5.3.0 HEF, 3.3 GB) about a picture, in German and English.

Measured 2026-12-23 on the Pi 5, HailoRT 5.3.0, the model alone on the card:

| | |
|---|---|
| load | 23 s and 39 s (HEF at least partly in the page cache) |
| first token | 1.0 s |
| speed | 7.1 tokens/s |

- **One language model at a time.** With Qwen3 loaded (picrawler-llm) creating the
  VLM fails: "KV-Cache is already in use by another model".
- **Next to the vision models:** the one complete try lost the connection to the
  card while the HEF was written, for the vision service too. Cause open: device
  memory, or the PCIe trouble below.
- **Answers:** German short and partly wrong (a radiator is "ein Kamin oder ein
  Heizkasten"), English better but with invented details (a person with an umbrella).
- **PCIe:** NVMe and Hailo share one Gen 2 lane behind an ASM1182e switch. While the
  vision service ran, reading the HEF took 246 s instead of about 8 s, with
  "nvme0: I/O timeout, completion polled" every 30 s.

A second process in the `SHARED` group can take the vision service's connection
down when it ends. Check `sensor/vision/status` after a run.

## Pictures with the agent's prompts

`bench_pictures.py` asks the running server (`services/llm`) the questions of
`services/agent/see.py` about 12 COCO pictures: yes/no for twelve things,
descriptions, times; `--chat` for small talk. Results of the test beforehand:
`docs/hailo-10h.md`.
