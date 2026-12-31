# Provisioning the Pi with Ansible

Sets up a Raspberry Pi (Raspberry Pi OS Bookworm) for the PiCrawler:

| Role | What it does |
|---|---|
| `base` | apt packages, enables I2C (reboots if needed), system user `picrawler` in `i2c`/`gpio` |
| `network` | Wi-Fi hotspot fallback: own Wi-Fi `PiCrawler-1` (10.42.0.1) when no known network is in range, back to the known one when the hotspot is idle |
| `pcie` | `config.txt` for the HatDrive! AI: external PCIe (Gen 2), 4K page kernel and MSI overlay for the Coral (reboots if needed); gasket/apex driver from a pinned fork via DKMS, udev rule for group `apex` |
| `storage` | NVMe as data disk: code, venv, models, logs, journal, Mosquitto data, apt cache and swap move there; `/tmp` in RAM. The system stays on the SD card (NVMe boot behind the HatDrive! AI switch: not tried with bootloaders from 2024-10-21 on) |
| `mosquitto` | broker with login only, hashed passwords, ACLs as in `docs/target-architecture.md` |
| `picrawler` | code to `/opt/picrawler/src`, venv, `robot_hat`, configs in `/etc/picrawler`, systemd units + `picrawler.target`, Coral test model, web TLS certificate, polkit rule for the web user |

## One-time setup

The controller needs GNU rsync 3.1 or newer. macOS ships openrsync, which
lacks `--chown`; install the real one with `brew install rsync`.

```bash
cd deploy/ansible
ansible-galaxy collection install -r requirements.yml
cp inventory/hosts.example.yml inventory/hosts.yml        # enter host/IP
cp inventory/group_vars/picrawler/vault.example.yml inventory/group_vars/picrawler/vault.yml
# set long random passwords, e.g.: openssl rand -base64 24
ansible-vault encrypt inventory/group_vars/picrawler/vault.yml
```

`hosts.yml` and `vault.yml` are excluded via `.gitignore`.

## First run with an empty NVMe

The storage role refuses to format without permission. The first time:

```bash
ansible-playbook site.yml --ask-vault-pass -e storage_allow_format=true
```

It only formats a disk with no partition table and no filesystem; a disk
with data but without the `picrawler-data` label is left alone. Existing
directories on the SD card are copied to the NVMe once. Without NVMe there is
nothing to do: `storage_enabled: auto` skips it. `/tmp` in RAM (part of the
storage role) takes effect after the next reboot.

## Other Pis (hardware detection)

The `hardware` role runs first and changes nothing: it reads the board
model, the RAM, the PCIe bus and the NVMe and turns the `auto` features
into true or false, so the same playbook installs on the Pi 5 robot and on
a smaller Pi (for example a Pi 4 as a microphone test box) with fewer
features:

| feature | `auto` means |
|---|---|
| `pcie_enabled` | Raspberry Pi 5 (or CM5): external PCIe on in config.txt |
| `pcie_coral_enabled` | a Coral (PCI vendor 0x1ac1) is on the bus, looked for again after PCIe was switched on; then 4K page kernel and driver |
| `pcie_hailo_enabled` | a Hailo-10H (PCI 1e60:45c4) is on the bus; then its driver, runtime and models instead of the Coral's (`docs/hailo-10h.md`) |
| `storage_enabled` | `storage_device` exists once PCIe is on |
| `picrawler_display_enabled` | something answers at `picrawler_display_address` (0x3C) on I2C bus 1 (checked after the base role switched I2C on) |
| `picrawler_body_enabled`, `picrawler_ultrasonic_enabled`, `picrawler_hat_enabled` | a servo board was found (`picrawler/board.py`: HAT EEPROM first, so the battery may be off) |
| `picrawler_vision_enabled` | `rpicam-hello --list-cameras` lists a camera |
| Gemma 4 E2B | MemTotal >= `picrawler_agent_model_min_mem_mb` (3500 MB; peaks at 1.5 GB) |
| FunctionGemma | MemTotal >= `picrawler_agent_command_models_min_mem_mb` (1500 MB; 0.7 GB each) |

Both language models also need a CPU with the ARMv8 crypto extensions
(`aes` in /proc/cpuinfo): LiteRT-LM's wheel is built with them and dies
with SIGILL on a Pi 4 (BCM2711), so a Pi 4 gets neither.


For the display, the servo board and the camera, `auto` only ever switches
on: once a deploy has set a feature up, it stays on even if the hardware
does not answer during a later one (camera unplugged, battery off). The run
prints a warning, and the service keeps trying until the hardware is back.
A missing Hailo-10H keeps its configuration as well, unless a Coral is there
to take over. If the NVMe of an earlier deploy is missing, the run stops
before it would install everything again on the SD card.

Set a feature to `true` or `false` in the inventory to override it; `false`
is the way to retire hardware that was removed for good. Units of a feature
that is off are stopped and disabled on the next run
(`picrawler_optional_units`). The IMU and the gamepad stay
installed either way: their services wait for the device to appear. The
run prints what it found ("Raspberry Pi 4 Model B Rev 1.4, 1843 MB RAM;
PCIe off, ...") and which models it left out. Without a Coral the vision
service streams but detects nothing (no CPU fallback, by design). Two Pis
must not share a hostname: `picrawler.local` then resolves to both and
Ansible loses the host after a reboot.

## Running

```bash
ansible-playbook site.yml --ask-vault-pass --check --diff   # dry run
ansible-playbook site.yml --ask-vault-pass
```

By default the local checkout is copied with rsync. Alternatively set
`picrawler_source_mode: git` and `picrawler_git_repo`.

## Starting the services

The unit files are installed but only started once
`picrawler_services_start: true` is set. Starting the body initializes the
servos, so test the services by hand first (see `services/README.md`).

```bash
systemctl status 'picrawler-*'
journalctl -u picrawler-body -f
sudo systemctl stop picrawler.target
```

## A Microduck

`ansible-playbook microduck.yml` installs our services on a Microduck; it shares only templates and
the local CA with `site.yml`. See [docs/microduck.md](../../docs/microduck.md).

## Important variables

| Variable | Default | Meaning |
|---|---|---|
| `picrawler_services_start` | `false` | enable and start the units |
| `picrawler_sensors` | `[ultrasonic, gamepad]` | sensor instances `picrawler-sensor@<name>` |
| `picrawler_wander_enabled` | `false` | arbiter demo: walk forward, turn away from obstacles |
| `picrawler_web_users` | admin (hash from vault) | web logins, `python3 -m services.web.hashpw` |
| `picrawler_web_tls` | `true` | HTTPS for the web UI |
| `picrawler_web_listen` | `0.0.0.0:443` | web UI address; ports below 1024 are allowed by `CAP_NET_BIND_SERVICE` in the unit |
| `picrawler_web_redirect_listen` | `0.0.0.0:80` (with TLS) | plain-HTTP listener that only redirects to HTTPS; `""` turns it off |
| `picrawler_tls_ca` | `true` | local CA on the control machine (`credentials/ca/`, back it up) signs the web and MCP certificates; `false`: self-signed |
| `picrawler_mcp_enabled` | `false` | MCP server for Claude Code in the LAN, needs `picrawler_mcp_clients` |
| `picrawler_manual_buttons` | SOUTH stand, EAST sit, NORTH wave | gamepad button → action; names shown on the admin page |
| `picrawler_vision_download_models` | `true` | fetch the Coral test model and COCO labels |
| `picrawler_speech_enabled` | `true` | voice stack: builds whisper.cpp, installs Piper and litert-lm-api, runs whisper/agent/voice and the speech sensor |
| `picrawler_agent_model_url` | `""` | `.litertlm` download URL (Gemma 4 E2B); empty = keyword parser only; left out below `picrawler_agent_model_min_mem_mb` (3500) MB RAM |
| `picrawler_agent_command_models` | `{}` | fine-tuned FunctionGemma per language, `{de: {url, sha256, missions, info, tools_in_prompt}, en: {src, missions}}` (url from Hugging Face, or src copied from `spikes/functiongemma/`); fast command brain tried before Gemma 4 |
| `picrawler_agent_remote_url` | `""` | optional OpenAI-compatible server in the LAN, tried first |
| `vault_anthropic_api_key` | unset | Claude Console API key; turns on the Claude brain (after FunctionGemma, needs internet, billed per token) |
| `picrawler_agent_claude_model` | `claude-opus-5-5` | model of the Claude brain, `picrawler_agent_claude_effort` (`low`) sets its effort |
| `picrawler_claude_code` | `true` | installs Claude Code (`claude`) for the login user; run `claude` once on the Pi to sign in |
| `picrawler_location` | `{auto: true}` | where the robot is, for the agent's weather tool (Open-Meteo, no key): `{auto: true}` looks the city up once from the public IP (ipinfo.io sees the robot's IP), `{latitude, longitude, name}` sets it; `{}`: no weather, nothing sent |
| `picrawler_speech_usb_capture_percent` | `100` | capture volume set on every USB microphone (amixer, stored with alsactl); some ship at 0 dB, too quiet for the VAD |
| `picrawler_speech_microphones` | USB, plus `hat` on a Fusion HAT+ | `[{name, device}]` for the speech sensor; `picrawler_speech_usb_device` / `picrawler_speech_hat_device` are substrings of the ALSA device names (`arecord -l`); a microphone that does not open is left out |
| `picrawler_speech_language` | `de` | language the agent, speech sensor and voice start with; the web UI (Live, agent panel) switches between all `picrawler_languages` at run time and that choice is kept (retained `config/language`) |
| `picrawler_languages` | de, en | per language: Vosk model, its sentence grammar, whisper prompt, Piper voice; every language is installed |
| `picrawler_speech_asr` | `vosk` | recognizer of the speech sensor: `vosk` (Vosk small model of the language with the sentence grammar `services/sensor_speech/vosk_grammar_<lang>.json`, 0.17 s per command) or `whisper` (whisper-server) |
| `picrawler_whisper_model_url` | ggml-base | `ggml-small.bin` for better German, about 3x slower |
| `mosquitto_users` | body, arbiter, sensors, ui | MQTT accounts with role → ACL |
| `mosquitto_listen_address` | `127.0.0.1` | non-local only with `mosquitto_allow_plaintext_remote: true` (no TLS yet) |
| `picrawler_robot_hat_version` | `2.5.x` | pin to a commit SHA for reproducible installs |
| `picrawler_board` | `auto` | servo board: detected at every service start, or `robot_hat` / `fusion_hat`; the deploy switches `dtoverlay=sunfounder-fusionhat` in config.txt for the board it finds (reboot afterwards) |
| `picrawler_fusion_hat_version` | `v1.9.0` | Fusion HAT+ kernel driver (DKMS) and overlay, installed with either board so a swap needs no deploy |
| `base_reboot_allowed` | `true` | automatic reboot after enabling I2C (and, via `pcie_reboot_allowed`, after PCIe changes) |
| `pcie_enabled` | `auto` | external PCIe in config.txt (may reboot); auto: on a Pi 5 |
| `pcie_coral_enabled` | `auto` | 4K page kernel + gasket driver for the Coral; auto: when one is on the PCIe bus; `false` keeps only PCIe for the NVMe |
| `pcie_gasket_version` | fork commit | gasket driver commit, tested with kernel 6.18 |
| `network_hotspot_enabled` | `true` | hotspot fallback; password in `vault_hotspot_psk` (8-63 characters) |
| `network_hotspot_request` | `/run/picrawler/requests/hotspot` | holding the HAT's USR button 2 s creates it: hotspot on now, held again: back to the known networks |
| `network_hotspot_band` / `_channel` | `bg` / `6` | `a` / `36` for 5 GHz (leaves 2.4 GHz to Bluetooth, not every phone supports it) |
| `network_wifi_networks` | `[]` | optional client networks to add (Imager settings are kept) |
| `picrawler_splash_dir` | `/usr/local/lib/picrawler` | boot splash script and picture (on the SD card) |
| `picrawler_display_enabled` | `auto` | OLED status display (auto: when it answers on I2C); `picrawler_display_driver` `ssd1306` (0.96") or `sh1106` (most 1.3"), address `0x3C` |
| `picrawler_display_modes` | `[status, network, voice, temps, off]` | display modes, switched by a short press of `picrawler_display_mode_button` (default: the power button) |
| `picrawler_power_button` | `rst` | with `picrawler_hat_enabled`: hold it `picrawler_power_hold_s` (3 s) to sit down and power off (`picrawler-power`, MQTT password generated in `credentials/` unless `vault_mqtt_password_power` is set) |
| `picrawler_battery_low_v` / `_critical_v` | `7.0` / `6.6` | 2S Li-ion: warn / sit down and refuse motion |
| `storage_enabled` | `auto` | use the NVMe (`storage_device`, default `/dev/nvme0n1`); auto: when it exists, true: fail without it |
| `storage_allow_format` | `false` | allow formatting an empty NVMe (erases it) |
| `storage_swap_mb` | `2048` | swap file on the NVMe; 0 leaves swap alone |

## Notes

- `robot_hat` 2.5.x can only be imported if `smbus2`, `lgpio`, `pyaudio`
  and `pygame` are present, even without using audio. The compiled packages
  come from apt and are passed into the venv via `--system-site-packages`.
- The web UI runs as `picrawler-web` (groups `bluetooth`, `systemd-journal`,
  `video`). A polkit rule lets it restart `picrawler-*` units and power off,
  nothing else.
- The services run as `picrawler`, not as root. Whether `robot_hat`
  (especially `reset_mcu()`) works without root has not been checked on the
  device yet.
- Calibration values are stored per user in `~/.config/.picrawler.config`,
  so for the services under `/var/lib/picrawler/.config/`. Run the
  calibration as that user:
  `sudo systemctl stop picrawler-body`, then
  (`<user>` = `picrawler_user`) `sudo -u <user> -H env PYTHONPATH=/opt/picrawler/src /opt/picrawler/venv/bin/python /opt/picrawler/src/examples/0_calibration.py`,
  then start the body again (it reads the offsets at start)
