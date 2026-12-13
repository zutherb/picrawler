#!/bin/sh
# Fine-tune a Piper medium voice on one speaker, in the piper-train:rocm image
# (Dockerfile) on an AMD GPU. Layout under ~/voiceclone: base/<ckpt>,
# data/<set>/{metadata.csv,wavs/}, home/train_frozen.py; output in out/<run>.
#   FREEZE=enc_p,dp DATA=de2 ./train_voice.sh de3 de_thorsten_medium.ckpt de 300
# FREEZE keeps the base voice's text encoder and duration predictor (see
# README.md: without it the voice turns into babble after one epoch).
LANG_DIR=$1; BASE=$2; ESPEAK=$3; EPOCHS=${4:-2000}
G="--group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3)"
mkdir -p out/$LANG_DIR cache/$LANG_DIR home
exec docker run -d --name piper-$LANG_DIR -e FREEZE=$FREEZE --device /dev/kfd --device /dev/dri $G --shm-size 8g \
  --user $(id -u):$(id -g) -e HOME=/vc/home -v $HOME/voiceclone:/vc piper-train:rocm \
  python3 /vc/home/train_frozen.py fit --data.voice_name ${VOICE:-voice}_$LANG_DIR \
  --data.csv_path /vc/data/${DATA:-$LANG_DIR}/metadata.csv --data.audio_dir /vc/data/${DATA:-$LANG_DIR}/wavs \
  --model.sample_rate 22050 --data.espeak_voice $ESPEAK --data.cache_dir /vc/cache/$LANG_DIR \
  --data.config_path /vc/out/$LANG_DIR/config.json --data.batch_size 32 \
  --model.warmstart_ckpt /vc/base/$BASE --trainer.max_epochs $EPOCHS \
  --trainer.accelerator gpu --trainer.devices 1 --trainer.default_root_dir /vc/out/$LANG_DIR
