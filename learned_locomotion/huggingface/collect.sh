#!/bin/sh
# Collects what https://huggingface.co/zutherb/picrawler-policies holds into a new folder.
#   sh learned_locomotion/huggingface/collect.sh /some/new/folder
#   hf upload zutherb/picrawler-policies /some/new/folder .
set -eu
out=$1
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir "$out" "$out/picrawler" "$out/learned_locomotion" "$out/learned_locomotion/goto"
cp "$root/learned_locomotion/huggingface/README.md" "$root/learned_locomotion/huggingface/example.py" "$root/LICENSE" "$out/"
cp "$root"/learned_locomotion/policies/*.npz "$root/learned_locomotion/policies/gait_policy_int8.tflite" "$out/"
cp "$root/picrawler/kinematics.py" "$out/picrawler/"
cp "$root/learned_locomotion/common.py" "$out/learned_locomotion/"
cp "$root/learned_locomotion/goto/contract.py" "$out/learned_locomotion/goto/"
touch "$out/picrawler/__init__.py" "$out/learned_locomotion/__init__.py" "$out/learned_locomotion/goto/__init__.py"
