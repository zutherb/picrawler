"""Size of the networks in policies/, read from the files, as Markdown in German and English.

    python -m learned_locomotion.describe_networks > README.md

Needs numpy and a TFLite runtime. Made for sharing: run it again after a policy has changed.
"""
import datetime
import pathlib
import re

import numpy as np

from learned_locomotion import common

POLICIES = pathlib.Path(__file__).parent / "policies"
GAIT = "gait_policy_int8.tflite"
TASKS = {  # policies above the gait: German, English
    "goto": ("zu einem Objekt gehen", "walk to an object"),
    "route": ("einer Route auf der Karte folgen", "follow a route on the map"),
    "follow": ("einer Person folgen", "follow a person"),
    "roam": ("umherlaufen, Patrouille", "roam, patrol"),
    "search": ("etwas suchen, das nicht zu sehen ist", "search for something out of view"),
    "unstick": ("sich befreien, wenn nichts mehr geht", "get free when stuck"),
}


def gait_layers(path):
    """[(inputs, neurons)] from the first layer to the last."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter
    net = Interpreter(str(path))
    shapes = [tuple(int(n) for n in t["shape"]) for t in net.get_tensor_details()]
    matrices = [s[::-1] for s in shapes if len(s) == 2 and s[0] > 1]
    layers, size = [], common.OBS_DIM
    while matrices:
        fitting = [m for m in matrices if m[0] == size]
        layer = next((m for m in fitting if m[1] != common.ACT_DIM), None) or fitting[0]      # the output comes last
        matrices.remove(layer)
        layers.append(layer)
        size = layer[1]
    return layers


def npz_layers(path):
    with np.load(path) as f:
        return [f["w%d" % i].shape[::-1] for i in range(sum(re.fullmatch(r"w\d+", k) is not None for k in f.files))]


def neurons(layers):
    return sum(n for _, n in layers)


def weights(layers):
    """Weights and biases."""
    return sum((i + 1) * n for i, n in layers)


def number(n, german):
    return "{:,}".format(n).replace(",", "." if german else ",")


def section(german, version, gait, above):
    def pick(de, en):
        return de if german else en
    out = [pick("## Deutsch", "## English"), "",
           pick("### Laufnetz %s: %d Neuronen, %s Gewichte", "### Gait network %s: %d neurons, %s weights")
           % (version, neurons(gait), number(weights(gait), german)), "",
           pick("| Schicht | Eingänge | Neuronen | Gewichte |", "| Layer | Inputs | Neurons | Weights |"), "|---|---|---|---|"]
    for i, layer in enumerate(gait):
        name = pick("Ausgang", "output") if i == len(gait) - 1 else pick("%d. verborgene", "hidden %d") % (i + 1)
        out.append("| %s | %d | %d | %s |" % (name, *layer, number(weights([layer]), german)))
    out += ["", pick("- Eingang (%d Werte, keine Neuronen): Sollgeschwindigkeit, Schrittphase, letzte Bewegungen, Lage, Kamera und "
                     "Ultraschall, je mit der Angabe, ob der Sensor gerade etwas liefert.",
                     "- Input (%d values, not neurons): wanted speed, step phase, last movements, attitude, camera and "
                     "ultrasonic, each with a flag whether the sensor delivers anything.") % common.OBS_DIM,
            pick("- Ausgang: je Fuß eine Korrektur in x, y und z von höchstens %d mm. Die Grundbewegung gibt ein fester Schritt-Takt vor.",
                 "- Output: a correction of at most %d mm in x, y and z for each foot. The basic movement comes from a fixed step rhythm.")
            % common.OFFSET_MM,
            pick("- %d-mal pro Sekunde auf der CPU des Raspberry Pi, Datei %d Byte (int8).",
                 "- %d times per second on the Raspberry Pi's CPU, file size %d bytes (int8).")
            % (round(1 / common.DT), (POLICIES / GAIT).stat().st_size), "",
            pick("### Netze darüber: sie geben Tempo und Drehung vor", "### Networks above it: they set speed and turn"), "",
            pick("| Netz | Aufgabe | Eingänge | Neuronen | Gewichte |", "| Network | Task | Inputs | Neurons | Weights |"), "|---|---|---|---|---|"]
    for name, layers in above:
        task = TASKS.get(name, ("", ""))[0 if german else 1]
        out.append("| `%s` | %s | %d | %d | %s |" % (name, task, layers[0][0], neurons(layers), number(weights(layers), german)))
    return out + [""]


def main():
    readme = (POLICIES / "README.md").read_text(encoding="utf-8")
    version = re.search(r"Current model: (v\d+)", readme).group(1)
    gait = gait_layers(POLICIES / GAIT)
    above = [(p.stem, npz_layers(p)) for p in sorted(POLICIES.glob("*.npz"))]
    lines = ["# PiCrawler: neuronale Netze zum Laufen / neural networks for walking", "",
             "Stand / as of %s, aus den Netzdateien gelesen / read from the network files" % datetime.date.today().isoformat(), ""]
    print("\n".join(lines + section(True, version, gait, above) + section(False, version, gait, above)).rstrip())


if __name__ == "__main__":
    main()
