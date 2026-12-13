# openWakeWord training on the Strix: Piper (German voices) for the clips,
# ROCm PyTorch for features and training. Base: the voice clone's image
# (spikes/voiceclone/Dockerfile), which already has piper1-gpl and torch.
FROM piper-train:rocm
# --no-deps: openwakeword wants tflite-runtime, which has no wheel for this Python; we use ONNX
RUN python3 -m pip install --no-cache-dir --no-deps openwakeword==0.6.0 && \
    python3 -m pip install --no-cache-dir scikit-learn requests torchinfo torchmetrics speechbrain \
      audiomentations torch-audiomentations acoustics mutagen pronouncing pyarrow soundfile onnx onnxscript vosk
# acoustics 0.2.6 imports scipy.special.sph_harm, removed in SciPy 1.17; openwakeword never calls it
RUN f=$(python3 -c "import importlib.util as u; print(u.find_spec('acoustics').submodule_search_locations[0])")/directivity.py && \
    sed -i 's/^from scipy.special import sph_harm.*/from scipy.special import sph_harm_y as sph_harm/' $f
# torch/torchaudio 2.10 shims (see torchaudio_sf.py): soundfile loading, classic ONNX export
COPY torchaudio_sf.py /opt/venv/lib/python3.12/site-packages/
RUN echo "import torchaudio_sf" > /opt/venv/lib/python3.12/site-packages/torchaudio_sf.pth && \
    python3 -c "import torchaudio; assert torchaudio.load.__module__ == 'torchaudio_sf'" && \
    python3 -c "import torch; m = torch.nn.Linear(16 * 96, 1); torch.onnx.export(m, torch.rand(1, 16 * 96), '/tmp/t.onnx', opset_version=13); import onnx; onnx.checker.check_model('/tmp/t.onnx')"
# Vosk checks that the multi-speaker voice's "Roboter" clips really say it (gen_clips.py)
RUN mkdir -p /opt/vosk && cd /opt/vosk && \
    python3 -c "import urllib.request as u; u.urlretrieve('https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip', 'm.zip')" && \
    python3 -m zipfile -e m.zip . && rm m.zip
ENTRYPOINT []
# melspectrogram + embedding models (the pip package has no resources)
RUN python3 -c "import openwakeword.utils as u; u.download_models(model_names=['hey_jarvis_v0.1'])" && python3 -c "import openwakeword.train"
