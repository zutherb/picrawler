"""Run piper_tts.train with parts of the generator frozen (FREEZE=enc_p,dp):
keeps the base voice's text encoder and durations, learns only the sound."""
import logging
import os
import runpy

from piper_tts.train.vits import lightning as vl

_configure = vl.VitsModel.configure_optimizers


def configure_optimizers(self):
    for name in filter(None, os.environ.get("FREEZE", "").split(",")):
        n = 0
        for p in getattr(self.model_g, name).parameters():
            p.requires_grad_(False)
            n += p.numel()
        logging.getLogger(__name__).warning("frozen model_g.%s: %d weights", name, n)
    return _configure(self)


vl.VitsModel.configure_optimizers = configure_optimizers
runpy.run_module("piper_tts.train", run_name="__main__", alter_sys=True)
