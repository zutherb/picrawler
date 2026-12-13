"""openwakeword.train imports this (piper-sample-generator, English only)
even when --generate_clips is not given; our clips come from gen_clips.py."""


def generate_samples(*args, **kwargs):
    raise SystemExit("use gen_clips.py, not --generate_clips")
