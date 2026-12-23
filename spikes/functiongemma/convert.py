#!/usr/bin/env python3
"""Convert a FunctionGemma 270M checkpoint to an int8 .litertlm for LiteRT-LM.

Same settings as Google's mobile-actions notebook (litert-torch, dynamic
int8, KV cache 1024, function_gemma metadata with <start_function_response>
as stop token, so LiteRT-LM runs the tool there).

litert-torch imports tensorflow only for the TFLite flatbuffer schema; with
tensorflow installed next to litert-converter both load their own LLVM and
crash ("Option 'info-output-file' registered more than once"). The README
shows the stub package that maps the schema to ai_edge_litert instead.

    .venv-convert/bin/python convert.py --model work/model --out work/litertlm

A model with a pruned vocabulary (prune_vocab.py) is recognized by its
config.json: it gets its own vocabulary size and tokenizer.json. Trained
without the tool declarations, it needs less room:

    ... --model work/de-small9/model --out work/de-small9/litertlm --prefix fg-small --prefill 32 128 --kv 512
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

FULL_VOCAB = 262144
METADATA = r"""start_token: {
    token_ids: {
        ids: [ 2 ]
    }
}
stop_tokens: {
    token_str: "<end_of_turn>"
}
stop_tokens: {
    token_str: "<start_function_response>"
}
llm_model_type: {
    function_gemma: {}
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=os.path.join(HERE, "work", "model"))
    parser.add_argument("--out", default=os.path.join(HERE, "work", "litertlm"))
    parser.add_argument("--prefix", default="picrawler-functiongemma")
    parser.add_argument("--prefill", type=int, nargs="+", default=[32, 512],
                        help="prefill signatures; LiteRT-LM picks the smallest that fits. A short command "
                             "after a cached prefix fits in 32, the whole prompt (~390 tokens) in 512")
    parser.add_argument("--kv", type=int, default=1024)
    args = parser.parse_args()

    from litert_torch.generative.examples.gemma3 import decoder, gemma3
    from litert_torch.generative.layers import kv_cache
    from litert_torch.generative.utilities import converter
    from litert_torch.generative.utilities.export_config import ExportConfig

    os.makedirs(args.out, exist_ok=True)
    metadata_path = os.path.join(args.out, "base_llm_metadata.textproto")
    with open(metadata_path, "w") as f:
        f.write(METADATA)

    with open(os.path.join(args.model, "config.json")) as f:
        vocab = json.load(f)["vocab_size"]
    if vocab < FULL_VOCAB:
        full_config = decoder.get_decoder_config_270m

        def small_config():
            config = full_config()
            config.vocab_size = vocab
            return config
        decoder.get_decoder_config_270m = small_config
        tokenizer = {"hf_tokenizer_model_path": os.path.join(args.model, "tokenizer.json")}
    else:
        tokenizer = {"tokenizer_model_path": os.path.join(args.model, "tokenizer.model")}

    model = gemma3.build_model_270m(args.model)
    export_config = ExportConfig()
    export_config.kvcache_layout = kv_cache.KV_LAYOUT_TRANSPOSED
    export_config.mask_as_input = True
    converter.convert_to_litert(
        model,
        output_path=args.out,
        output_name_prefix=args.prefix,
        prefill_seq_len=args.prefill if len(args.prefill) > 1 else args.prefill[0],
        kv_cache_max_len=args.kv,
        quantize="dynamic_int8",
        export_config=export_config,
        **tokenizer,
        base_llm_metadata_path=metadata_path,
        output_format="litertlm",
    )
    print("written:", [f for f in os.listdir(args.out) if f.endswith(".litertlm")])


if __name__ == "__main__":
    main()
