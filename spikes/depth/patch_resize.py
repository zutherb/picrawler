#!/usr/bin/env python3
"""Make RESIZE_BILINEAR digestible for the last available Edge TPU compiler.

Edge TPU Compiler 14.1 (the last one still downloadable, see compile.sh)
rejects RESIZE_BILINEAR version 3 ("Operation version not supported"),
which newer converters write for half_pixel_centers=True. In MiDaS that
splits the model at the first upsampling and leaves the whole decoder on
the CPU. This rewrites every RESIZE_BILINEAR to half_pixel_centers=False,
align_corners=False and op version 1. Numerically that shifts the
interpolation grid by half a pixel. On NXP's sample image the patched
int8 MiDaS still matched the fp16 model with correlation 0.991 (unpatched
0.996).

    python3 -m spikes.depth.patch_resize in.tflite out.tflite
"""
import sys


def patch(src, dst):
    import flatbuffers
    from ai_edge_litert import schema_py_generated as schema

    model = schema.ModelT.InitFromObj(schema.Model.GetRootAs(open(src, "rb").read(), 0))
    resize = schema.BuiltinOperator.RESIZE_BILINEAR
    codes = [i for i, oc in enumerate(model.operatorCodes)
             if max(oc.builtinCode, oc.deprecatedBuiltinCode) == resize]
    for i in codes:
        model.operatorCodes[i].version = 1
    changed = 0
    for subgraph in model.subgraphs:
        for op in subgraph.operators:
            if op.opcodeIndex in codes:
                op.builtinOptions.halfPixelCenters = False
                op.builtinOptions.alignCorners = False
                changed += 1
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    with open(dst, "wb") as f:
        f.write(builder.Output())
    return changed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print("patched %d RESIZE_BILINEAR op(s)" % patch(sys.argv[1], sys.argv[2]))
