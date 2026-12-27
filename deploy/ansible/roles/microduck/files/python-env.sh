#!/bin/sh
# Python, mosquitto and the libraries of our services for a Microduck: its OS
# has neither Python nor a package manager. Run by Ansible's script module,
# which needs no Python on the robot; everything lands below <dir>.
#
#   python-env.sh <dir>        prints "installed" or "unchanged"
#
# Every download is pinned by its SHA-256, nothing is resolved on the robot.
# New versions: resolve on any computer and replace the list below,
#   micromamba create --dry-run --json --platform linux-aarch64 -c conda-forge --override-channels \
#     python=3.13 mosquitto numpy aiohttp paho-mqtt cryptography requests tqdm srt
# (one "url#sha256:..." line per entry of actions.LINK).
set -eu
umask 022
DIR=$1
MICROMAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-aarch64
MICROMAMBA_SHA256=5f052d6b83c48b49cadd4a1819600835e8d9d33052879a9b68c9880de90e4b07
NEED_MB=700
# not on conda-forge; requests, tqdm and srt are what it imports
VOSK_URL=https://files.pythonhosted.org/packages/a4/23/3130a69fa0bf4f5566a52e415c18cd854bf561547bb6505666a6eb1bb625/vosk-0.3.45-py3-none-manylinux2014_aarch64.whl
VOSK_SHA256=54efb47dd890e544e9e20f0316413acec7f8680d04ec095c6140ab4e70262704

fail() { echo "python-env: $*" >&2; exit 1; }

[ "$(uname -m)" = aarch64 ] || fail "not an aarch64 system"
parent=$(dirname "$DIR")
[ -d "$parent" ] || fail "$parent does not exist, is this a Microduck?"
mkdir -p "$DIR"
lock=$DIR/python.lock.new
cat > "$lock" <<'LOCK'
@EXPLICIT
https://conda.anaconda.org/conda-forge/noarch/ca-certificates-2026.11.20-hbd8a1cb_0.conda#sha256:8c104262bf331b14478e36c6cedd63b558d4b7ff96f218742a91878353edeed1
https://conda.anaconda.org/conda-forge/noarch/python_abi-3.13-9_cp313.conda#sha256:9dc0cb6a20ebc7e9bcd8c6868f2bec083c114b0ba20b7118405c036533d5c522
https://conda.anaconda.org/conda-forge/noarch/tzdata-2026e-h5d301ff_0.conda#sha256:2b7ca858879f183ce2dcc65b300f48a0133d5430550f35b23d80d405a0788dbf
https://conda.anaconda.org/conda-forge/linux-aarch64/libzlib-1.3.2-hef77f89_4.conda#sha256:faeb5886b73b781af423464b431bdcf30aa2c59cda04f9861a7c404b5d1769bf
https://conda.anaconda.org/conda-forge/linux-aarch64/libgomp-16.2.0-h8acb6b2_10.conda#sha256:c10c513e44fd295b05f2f5528aa2b9beb564ecf377823f8cbde475e30447f590
https://conda.anaconda.org/conda-forge/linux-aarch64/zstd-1.5.7-h9d15635_7.conda#sha256:427fd14bcb3b8659796fecc682716617409350fb5a98e5b7b47558a10d1a2fc7
https://conda.anaconda.org/conda-forge/linux-aarch64/_openmp_mutex-4.5-20_gnu.conda#sha256:a2527b1d81792a0ccd2c05850960df119c2b6d8f5fdec97f2db7d25dc23b1068
https://conda.anaconda.org/conda-forge/linux-aarch64/libgcc-16.2.0-h205dda4_10.conda#sha256:38a4745c743e4bb6b3bf2aaa8f9945674326389199f51c15d1ee870ea9efc1a3
https://conda.anaconda.org/conda-forge/linux-aarch64/libgfortran5-16.2.0-hc864f27_10.conda#sha256:27317b820721186eb7909c0bce3ad9c4af01579a5bde683709201cfed9d0eabe
https://conda.anaconda.org/conda-forge/linux-aarch64/bzip2-1.0.8-h4777abc_10.conda#sha256:24eacc8a20fd7c4616566178562bef7f9344eb4a8700cfc3180fa75a6ff9d39f
https://conda.anaconda.org/conda-forge/linux-aarch64/libuuid-2.42.4-hd6fdeab_1.conda#sha256:66d4d6201d52b4e3679dcfcc73658902a1cfb1a096f9d72a7b2d93d78e13948a
https://conda.anaconda.org/conda-forge/linux-aarch64/libffi-3.7.0-hdaad0be_1.conda#sha256:b1879d78b622c5f4817fd6d77fe7ae3ab7b501542e3c2f4ac77198c54c62c189
https://conda.anaconda.org/conda-forge/linux-aarch64/libsqlite-3.55.0-hd26f1b6_100.conda#sha256:d885468db8b35c5961bcf348faf873c340ecaaddce49e14d0b8f2adc38d9d953
https://conda.anaconda.org/conda-forge/linux-aarch64/libmpdec-4.0.0-he30d5cf_2.conda#sha256:5d6621a2229777824386164b40c67ff804fe98dd4165354cf73ee73e282a2adf
https://conda.anaconda.org/conda-forge/linux-aarch64/liblzma-5.8.5-h5bc82ec_0.conda#sha256:f7514ec0062c4515e503084d4bfdc9ce0e4d53ba12b2e4321ee7e700f70d4dcb
https://conda.anaconda.org/conda-forge/linux-aarch64/ncurses-6.6-h2b6f883_1.conda#sha256:d69a04914139627f0a6bfd19412d6c7f1e37edc896af84a6011e07e8bc1e69fa
https://conda.anaconda.org/conda-forge/linux-aarch64/tk-8.6.13-noxft_hf03c496_4.conda#sha256:a1aa0d0f0b3d539644ff992e6dd0facf950c79df58fc37590ce5be84ff5e3f22
https://conda.anaconda.org/conda-forge/linux-aarch64/openssl-3.6.5-he6ad1d5_0.conda#sha256:238136f1df197ecd89bafd728a34d0642176f3170423d13d8276746d675a9485
https://conda.anaconda.org/conda-forge/linux-aarch64/libstdcxx-16.2.0-hef695bb_10.conda#sha256:de463baacd0049a0f18818cddd40d3cedf5c2f979289284c5d67a87e7b3abbde
https://conda.anaconda.org/conda-forge/linux-aarch64/libexpat-2.11.0-h4154aff_0.conda#sha256:7366ffd7532a5b4698267a0b7f1aee3204aa0755d2dd2b0e6109e7e2958c9c57
https://conda.anaconda.org/conda-forge/linux-aarch64/libpython-3.13.18-h150030a_101_cp313.conda#sha256:332e623fe8ed806703e92afa3e682caed24727e53dd7c1dc7102edf6c5b9c4f7
https://conda.anaconda.org/conda-forge/linux-aarch64/libgfortran-16.2.0-he9431aa_10.conda#sha256:d9cbd9220872f4d853876220345f72834fdd3c676771c1731e4534c598fa12af
https://conda.anaconda.org/conda-forge/linux-aarch64/readline-8.3-hc79d7d1_2.conda#sha256:0799c1e47d1a2a6e1815f555251eb39c4ca8f570ef2597bec7dd3b708f2eddeb
https://conda.anaconda.org/conda-forge/linux-aarch64/mosquitto-2.0.20-h8fb0607_0.conda#sha256:fffea58398b1eec69e2889aac24ed528e798cc2145eb7ae018f22d602cd287c8
https://conda.anaconda.org/conda-forge/linux-aarch64/libopenblas-0.3.34-pthreads_h4148b7d_2.conda#sha256:afa7b72bf42a8f02298f2688c07413a93614897fbf5c0f55c9326f61da02ad9a
https://conda.anaconda.org/conda-forge/linux-aarch64/python-3.13.18-hd0fdf85_101_cp313.conda#sha256:e9097b3bf48ccbd3462448ec4152a976bbf1cef1feab048c6f2a17e42284b237
https://conda.anaconda.org/conda-forge/linux-aarch64/libblas-3.11.0-12_haddc8a3_openblas.conda#sha256:f31b1191a08776fb8980730dbafbda04f8232b0bb0d7900dd88f27a3348828c3
https://conda.anaconda.org/conda-forge/linux-aarch64/propcache-0.5.4-py313h024482b_3.conda#sha256:c6d6e9047bc26da0ede59a3267974319022d99b2bd5dbd886d08761ea5dad47b
https://conda.anaconda.org/conda-forge/linux-aarch64/multidict-7.3.0-py313h17f3291_0.conda#sha256:80a6bc81858a89b84791faada91c542a6f99483aa18d81961bcc0fb620da4c1c
https://conda.anaconda.org/conda-forge/linux-aarch64/frozenlist-1.8.0-py313h7da989e_1.conda#sha256:66f01977ebc00b33c8966669c32ba77de88f0e5db494cb12bb1823a7184ac23f
https://conda.anaconda.org/conda-forge/linux-aarch64/libcblas-3.11.0-12_hd72aa62_openblas.conda#sha256:994f82e3a44496c8b8a2fcb48e33a6e0097e3edf4c394347b2df50caaac95d92
https://conda.anaconda.org/conda-forge/linux-aarch64/liblapack-3.11.0-12_h88aeb00_openblas.conda#sha256:26e4c57b1aa5023f4b48f43f817c18e206cecf20dc319c06ff2c4e1bd99c13c2
https://conda.anaconda.org/conda-forge/linux-aarch64/numpy-2.5.5-py313h6bbad23_1.conda#sha256:ece2482c34be672b73acf06232367e9ba735c6a3bdb7813d7b24b84a54c0272d
https://conda.anaconda.org/conda-forge/noarch/pycparser-3.12-pyh5ded981_1.conda#sha256:eefb1b2140c1a6c33a85186f954e857e1a824365deeda4e11db9b99c1b5950aa
https://conda.anaconda.org/conda-forge/noarch/idna-3.22-pyh5ded981_0.conda#sha256:5c3461e06b967cc5c10d44fd8808923e5e69bf8ba4e4c81d8a89035a60a0db05
https://conda.anaconda.org/conda-forge/noarch/cpython-3.13.18-py313hd8ed1ab_101.conda#sha256:db80c825c9ba1d2939767c5eda28cb289c31920c733cb5c2333f9f42a670ef68
https://conda.anaconda.org/conda-forge/noarch/aiohappyeyeballs-2.7.1-pyhd8ed1ab_0.conda#sha256:5ef589e5fd3736439781a9d48e68ce1e723b7081a471c02169908198eba4f448
https://conda.anaconda.org/conda-forge/noarch/attrs-26.1.0-pyhcf101f3_0.conda#sha256:1b6124230bb4e571b1b9401537ecff575b7b109cc3a21ee019f65e083b8399ab
https://conda.anaconda.org/conda-forge/noarch/typing_extensions-4.16.0-pyhcf101f3_0.conda#sha256:2d888f90af0686044882c74193ec80a90ec1943145d94a7b1b048958acda1848
https://conda.anaconda.org/conda-forge/noarch/pip-26.3.1-pyh145f28c_0.conda#sha256:6af74714374c2e31cbcf04343fd131e8dcef517a3c0a68fb3592020633234b8b
https://conda.anaconda.org/conda-forge/noarch/paho-mqtt-2.2.0-pyh5ded981_0.conda#sha256:4d8e02dd0c60531883fa1b41b412880ea3e673b7ed5a75e64cbb19d5ba83fb60
https://conda.anaconda.org/conda-forge/noarch/python-gil-3.13.18-h4df99d1_101.conda#sha256:ccc2df348afe4c8019e53c171933b34b225784d1c3cfcd0643bc300225040c55
https://conda.anaconda.org/conda-forge/noarch/aiosignal-1.4.0-pyhd8ed1ab_0.conda#sha256:8dc149a6828d19bf104ea96382a9d04dae185d4a03cc6beb1bc7b84c428e3ca2
https://conda.anaconda.org/conda-forge/noarch/_python_abi3_support-1.0-hd8ed1ab_3.conda#sha256:2a7204314663eeda5dec482a956f0e2eaf289bd5b9953eaaaad0e81aa64638f2
https://conda.anaconda.org/conda-forge/linux-aarch64/cffi-2.1.1-py313h17ab224_4.conda#sha256:2697281db625c6574f0703b17d12fdc26bc90515a3a2e9a7dc16bb56a086a004
https://conda.anaconda.org/conda-forge/linux-aarch64/yarl-1.25.1-py313h024482b_1.conda#sha256:d7202d77798241b86078c277e9dee719b2d811c489e70cb4ab0e20c59ecd2084
https://conda.anaconda.org/conda-forge/linux-aarch64/cryptography-51.0.1-py311h40f29f8_0.conda#sha256:d7ab0d3af8119fba7aa94abc6f1ca4123559bee2dc4e1a655ecd4a781895b2b8
https://conda.anaconda.org/conda-forge/linux-aarch64/aiohttp-3.14.5-py313hd50f550_1.conda#sha256:aa02bf22384d1a99d4bd4da03e233e8cd9ce0dc289fac634b26ebfb062d9df53
https://conda.anaconda.org/conda-forge/noarch/charset-normalizer-3.5.1-pyhd8ed1ab_0.conda#sha256:cb60ef3e0631c8bacb4f7057196dee4496091a22baa3bb4b9bccb12c7e1c921b
https://conda.anaconda.org/conda-forge/noarch/certifi-2026.11.20-pyhd8ed1ab_0.conda#sha256:60d65913b729133a61c3dd0497155703d7549ee0032e845757629f7c364d28fd
https://conda.anaconda.org/conda-forge/noarch/urllib3-2.8.1-pyh5ded981_0.conda#sha256:1bafaa90ef96a9864efec4c4b6ff88c03f2215c62788f58e8aa7cf3ea8732d54
https://conda.anaconda.org/conda-forge/noarch/requests-2.34.2-pyhcf101f3_0.conda#sha256:1715246b19c9f85ee022933b4845f2fc14ac9184981b7b7d9b728bec8e9588da
https://conda.anaconda.org/conda-forge/noarch/tqdm-4.70.2-pyhfa0c392_0.conda#sha256:75ab595e0ba0f7061b2cfc75d95b2aa2f688373e076ed14c795ee83d6ef73c9e
https://conda.anaconda.org/conda-forge/noarch/srt-3.5.3-pyhd8ed1ab_1.conda#sha256:c6030263ffc6de8f02b3c70bd77368b779f8306e783ed665c048903f491ae358
LOCK

version=$({ cat "$lock"; echo $VOSK_SHA256; } | sha256sum | cut -c1-12)
env=$DIR/env-$version
if [ -x "$env/bin/python3" ] && [ "$(readlink "$DIR/env" 2>/dev/null)" = "env-$version" ]; then
    rm -f "$lock"
    echo unchanged
    exit 0
fi

free_mb=$(df -Pm "$DIR" | awk 'NR == 2 {print $4}')
[ "$free_mb" -ge "$NEED_MB" ] || fail "$free_mb MB free below $DIR, $NEED_MB needed"

work=$DIR/python.work
rm -rf "$work"
mkdir "$work"
trap 'rm -rf "$work" "$lock"' EXIT
curl -fsSL --retry 3 -o "$work/micromamba" "$MICROMAMBA_URL"
echo "$MICROMAMBA_SHA256  $work/micromamba" | sha256sum -c - > /dev/null || fail "micromamba: wrong checksum"
chmod 755 "$work/micromamba"
# caches and temporary files below $work, not in the RAM-backed /tmp or /root;
# the environment at its final path (it cannot be moved), in use only once it is linked
rm -rf "$env"
HOME=$work TMPDIR=$work "$work/micromamba" create -y -q --no-rc -r "$work/root" -p "$env" --file "$lock" >&2
echo "vosk @ $VOSK_URL --hash=sha256:$VOSK_SHA256" > "$work/vosk.txt"
HOME=$work TMPDIR=$work "$env/bin/python3" -m pip install -q --no-deps --no-cache-dir --require-hashes --root-user-action=ignore -r "$work/vosk.txt" >&2
"$env/bin/python3" -c 'import aiohttp, cryptography, numpy, paho.mqtt.client, vosk' || fail "the new environment does not work"
ln -sfn "env-$version" "$DIR/env"
for old in "$DIR"/env-*; do
    [ "$old" = "$env" ] || rm -rf "$old"
done
echo installed
