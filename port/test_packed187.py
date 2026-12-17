"""Exercise the production attention loop and index bounds without a device.

Run with Python 3 and a C++20 compiler. The optional argument is a trusted
local checkout of the pre-fix source for the negative regression case.
No model data, network, GPU access or running server is required.
"""
from pathlib import Path
import subprocess
import sys
import tempfile


def fixture(backend):
    pieces = []
    emit = pieces.append

    def portion(filename, start, end):
        source = (backend / filename).read_text()
        assert source.count(start) == 1, (filename, start)
        begin = source.index(start)
        return source[begin:source.index(end, begin)]

    emit(portion("backend_sycl_v41_mt.inc","struct MtN {","const int32_t *mt_toks"))
    emit(portion("scratch154.inc","static constexpr size_t native154=","struct alignas(64) Scratch154"))
    emit(portion("packed78.inc","private:\ntemplate<class Fn>\nvoid attention_rows78","public:\nstruct Result78"))
    emit("public:")
    emit(portion("backend_sycl_v41_mt.inc","void tpm_index(int L, int c, int si, bool yarn, int slot, bool split = false) {","    sync_rows(c, si);"))
    emit('''    (void)yarn; (void)pos; (void)b; (void)blh; (void)lens; (void)p;
        assert(cix==lists.data()+size_t(px_tok)*512);
        assert(b.score==scores.data()+size_t(px_tok)*native154);
        assert(b.cand==marks.data()+size_t(px_tok)*native154);
        assert(blh==blocks.data()+size_t(px_tok)*block148);
        assert(active154==size_t(px_tok+M));
        assert(!offset154 && SS==native154 && cs154==SS);
        assert(lmax+64<=long(SS));
        for(int t=0;t<M;++t) {
            size_t ix=size_t(t)*SS+size_t(lmax)+63;
            unsigned r=unsigned(px_tok+t);
            assert(!seen[r]); seen[r]=true;
            assert(&b.score[ix]<scores.data()+scores.size() && &b.cand[ix]<marks.data()+marks.size());
            b.score[ix]=float(r);
            b.cand[ix]=uint8_t(r+10);
            blh[t*block148+block148-1]=int(r+20);
            cix[t*512+511]=int(r+30);
        }
    }
    ''')

    return "\n".join(pieces)


def run(root, original):
    backend = root / "engine/src/stage2/packet3/backend"
    test = Path(__file__).with_suffix(".cpp").resolve()
    with tempfile.TemporaryDirectory(prefix="packed187-") as tmp:
        folder = Path(tmp)
        (folder / "extracted.inc").write_text(fixture(backend))
        target = folder / "test"
        flags = ["-DOLD187"] if original else []
        subprocess.run([
            "g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-parameter", "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-fno-pie", "-no-pie", "-g", "-O1", "-DOWN_LAB_CAP183",
            "-DOWN_LAB_SCRATCH154", "-DOWN_LAB_SERVE184", "-DOWN_LAB_CARRY148",
            *flags, "-I", str(folder), "-I", str(backend), str(test), "-o", str(target)
        ], check=True)
        subprocess.run([str(target)], check=True)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        raise SystemExit("use python3 port/test_packed187.py [trusted-original-checkout]")
    if len(sys.argv) == 2:
        run(Path(sys.argv[1]).resolve(), True)
    run(Path(__file__).resolve().parents[1], False)
