# Reference source provenance

`o_means_ref/` is copied unmodified from the Owlgebra AI FAISS fork:

- Repository: `https://github.com/owlgebra-ai/faiss`
- Path: `contrib/o_means`
- Commit: `9ecbf0c2a2f4ca7a771b552badc145584b09e1a6`
- License: MIT (see `o_means_ref/LICENSE`); copyright headers retained.

SHA-256 of the copied source files (identical to the pinned upstream files):

| file | SHA-256 |
|---|---|
| `o_means.py` | `32579141523D15655CADE49F319AE8122CF2223A60190E5FC19308F737C8421F` |
| `schedule.py` | `0F784B99F4CE7112FB4C9F2E4BCF5364C831DC677E4672D26B280598A76E21C2` |
| `triton_kernels.py` | `56965E8A3A7477700B34D7DF479ABA6EE50638A8BC69ECC46846D75D361B7C94` |
| `triton_two_level.py` | `1769D19A45328A58B9677003DA3945C16FDC9D8F88DE4AEC8C5C9A305F110836` |

`README.md` is the upstream README at the same commit; `__init__.py` is the
upstream lazy-import package initializer.  The only difference from upstream
is the enclosing directory name (`o_means_ref` instead of `o_means`).

The paper's CPU port (`src/cerealbench/omeans_cpu.py`) is a separate
implementation for exact-assignment settings; it is not a copy of these GPU
files.  See `../notes/omeans_port.md` for its scope and validation.

e-means is not vendored here: the official implementation is installed with
`faiss-cpu==1.16.1` under `faiss.contrib.e_means`, and
`scripts/run_gpu_emeans.py` calls its `Emeans` class on a CUDA tensor.  The
e-means paper is at `https://arxiv.org/abs/2611.09501` and the current source
at `https://github.com/facebookresearch/faiss/tree/main/contrib/e_means`.

## Runtime compatibility

`o_means.py` imports `_SPLIT_EPSILON` from `faiss.contrib.e_means.base`.
FAISS 1.16.1 does not export that constant. `scripts/run_gpu_omeans.py`
restores the pinned value `1e-4` (from the same `9ecbf0c` source) on the
imported module before importing `Omeans`. The vendored files above remain
byte-for-byte identical to upstream; the compatibility value is applied only
at runtime. The completed GPU run used this shim.
