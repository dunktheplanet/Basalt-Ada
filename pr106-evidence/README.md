# Evidence for Basalt-Ada PR #106

| Run | Baseline | Candidate |
| --- | --- | --- |
| Qwen3.8-27B, `tools/ppl_gate.py` | `349ca9f7990b6145b10be898173f840011cf226d` | `a71b28e065e0a98963f2579f86028de96b64dafe` (local commit): the baseline plus #104 and this PR's code |
| Muse Glimmer 1.5, quality suite | `349ca9f7990b6145b10be898173f840011cf226d` | `ce7fd728c`: this PR's code commit, without #104. The PR head `62200718e` adds only documentation |

`git diff a71b28e06 62200718e` touches only #104's three files and `docs/precision/museglimmer.md`, so the prompt code is the same in both candidates.

## Files

- `scorers/basalt_score.diff`, `scorers/score.diff`: changes against `tools/quality_suite` at the baseline. Used for Muse Glimmer only; `ppl_gate.py` was unmodified.
- `qwen38-27b/rows_base.tsv.gz`, `rows_cand.tsv.gz`: the raw `rows.tsv` of each run (100 chunks, 255 rows each). `python3 tools/ppl_gate.py --diff A B` reads them after `gunzip`.
- `qwen38-27b/per_chunk.tsv`: both runs paired by chunk.
- `muse-glimmer/per_conversation.tsv`: both runs paired by conversation (417 conversations, 322,164 assistant rows).

`*_diff` is candidate minus baseline. For `kld` and `nll`, positive is worse; for `top1`, negative is worse.

## Commands

    python3 tools/ppl_gate.py --model Qwen3.8-27B-QUASAR-NVFP4.basalt --architecture other --engine-bin BIN \
      --base qwen38-27b-bf16-base.kld --out OUT --chunks 100 --gpu 0 --kv int8

    basalt_score.py --pack Muse-Glimmer-1.5-30B-NVFP4.basalt --ref ref_glimmer15_bf16.safetensors --out OUT \
      --engine WRAPPER --gpu 0 --max-context 32768
    score.py ref_glimmer15_bf16.safetensors --basalt BASE/conv_*.txt --basalt2 CAND/conv_*.txt

`WRAPPER` runs the engine with `--kv int8 --spec 0`. Conversation 416, the last one, was scored in a separate run with `ONLY_CONV=416` for both builds.

## Rounding test (`qwen38-27b/rounding-test`)

Checks how far the 27B scores move when only the rounding of the fp16 path changes. `reverse.diff` and `stride.diff` apply to `349ca9f79` and change the order in which the fp16 kernel sums its 64-wide K blocks: last to first, and even blocks then odd ones. The exact sum is the same; the rounding isn't. Same `ppl_gate.py` command as above, one run per build.

- `rows_rev.tsv.gz`, `rows_stride.tsv.gz`: the raw `rows.tsv` of each run.
- `per_chunk_kld.tsv`: mean KLD per chunk for the baseline, int8 and both reordered builds.
- An unchanged repeat of the baseline, and a build with #104 only (`f87b2d01a`), both gave a `rows.tsv` byte-identical to `rows_base.tsv.gz`, so they aren't included separately.

## Chunk 2 (`qwen38-27b/chunk2-lab`)

Tests whether the large change on chunk 2 is specific to int8. Claude wrote the engine changes and the scripts, and ran the tests.

- `engine.diff` applies to the PR head `3d3c01c70`. Test only: it puts the fp16 kernel and the int8 kernel in one engine, with the K blocks summed in the order a seed gives, plus the int8 kernel's group sums accumulated in fp64. Seed 0 is the shipped order. Build with `-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen35`.
- `lab.py` runs the chunks in a `.jobs` file (tag, chunk, mode, seed, first and last kernel launch it applies to; mode 0 fp16, 1 int8, 2 fp64). `python3 lab.py OUT.tsv FILE.jobs --t 16 --engine BIN --model Qwen3.8-27B-QUASAR-NVFP4.basalt --base qwen38-27b-bf16-base.kld`
- `analyze.py` prints the figures from the `.tsv` files (mean KLD, NLL and top-1 per chunk). The `.rows.gz` files hold the KLD and NLL of every row, one JSON object per run.
- `validate`: seed 0 on chunks 0 to 3. The KLD of every row is identical to `rows_base.tsv.gz` (fp16) and `rows_cand.tsv.gz` (int8), and is the same with `--t 16` as with `--t 3`. The fp64 sums don't change with the order.
- `ens2`: chunk 2 with 64 seeds per kernel. Two of the int8 seeds gave identical rows, so that is 63 distinct int8 results.
- `exact`: all 100 chunks with the fp64 sums.
- `gate`: all 100 chunks with 5 seeds per kernel.
- `single`: chunk 2 with one of the 332 kernel launches reordered (fp16), for 18 launches and 2 seeds each. 17 of them left the score unchanged; launch 2 moved it to 0.0511 and 0.0661.
