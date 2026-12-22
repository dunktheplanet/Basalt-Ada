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
