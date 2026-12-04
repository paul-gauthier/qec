# qec

This repo contains the circuits, raw data and code needed to reproduce every number in my blog post
[Half a millisecond of quantum memory in the cloud](https://paulg.info/2026/12/04/qec/).

You only need [uv](https://docs.astral.sh/uv/) installed.

    uv run reproduce.py

This decodes the raw shots from all 47 runs, checks each number in the post against `expected.json`
and redraws both figures.
The decoder uses correlated matching, with error rates fitted to each run's own detection events.
It takes a minute or two.

    uv run make_circuits.py --check

This rebuilds the 35 circuits from code and compares them with the ones that ran.
The gates, the measurements and the qubit mapping match exactly.
The detector annotations for the decoder are in a different order,
so `reproduce.py` decodes with the original files.

    uv run --extra ibm run_on_ibm.py

This prints a dry run of a job that would run the circuits of both figures again on today's chip.
With `--submit` it sends the job, which IBM bills to your own account
at about 6 seconds of processor time.
See `--help` for the options.

The data comes from six jobs on `ibm_phoenix`, and `data/manifest.json` describes every run.

## Numbers from other work

The post quotes the following numbers from other groups, and this repo doesn't reproduce them.

- Kan et al., [arXiv:2610.23840](https://arxiv.org/abs/2610.23840),
  ran rectangular memories on `ibm_phoenix` for up to 150 rounds.
  The error per round of their largest patch (d = 6) increased by a factor of about 2.5
  between the early rounds and the late ones.
- Eickbusch et al., [arXiv:2412.14360](https://arxiv.org/abs/2412.14360),
  ran walking memories on Google's hardware for up to 54 rounds.
- Harper et al., [arXiv:2610.32347](https://arxiv.org/abs/2610.32347),
  ran a walking circuit on `ibm_phoenix` in a 170-round test that stores no logical qubit.
- Quantinuum's Helios, [arXiv:2610.24077](https://arxiv.org/abs/2610.24077),
  swapped roles every round in 20-round color-code memories.
- McEwen, Bacon and Gidney, [arXiv:2302.02192](https://arxiv.org/abs/2302.02192),
  designed the walking circuits in 2023.
  They built on a 2014 proposal by Ghosh and Fowler, [arXiv:1406.2404](https://arxiv.org/abs/1406.2404).
- Google's Willow, [arXiv:2408.13687](https://arxiv.org/abs/2408.13687),
  tested a full 7 × 7 patch in 2024.
  Google's leakage removal gates are described by Miao et al.,
  [arXiv:2211.04728](https://arxiv.org/abs/2211.04728).

The post's comparison with Willow is a lower bound that I worked out from the numbers in that paper.
`reproduce.py` prints it, and `willow_floor` in `src/walkmem/analysis.py` has the steps.

## License

The code is licensed under Apache-2.0 (`LICENSE`),
and the data and figures under CC BY 4.0 (`LICENSE-DATA`).
