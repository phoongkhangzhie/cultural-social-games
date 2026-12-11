# Do Large Language Models with Cultural Personas Behave Like Humans?

Code for the paper *Do Large Language Models with Cultural Personas Behave Like
Humans?*, presented at the SocialAgent workshop (Second Workshop on Large Language
Models for Social Reasoning and Simulation) at NeurIPS 2026.

We seed open-weight LLMs with cultural personas rendered from real Integrated Values
Survey respondents, have them play three economic games rebuilt from published
cross-cultural human experiments, and score how faithfully each model reproduces the
human cross-cultural pattern.

| game | source experiment | human pattern being tested |
|---|---|---|
| PGGP | Herrmann, Thöni & Gächter (2008), *Science* | antisocial punishment varies across societies |
| PCG | Romano et al. (2021), *Nature Communications* | national parochialism is near-universal |
| CSG | Dorrough & Glöckner (2016), *PNAS* | cooperation stereotypes are shared but inverted |

39 open-weight models, 19,600 cultural personas, 44 countries.

The paper is included here as
[`paper/do-llms-with-cultural-personas-behave-like-humans.pdf`](paper/do-llms-with-cultural-personas-behave-like-humans.pdf).

## Getting started

Everything lives under [`code/`](code/). See [`code/README.md`](code/README.md) for
setup, the three-stage pipeline (freeze personas → run games → score), the runner
flags, and the layout.

```bash
cd code && uv sync
cd code && uv run python -m pytest -m "not slow" -q
```

## Data

Source datasets are **not** redistributed here. Each is third-party, separately
licensed, and several require registration. The loaders read them from a local
directory given by an environment variable:

| dataset | used for | env var | where to obtain |
|---|---|---|---|
| Integrated Values Survey (WVS + EVS) | persona seeding | `CSB_IVS_DIR` | [worldvaluessurvey.org](https://www.worldvaluessurvey.org/) and [europeanvaluesstudy.eu](https://europeanvaluesstudy.eu/) (registration required) |
| Herrmann, Thöni & Gächter (2008) | PGGP human baseline | `CSB_HERRMANN_DIR` | supplementary material of the *Science* paper |
| Romano et al. (2021) | PCG human baseline | `ROMANO_DATA_DIR` | supplementary material of the *Nature Communications* paper |
| Dorrough & Glöckner (2016) | CSG human baseline | — | supplementary material of the *PNAS* paper |
| Engel (2011) dictator meta-analysis, WGI rule-of-law | supporting analyses | `CSB_ENGEL_DIR` | as published |

Model run records are not included either: a complete bank is 454,196 records per
model across 39 models. Point `CSB_SWEEP_DIR` at your own records, or regenerate
them with `runner.run`.

## A note on the source comments

This code was developed inside a larger research vault. Docstrings and comments
sometimes refer to internal note directories (`methodology/`, `experiments/`,
`DEVLOG.md`) that record the rationale for a given metric, gate, or design choice.
Those notes are not part of this release. The reasoning that matters for reading the
results is in the paper and its appendices.

## Citation

```bibtex
@inproceedings{phoong2026cultural,
  title     = {Do Large Language Models with Cultural Personas Behave Like Humans?},
  author    = {Phoong, Khang Zhie and Ziems, Caleb and Yang, Diyi and
               Hashimoto, Tatsunori and Chieu, Hai Leong},
  booktitle = {NeurIPS 2026 Workshop on Large Language Models for Social Reasoning
               and Simulation (SocialAgent)},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The licence covers this code only, not the third-party
datasets listed above.
