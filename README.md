# Structural Priors Are All You Need

[![Structural Priors Are All You Need](talk/figures/title.png)](https://riccardocadei.github.io/SimulacraBench/)

Our entry to [SimulacraBench](https://simulacrabench.org/) (NeurIPS 2026 competition track), winner of the
**UNICEF Track Prize**.

**[Slides](https://riccardocadei.github.io/SimulacraBench/)** · **[Poster (PDF)](talk/poster/poster.pdf)** ·
[Talk sources](talk/)

## Task

For people held out of a survey (UNICEF, World Bank, UNHCR), predict a probability distribution over every answer
from a few facts always known about them and the full answers of a few thousand other respondents.
The score is the log loss, reported as skill = 1 − loss / loss of the crowd marginal.

## Finding

A pretrained tabular foundation model (TabPFN-3.5) does almost all the work. Semantic priors from an LLM, and even an
oracle prior, add ≈ 0 once thousands of respondents have answered. Every choice was validated on public surveys with
real answers, matched to each competition survey.

![Semantic priors add nothing](talk/figures/semantic_priors.png)

## Method

![Pipeline](talk/figures/pipeline.png)

TabPFN-3.5 is fine-tuned at run time on all questions of a survey; small networks and multinomial regressions are
distilled from it and join a latent-class model, a pooled TabPFN / TabFM and the crowd marginal. A linear and a
geometric pool, fitted per question on out-of-fold predictions, combine them; skip rules and a fix for the grader's
probability floor finish the forecast. The whole run fits in the organizers' one-hour GPU budget.

## Results (test phase)

| | UNICEF | World Bank | UNHCR | Overall |
|---|---|---|---|---|
| Skill | **0.34** 🏆 | 0.24 | 0.88 | 0.49 |

## Repository

| Path | Content |
|---|---|
| [`submission/`](submission/) | The scored submission: `main.py` (its docstring describes every step), pinned requirements, weight licences |
| [`scripts/`](scripts/) | Setup, weight download, local scoring, packaging and zip verification, public-survey converters |
| [`experiments/`](experiments/) | Reproduce the report's evidence with the scored code |
| [`talk/`](talk/) | Slides (Manim) and poster (LuaLaTeX) |

## Reproduce

```bash
conda create -n simbench python=3.13 -y && conda activate simbench
pip install -r environment.lock.txt

bash scripts/setup.sh                              # starter kit (pinned) + practice data
HF_TOKEN=... bash scripts/fetch_weights.sh         # weights into submission/weights/ (sha256 checked)
python scripts/package.py submission               # dist/submission.zip, validated by the starter kit
python scripts/verify_zip.py dist/submission.zip   # every file matches SHA256SUMS

python scripts/evaluate.py submission              # run locally on the three practice surveys
```

<details>
<summary>Notes</summary>

- TabPFN-3.5 is gated on Hugging Face: accept Prior Labs' licence on its model page first. `fetch_weights.sh` needs a
  GPU to check the 16-bit copy of the checkpoint it builds. TabFM is not shipped: the grader fetches it at the
  revision pinned in `submission/models.txt`.
- The zip's own checksum is not reproducible (zip files store file times), hence `SHA256SUMS`. The uploaded zip had
  md5 `ec18518ed04fb4b8376d41c948d84943`. After the upload only comments and docstrings of `main.py` were tidied (same
  syntax tree); commit `bc66332` holds the file exactly as uploaded.
- The practice data have invented answers: local runs test the code and its timing, not the method. The final phase
  (`--phase 2`) takes about 3,200 s on an H100, at most 13.2 GB of RAM and 35 GB of GPU memory. Runs are not
  bit-reproducible (fine-tuning passes follow the clock); set `SIMBENCH_FT_EPOCHS` to pin them.

</details>

<details>
<summary>Public surveys used for method selection</summary>

No competition answers ever left the organizers' run. Each design choice was selected on three public surveys
converted to the competition format by `scripts/build_bench.py`. They are not redistributed here:

| Survey | Stands in for | Source | Licence |
|---|---|---|---|
| Afrobarometer Round 9 | World Bank | [afrobarometer.org](https://www.afrobarometer.org/data/merged-data/) | free with attribution |
| Arab Barometer Wave VIII | UNHCR | [arabbarometer.org](https://www.arabbarometer.org/survey-data/data-downloads/) (download by hand to `bench/_raw/arab_barometer_w8.sav`) | free for research with citation |
| Wellcome Global Monitor 2020 | UNICEF | [wellcome.org](https://wellcome.org/reports/wellcome-global-monitor-covid-19/2020) | CC BY-NC-ND 4.0 |

</details>

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Pretrained weights keep their own licences ([`submission/NOTICE`](submission/NOTICE)):
TabPFN-3.5 and TabFM non-commercial, TabICL BSD-3-Clause. Logos in `talk/` belong to their owners. No survey data
are included.
