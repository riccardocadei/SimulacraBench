# Winner talk and poster (SimulacraBench 2026, UNICEF track)

Sources of the 5-minute winner video's slides ([watch them online](https://riccardocadei.github.io/SimulacraBench/)) and of the
61 × 85 cm poster ([PDF](poster/poster.pdf)). Every number shown comes from
`slides/data.py`, with its source; the poster reads the same file.

## Slides (`slides/`)

[Manim Community](https://www.manim.community/) 0.20.1 + [manim-slides](https://github.com/jeertmans/manim-slides) 5.7.0,
in the dark style of [manim-eci](https://github.com/riccardocadei/manim-eci). `config.py` holds the palette (one meaning
per colour), `data.py` the numbers, `scenes/` one file per slide.

| # | Slide | Message |
|---|---|---|
| s00 | Title | Structural Priors Are All You Need |
| s01 | Motivation | can predictions replace real-world measurements? · development economics & public health |
| s02 | Task | each hidden answer becomes a distribution; loss = −log p(actual answer) → predict calibrated probabilities |
| s03 | Validation | each survey matched to a public twin with real answers; the organizers' simulator is only a validity test |
| s04 | Structural prior | TabPFN-3.5 off the shelf gives 96–99% of the final skill on every twin |
| s05 | Semantic priors | an LLM prior (Claude Opus 5.5) and even an oracle group prior add ≈ 0 at thousands of respondents |
| s06 | Pipeline | preprocessing → members → pooling → post-processing |
| s07 | Results | skill = 1 − loss / loss of the crowd marginal; test skill 0.34 (UNICEF, won) · 0.24 · 0.88 |
| s08 | Takeaways | structural priors are all you need · validate robustly · next: prediction-powered causal inference |

Render the deck (needs the [Inter](https://rsms.me/inter/) font, LaTeX not required):

```bash
pip install manim==0.20.1 manim-slides==5.7.0 segno
cd talk/slides
CLASSES=()
for f in scenes/s[0-9][0-9]_*.py; do
  cls=$(grep -oP '^class \K\w+(?=\(Slide\))' "$f")
  manim-slides render --quality h "$f" "$cls" && CLASSES+=("$cls")
done
manim-slides convert --to html -c one_file=true "${CLASSES[@]}" presentation.html   # open in a browser
```

`figures/` holds stills of three slides, used in the main README.

## Poster (`poster/`)

61 × 85 cm portrait, white background, same colour roles and numbers as the slides. `figures.py` draws the plots at
printed size from `slides/data.py`; `poster.tex` (LuaLaTeX + TikZ) places every block on a fixed millimetre grid.
`build.sh` rebuilds `poster.pdf` in seconds (needs `rsvg-convert` and LuaLaTeX with the Inter font).

## Logos

The ISTA, NeurIPS, Stanford HAI, UN Behavioural Science, UNICEF, UNHCR and World Bank logos in `*/assets/` belong to
their owners and are not covered by this repository's licence. They are shown as the competition's venue, host,
partners and data providers. The SimulacraBench mark is redrawn in code (`slides/config.py`, `poster/poster.tex`).
