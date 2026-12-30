# KV-cache interventions on factual recall in Gemma 4 E4B

Eight small, preregistered experiments on one question: when a language model completes a
fact about a subject, what happens if a few entries in its key/value cache, such as the
subject's, are replaced or shifted? A ninth study fills in the missing city and method
combinations, and an earlier exploratory trial, on the model's activations, is included for
context.

**[Illustrated page for non-specialists](https://citizenu03bb.github.io/larql-kv-campaigns/)**, in
French, English and Hindi: the experiments told in nine panels. It is a draft, still under review.

**In short**

- Replacing the cached keys and values of the subject alone, in layers 12–23, is enough to
  change the answer: "The city of London is in the" continues with "United States".
- That replacement carries the whole subject, not one fact. The edited "London" also gets the
  Chicago River and O'Hare.
- The effect comes from the values. Replacing only the keys changes almost nothing.
- On London and Chicago, adding an averaged "US minus UK" direction is more selective. It changes
  the country and keeps both airports and London's river, but not Chicago's river.
- That partial selectivity does not carry over to four other cities. Adding only the values of
  the direction still moves the country answers (a valid test on one of the two pairs), but all
  four rivers and three of the four airport codes are lost. Averaging sixteen example cities
  instead of four does not help.
- Changing only the coordinate that separates the two countries in those sixteen cities does not
  solve it either. On two more cities, no change of country keeps the river, the airport code and
  the first letter together.
- When the prompt itself states the fact ("the chemical symbol for gold is Au"), replacing the
  cached values of the symbol alone changes the symbol and keeps the atomic number. Rewriting
  the sentence does the same.
- No intervention passes the full criterion of V4, V4b, V5, V5b or V5c. None of
  this is a persistent or general fact edit: weights and model files are never changed.

## Setup

| | |
|---|---|
| Model | Gemma 4 E4B-it, Q4_K weights, run on CPU with [LARQL](https://github.com/chrishayuk/larql) |
| Prompts | Raw completion, no chat template, greedy decoding |
| Cache | 42 layers. Layers 0–23 write keys and values; layers 24–41 reuse those of layers 22 and 23 |
| Intervention | Copy or add rows in the cache, then continue decoding normally. Logits are never edited |
| Rules | Prompts, thresholds, controls and call budget are frozen before each run. Failed cases stay in the denominator |

A *swap* is tested in both directions between two subjects, A and B. It counts as a
**transfer** when each receiver gives the other subject's answer, at least 0.25 logits ahead
of every other token. It is **strict** when, in addition, cache rows from a third subject never
trigger the opposite answer and the size of the effect stays within fixed bounds.

## Results

### V1: stopped at the entry check

Five of six prompts produced the expected first token; the protocol required six. No
intervention was run.

### V2: which part of the cache carries the answer

Eight prompts covering four subject pairs. The first answer token (such as "New" or "San") is
supplied, and the second is measured.

| Cache rows replaced | Transfer | Strict |
|---|---:|---:|
| Subject positions, all writing layers | 7/8 | 5/8 |
| Layers 12–23, from the subject onward | 7/8 | 6/8 |
| Subject to second-to-last position, all writing layers (long prompts only) | 3/4 | 3/4 |

The remaining case, Bismarck in the second wording, already fails without intervention: the
model continues "North" with "Carolina".

### V3: the subject in layers 12–23 only

| Prompts | Transfer | Strict |
|---|---:|---:|
| The eight prompts of V2 (exploratory) | 7/8 | 6/8 |
| Two new pairs, first token chosen by the model | 2/2 | 1/2 |

| Prompt | Unmodified | After the swap |
|---|---|---|
| The city of London is in the | United Kingdom | United States |
| The city of Chicago is in the | United States | United Kingdom |
| The U.S. state whose capital is Columbia is | South Carolina | South Dakota |
| The U.S. state whose capital is Pierre is | South Dakota | South Carolina |

The second pair is not strict. With Atlanta's rows in the Pierre prompt, the model answers
"South Carolina", the answer the control must not produce.

### V4: one fact, or the whole subject?

The cache is modified right after "The city of London" or "The city of Chicago", before any
question is read. The same modified cache then receives each question.

| Intervention, layers 12–23 | Country, wording 1 | Country, wording 2 | River kept | Airport kept |
|---|---:|---:|---:|---:|
| None | 0/2 changed | 0/2 changed | 2/2 | 2/2 |
| Swap keys and values | 2/2 changed | 2/2 changed | 0/2 | 0/2 |
| Swap keys only | 0/2 changed | not run | not run | not run |
| Swap values only | 2/2 changed | 1/2 changed | 0/2 | 0/2 |
| Add the averaged direction | 2/2 changed | 2/2 changed | 1/2 | 2/2 |
| Add its opposite (control) | 0/2 changed | not run | not run | not run |

The averaged direction is the mean of Boston and Seattle minus the mean of Manchester and
Edinburgh, added for London and subtracted for Chicago. Neither London nor Chicago is used to
build it.

- Its one failure is Chicago's river, which becomes "River Don": neither the original answer
  nor London's.
- Kept answers can still be weakened. Heathrow's lead on its first token drops from 2.19 to
  0.64 logits.
- With only the values swapped, London in the second wording gives "state of Illinois".
- A fifth probe, the city's first letter, is excluded. The unmodified answers start with a
  quotation mark, which the frozen rule does not accept. Because the strict criterion needs all
  five probes, no method could have met it; the full swap, the values-only swap and the averaged
  direction also fail it on the other probes.

### V4b: a fact stated in the prompt

The same kind of test on gold and silver, in two separate settings. As in V4, the cache is
modified before any question is read.

- **Not stated.** The prompt is "The chemical element gold". The subject's rows are swapped with
  those of silver.
- **Stated.** The prompt begins "In this fictional world, the chemical symbol for gold is Au."
  Only the rows of the symbol are replaced, with those the model computes when the sentence says
  "Ag". Copper is a control: its symbol should not change.

| Setting and change, layers 12–23 | Symbol, two wordings | Atomic number kept | Copper kept |
|---|---:|---:|---:|
| Not stated: none | 0/4 changed | 2/2 | not tested |
| Not stated: swap the subject's keys and values | 4/4 changed | 0/2 | not tested |
| Stated: none | 0/4 changed | 2/2 | 2/2 |
| Stated: replace the symbol's keys and values | 4/4 changed | 2/2 | 2/2 |
| Stated: replace the symbol's values only | 4/4 changed | 2/2 | 2/2 |
| Comparison: rewrite the sentence itself, all layers | 4/4 changed | 2/2 | 2/2 |

- A fourth probe, the atomic mass, is excluded, so the full criterion is not met. For gold with
  the fact stated, the unmodified model ends its sentence at "197.", and the frozen rule requires
  a digit after the point. Without the stated fact, it writes "197 amu", but its lead on one digit
  is below the 0.25 threshold.
- Kept answers are weakened here too. With the values-only change, the lead on the first digit
  drops from 7.15 to 1.15 logits for gold's 79, and from 7.99 to 2.12 for silver's 47.
- The two settings differ in context and in the position modified, so they should not be compared
  with each other as a controlled test.

### V5: the averaged direction on two new cities

V4's direction is applied to two cities that were not used before: added for Glasgow, subtracted
for Philadelphia. Only the city's own position changes, in layers 12–23, before any question is
read. No country is named in the prompt and no first token is supplied. The primary test, V, adds
only the values of the direction. The other rows are secondary tests or controls.

| Change, layers 12–23 | Country, two wordings | River kept | Airport code kept | First letter kept |
|---|---:|---:|---:|---:|
| None | 0/4 changed | 2/2 | 2/2 | 2/2 |
| **V: add the values (primary)** | 3/4 changed | 0/2 | 1/2 | 2/2 |
| D: add keys and values, as in V4 | 3/4 changed | 0/2 | 1/2 | 1/2 |
| F: V, then restore the original norm of each head | 4/4 changed | 0/2 | 1/2 | 2/2 |
| K: add the keys only | 0/4 changed | not run | not run | not run |
| W: V with the opposite sign (control) | 0/4 changed | not run | not run | not run |
| Z: a direction that mixes the two countries, same norm (control) | 0/4 changed | not run | not run | not run |

An answer counts as changed or kept only if each of its tokens, up to the point where it is
identified, leads every other token by at least 0.25 logits.

- V fails the full criterion, which requires all five probes in both directions. All ten
  unmodified answers are valid, so no probe is excluded and the failure comes from the
  intervention.
- The fourth country answer is below the threshold: Philadelphia in the second wording gives "The
  United Kingdom of Great", with a lead of 0.13 on its first token.
- Under V, Glasgow gets "Chicago River" and the airport code SEA. Philadelphia gets "River Dee" and
  keeps PHL. SEA is the code of Seattle, one of the four example cities, but one case is not
  enough to identify the cause.
- Kept answers are weakened. Under V, the lead drops from 1.01 to 0.33 for Glasgow's first letter,
  from 0.89 to 0.48 for Philadelphia's, and from 5.39 to 3.08 for PHL.
- D and F do not validate V. Both lose the same two properties for Glasgow and the river for
  Philadelphia. D also brings Glasgow's first letter down to 0.23, below the threshold.
- W and Z never give the opposite country. They were run on the country questions only, so they do
  not show whether any change of this size would also lose the river or the airport code. A single
  mixed direction does not represent all possible perturbations.

### V5b: sixteen example cities instead of four

This follow-up was designed after seeing the losses of V5. The hypothesis is that averaging more
cities dilutes what is specific to each one. The new direction, E, uses eight cities per country,
including the four of V4. It is applied to another new pair: added for Liverpool, subtracted for
Minneapolis. All changes concern the values only.

| Change, layers 12–23 | Country, any lead (excluded) | Country, lead ≥ 0.25 (excluded) | River kept | Airport code kept | First letter kept |
|---|---:|---:|---:|---:|---:|
| None | 0/4 changed | 0/4 changed | 2/2 | 2/2 | 2/2 |
| V: the direction of V5 | 4/4 changed | 4/4 changed | 0/2 | 0/2 | 2/2 |
| **E: sixteen-city average (primary)** | 4/4 changed | 2/4 changed | 0/2 | 0/2 | 2/2 |
| A: E, scaled to the norm of V | 3/4 changed | 2/4 changed | 0/2 | 0/2 | 2/2 |
| W: E with the opposite sign (control) | 0/4 changed | 0/4 changed | not run | not run | not run |
| Z: a direction that mixes the two countries, norm of V (control) | 0/4 changed | 0/4 changed | not run | not run | not run |

- Both country questions are excluded, so the country columns are descriptive only and the full
  criterion could not be met. Unmodified, Minneapolis gives "USA" with a lead of only 0.05 in the
  first wording, and starts with "Minnesota" in the second.
- The river, airport and first-letter questions are valid for both cities. No direction keeps any
  river or airport code, so E does not improve on V.
- Liverpool gets "Coney Island Creek" and SEA under V, and the Mississippi and ATL under E and A.
  Minneapolis gets three different British rivers and MAN each time. SEA, ATL and MAN are the codes
  of example cities, without proof of where each answer comes from.
- E is a smaller change than V (norm 32.7 against 42.9). A removes that difference and loses the
  same answers.
- Under V, the lead of Liverpool's first letter drops from 1.24 to 0.40.
- The limits of the controls W and Z are the same as in V5.

### V5c: changing one learned coordinate

This second follow-up was designed after V5b. The sixteen example cities define one axis: the
average difference between the two countries, minus the 14 directions in which cities of the same
country differ. A city's place on that axis gives the direction of the change, so the sign is no
longer supplied by hand. Newcastle falls clearly on the British side (−0.44). Cincinnati is barely
on the American side (+0.06). All changes concern the values only.

| Change, layers 12–23 | Country, wording 1 | River kept | Airport code kept | First letter kept |
|---|---:|---:|---:|---:|
| None | 0/2 changed | 2/2 | 2/2 | 2/2 |
| **M: reverse the coordinate (primary)** | 1/2 changed | 1/2 | 1/2 | 2/2 |
| C: move it to the other country's average | 2/2 changed | 1/2 | 0/2 | 2/2 |
| E: add the whole average difference, as in V5b | 2/2 changed | 0/2 | 0/2 | 2/2 |
| W: M with the opposite sign (control) | 0/2 changed | not run | not run | not run |
| Z: a direction that mixes the two countries, norm of M (control) | 0/2 changed | not run | not run | not run |

- The second country wording is excluded, so the full criterion could not be met. Unmodified,
  Cincinnati starts its answer with "Ohio". Newcastle changes to "United States of America" in that
  wording under M, C and E. Cincinnati still starts with "Ohio" under M and C, and gives "England"
  under E.
- M also fails on the valid probes. The river and airport code it keeps are Cincinnati's, whose
  country does not change: the answer stays "USA", with its lead reduced from 0.35 to 0.15.
  Newcastle changes country, but gets the Willamette and the airport code ONT, the latter with a
  lead of only 0.03.
- C comes closest on one city. Cincinnati changes to "United Kingdom" and keeps the Ohio River,
  whose lead drops from 8.54 to 0.85, but its airport code becomes CIN instead of CVG.
- M and C leave the 14 within-country directions unchanged, up to rounding, and still lose
  answers. Preserving these directions is not enough to preserve what the model says about a city.
- W and Z never give the opposite country, on the country questions only. Their size follows M,
  which is seven times smaller for Cincinnati than for Newcastle (norm 4.0 against 27.6), so they
  are weak controls for Cincinnati and do not match the size of C or E.

### Filling the grid: the swap and V4's direction on all eight cities

V4, V5, V5b and V5c did not run the same changes on every city. This study fills the missing cells
for two of them: V4's swap, with keys and values from the paired city, and V4's direction, applied
to keys and values. It is a description, with no success criterion. Answers from this study are in
bold; the others come from V4, V5, V5b and V5c.

| City | Unmodified | Swap with the paired city | V4's direction |
|---|---|---|---|
| London | United Kingdom, Thames, Heathrow | United States, Chicago River, O'Hare | United States, Thames, Heathrow |
| Chicago | United States, Chicago River, O'Hare | United Kingdom, Thames, Heathrow | United Kingdom, River Don, O'Hare |
| Glasgow | United Kingdom, River Clyde, GLA | **United States, Schuylkill River, PHL** | United States, Chrysalis River, SEA |
| Philadelphia | United States, Delaware River, PHL | **United Kingdom, River Clyde, GLA** | United Kingdom, River Dee, PHL |
| Liverpool | United Kingdom, River Mersey, LPL | **USA, Mississippi, MSP** | **USA, Charles River, SEA** |
| Minneapolis | USA, Mississippi River, MSP | **United Kingdom, River Mersey, LPL** | **United Kingdom, River of Ayr, MAN** |
| Newcastle | United Kingdom, Tyne, NCL | **USA, Ohio River, CVG** | **USA, Charles River, BOS** |
| Cincinnati | USA, Ohio River, CVG | **United Kingdom, Tyne, NCL** | **United Kingdom, River Mersey, MAN** |

- The country changes in all sixteen cells. The river and the airport both stay in only one of
  them: London under V4's direction.
- All 18 new swap answers fit the paired city.
- On the four new cities, V4's direction changes the country and loses both the river and the
  airport code.
- London and Chicago were asked for the airport by name, the other cities for its IATA code. All
  eight cities had already been used, some answers lead by little, and the table is not a success
  rate.

### An earlier trial: the symbol of hydrogen

This exploratory trial came before the preregistered experiments and uses another technique. It
changes the model's activations after layer 21, not the cache. The question asks for hydrogen's
symbol, and the start of the answer, `In chemistry, $\text{`, is supplied. Adding the difference
between "helium" and "hydrogen" at that word moves the next token from "H" (17.28 logits ahead of
"He") to "He" (11.50 ahead of "H"). The sentence then continues "is the symbol for helium". The
answer changed because the subject changed, so this is not an edit of hydrogen's symbol. It is one
prompt, and only this candidate's continuation was generated.

## What these results do not show

- **Generality.** The selectivity results rest on four pairs of cities, one of them already used
  in V3, and one pair of chemical elements, each with a single prompt prefix per setting. All the
  cities share the prefix "The city of". Both directions of a pair are related measurements, not
  independent ones. The partial selectivity of V4 was not found again on the pairs of V5 and V5b.
  V5b and V5c were each designed after seeing the previous results, so the three should not be
  pooled as independent trials of one method.
- **Where a fact is stored.** The interventions show that these cache rows are sufficient to
  change an answer here. They do not show that the rows are necessary or minimal, or that the
  fact is located there.
- **A pure "country" direction.** Another difference between the example cities could explain the
  effect, and the answers lost in V5, V5b and V5c show that changing it affects more than the
  country. The direction needs those examples. Its sign is chosen by hand, except in V5c, where it
  is computed from the city.
- **An advantage over editing the text.** In V4b, the prompt already names the relation, and the
  replacement symbol is supplied when the cache is built. Rewriting the sentence passes the same
  valid controls.
- **Long answers.** Only a few tokens after each answer were generated.
- **Independent replication.** Each run has an offline audit of its saved logits and caches,
  but no one outside the project has repeated the experiments.

## Cost

| Experiment | Prompt passes | Decoding steps | Run time |
|---|---:|---:|---:|
| V1 | 6 | 0 | 2 min |
| V2 | 20 | 234 | 50 min |
| V3 | 6 | 112 | 23 min |
| V4 | 0 | 439 | 14 min |
| V4b | 0 | 491 | 22 min |
| V5 | 0 | 469 | 14 min |
| V5b | 0 | 451 | 13 min |
| V5c | 0 | 439 | 13 min |
| Grid | 0 | 301 | 9 min |

V4 and the later experiments use a faster decoding step. In V4 its median is 1.3 s per token on a
six-core laptop CPU. On V2's 234 archived steps it reproduces every chosen token and every
verdict, with small numerical differences in the logits.

## Repository layout

| Path | Contents |
|---|---|
| `kv-continuation-v1` | V1 |
| `kv-continuation-v2` | V2 |
| `kv-intersection-v3` | V3 |
| `kv-selectivity-v4` | V4, including the averaged direction (`direction.f32`) |
| `kv-binding-v4b` | V4b |
| `kv-direction-v5` | V5, including the values of the averaged direction (`D-values.f32`) |
| `kv-centroid-v5b` | V5b, including its five directions (`run/*.direction`) |
| `kv-reflection-v5c` | V5c, including the learned axis (`axis.f64`) |
| `kv-grid-20261229` | The grid of eight cities and two methods |
| `hydrogen-probe-20261021` | The earlier hydrogen trial: design, results, checks and report |
| `KV-V5-synthese.md` | Summary of V5, V5b and V5c, in French |
| `e4b-direct-ffn-r2` | The faster decoding step, as a patch for LARQL, and its comparison with V2 |
| `larql-base` | A small prerequisite for that patch |

Each preregistered experiment folder has its frozen protocol (`protocol.md`), its inputs or plan,
the decision code and the full report (`README.md`, in French; in English for the grid). The
hydrogen trial had no frozen protocol: its folder has the design file and the report, in French,
without the job files, which hold raw activations, or the system logs. Raw caches and logits are not
included, so the checksum manifests and offline audits cannot be run from this repository alone.
The frozen files are published unchanged: they contain absolute paths from the original machine,
and a few links point to files that are not part of this repository.

## Applying the faster decoding step

The patch was written on a LARQL commit that is not public. To apply it to the public commit
`c628a7cc`, on branch `research/multitoken-span-emitter-v2` of
[citizenu03bb/larql](https://github.com/citizenu03bb/larql), apply the prerequisite first, from
the LARQL checkout:

```sh
git checkout c628a7cc
git apply /path/to/this-repository/larql-base/m2b-instrumentation.patch
git apply /path/to/this-repository/e4b-direct-ffn-r2/direct-ffn.patch
```

Both patches apply cleanly in this order. A build from this public base has not been tested.

## License

Apache-2.0, the license of LARQL, from which the patches are derived.
