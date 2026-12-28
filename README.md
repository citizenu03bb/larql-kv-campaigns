# KV-cache interventions on factual recall in Gemma 4 E4B

Five small, preregistered experiments on one question: when a language model completes a
fact about a subject, what happens if a few entries in its key/value cache, such as the
subject's, are replaced or shifted?

**In short**

- Replacing the cached keys and values of the subject alone, in layers 12–23, is enough to
  change the answer: "The city of London is in the" continues with "United States".
- That replacement carries the whole subject, not one fact. The edited "London" also gets the
  Chicago River and O'Hare.
- The effect comes from the values. Replacing only the keys changes almost nothing.
- Adding an averaged "US minus UK" direction is more selective. It changes the country and
  keeps both airports and London's river, but not Chicago's river.
- When the prompt itself states the fact ("the chemical symbol for gold is Au"), replacing the
  cached values of the symbol alone changes the symbol and keeps the atomic number. Rewriting
  the sentence does the same.
- No intervention passes the full criterion of V4 or V4b. None of this is a
  persistent or general fact edit: weights and model files are never changed.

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

## What these results do not show

- **Generality.** The selectivity results rest on one pair of cities, already used in V3, and
  one pair of chemical elements, each with a single prompt prefix per
  setting. Both directions of a pair are related measurements, not independent ones.
- **Where a fact is stored.** The interventions show that these cache rows are sufficient to
  change an answer here. They do not show that the rows are necessary or minimal, or that the
  fact is located there.
- **A pure "country" direction.** Another difference between the four example cities could
  explain the effect. The direction needs those examples, and its sign is chosen by hand.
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

V4 and V4b use a faster decoding step. In V4 its median is 1.3 s per token on a six-core laptop
CPU. On V2's 234 archived steps it reproduces every chosen token and every verdict, with small
numerical differences in the logits.

## Repository layout

| Path | Contents |
|---|---|
| `kv-continuation-v1` | V1 |
| `kv-continuation-v2` | V2 |
| `kv-intersection-v3` | V3 |
| `kv-selectivity-v4` | V4, including the averaged direction (`direction.f32`) |
| `kv-binding-v4b` | V4b |
| `e4b-direct-ffn-r2` | The faster decoding step, as a patch for LARQL, and its comparison with V2 |
| `larql-base` | A small prerequisite for that patch |

Each experiment folder has its frozen protocol (`protocol.md`), its inputs or plan, the
decision code and the full report (`README.md`, in French). Raw caches and logits are not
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
