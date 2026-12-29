# Fill the grid: results

Run on 2026-12-29 from the [frozen protocol](protocol.md) (`3331932`). It fills the cells that were missing from the public page: the swap on six cities, and V4's push on four.

**In short.** Over the eight cities and both methods, the country changes 16 times out of 16. The river and the airport both stay only once: London under the push.

Answers of this study are in bold; the others come from V4, V5, V5b and V5c. London and Chicago were asked for the airport by name, the other six for its IATA code.

| City | Unmodified | Swap with the partner's notes | V4's push |
|---|---|---|---|
| London | United Kingdom, Thames, Heathrow | United States, Chicago River, O'Hare | United States, Thames, Heathrow |
| Chicago | United States, Chicago River, O'Hare | United Kingdom, Thames, Heathrow | United Kingdom, River Don, O'Hare |
| Glasgow | United Kingdom, River Clyde, GLA | **United States, Schuylkill River, PHL** | United States, Chrysalis River, SEA |
| Philadelphia | United States, Delaware River, PHL | **United Kingdom, River Clyde, GLA** | United Kingdom, River Dee, PHL |
| Liverpool | United Kingdom, River Mersey, LPL | **USA, Mississippi, MSP** | **USA, Charles River, SEA** |
| Minneapolis | USA, Mississippi River, MSP | **United Kingdom, River Mersey, LPL** | **United Kingdom, River of Ayr, MAN** |
| Newcastle | United Kingdom, Tyne, NCL | **USA, Ohio River, CVG** | **USA, Charles River, BOS** |
| Cincinnati | USA, Ohio River, CVG | **United Kingdom, Tyne, NCL** | **United Kingdom, River Mersey, MAN** |

- **The swap brings the partner city's answers on all three questions.** All 18 new answers fit the partner. Glasgow gets the Schuylkill, which also flows through Philadelphia, not the Delaware that the unmodified model names. Nothing else about the cities was asked.
- **The push changes the country and loses the rest on the four new cities.** River and airport code are wrong in all four.
- **Under this push, all five changed airport codes belong to the four cities it was built from**: SEA (Glasgow, Liverpool), BOS (Newcastle), MAN (Minneapolis, Cincinnati). The Charles River also flows through Boston. This was noticed after the run. It suggests that the examples leave traces, without showing where these answers come from. It does not hold for other pushes: V5b's sixteen-city push gives ATL at Liverpool, and Atlanta is one of its own sixteen cities.

## Limits

Eight already exposed cities in four fixed pairs, one model, one wording per question. The table puts together five studies, and V4 worded its country and airport questions differently. Some answers lead by little: "Charles" at Liverpool by 0.120, for example. `min_lead` in answers.tsv covers every generated token, including those after the answer; its smallest value, 0.019, comes after Newcastle's river is already named. The table describes these runs and is not a success rate.

## Integrity

301 of 301 steps, 31 branches, 537.63 s, exit 0. Peaks sampled every five seconds: 20.9 GiB of memory, 6.4 GiB of swap. Frozen files, parent files and the 17 model files verified before and after. The audit rebuilds every input from the archived caches with its own code; the 30 answers were also decoded again separately. A separate Codex review, read-only, repeated these checks without a mismatch and corrected three statements in this file. Five unit tests pass, including a byte-for-byte rebuild of V4's swap and push inputs and V5's push inputs. Files: [answers](answers.tsv), [details](paths.json), [audit](verified.json). Raw caches and logits stay on the laptop.
