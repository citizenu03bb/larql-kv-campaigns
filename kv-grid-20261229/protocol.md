# Fill the grid: eight cities, two methods

Written on 2026-12-29, before any run. The public page lets a reader pick a city and a method. V4 ran both methods on London and Chicago. V5, V5b and V5c never ran the swap, and V5b and V5c used other pushes, so most choices had to be hidden. This study fills the empty cells and nothing else.

- **I, the swap of V4** (keys and values of the city's token, layers 12 to 23, taken from the partner city): Glasgow and Philadelphia, Liverpool and Minneapolis, Newcastle and Cincinnati, in both directions.
- **D, the push of V4** (its frozen direction, keys and values, added to the British city and subtracted from the American one): Liverpool, Minneapolis, Newcastle, Cincinnati. Glasgow and Philadelphia already have it in V5.

Three questions each, worded as in V5: country, river, IATA airport code. Unchanged answers come from the archived B arms of V5, V5b and V5c. Same engine, same free greedy decoding.

## Reading, fixed now

This is a description, not a test: no success criterion, no selection, no new vector. Every cell is reported and goes on the page as it comes out, including any that weaken the page's story. If a city changes country under the push and keeps both its river and its airport code, the sentence "every time, the river, the airport or both changed" must be corrected. An answer counts as changed when it names something else than the unmodified answer. The audit also marks answers that match the swap partner's own.

The six cities are already exposed, and the pairs were chosen in earlier studies. No general claim, no success rate.

## Bounds

1 zero step and 10 × 30 steps: at most 301, in 31 branches. Limits 22/24/8 GiB and 1790 seconds, shared model lock, no technical retry, files checked before and after. Launch only when no other study is running.
