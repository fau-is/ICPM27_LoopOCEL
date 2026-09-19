# Recorded SHA-256 values

For artifacts that this repository does not ship but that the released code
regenerates. Check a regenerated file with `shasum -a 256 <file>`.

| Artifact | SHA-256 |
|---|---|
| τ-bench retail source (`data/tau-retail-round2/source.json`, 31,759,718 bytes) | `76ad0d0a0c9b7f96cd07e8ab7efda68a266ef6d9fda74620abdad57de64e0449` |
| Retail OCEL log converted from that source | `c24b9791cc9c40375f3f01dd491e66f42e8a1a1f99dfedd2a8f0a111a6561053` |
| Round 4 fixture OCEL log (`run-1/loopocel.json`) | `149e098835a8f0f4fa657358b608a0c8a6e5018cd56b078d6aef258e40836bab` |

The source hash is enforced by `experiments/tau_retail_round2/fetch_source.py`,
which writes nothing unless the downloaded bytes match. The round 4 value is
produced by `experiments/freight_fixture_round4/fixture.py` and is stable across
runs.
