# Recorded SHA-256 values

For artifacts that this repository does not ship but that the released code
regenerates, and for the shipped archives. Check a file with
`shasum -a 256 <file>`.

| Artifact | SHA-256 |
|---|---|
| τ-bench retail source (`data/tau-retail-round2/source.json`, 31,759,718 bytes) | `76ad0d0a0c9b7f96cd07e8ab7efda68a266ef6d9fda74620abdad57de64e0449` |
| Retail OCEL log converted from that source | `c24b9791cc9c40375f3f01dd491e66f42e8a1a1f99dfedd2a8f0a111a6561053` |
| Round 4 fixture OCEL log (`run-1/loopocel.json`) | `149e098835a8f0f4fa657358b608a0c8a6e5018cd56b078d6aef258e40836bab` |
| `results/freight-ablation-round3/provider-captures-and-checkpoints.tar.gz` (5,972 members, 3,804,648 bytes) | `9d7564dd4439ff1ba797da38e6ddc2df7544ddfcaf25141a8d1065e6e8f530f7` |
| `results/freight-ablation-round3-skill/provider-captures-and-checkpoints.tar.gz` (3,016 members, 2,326,329 bytes) | `2d9d375e3490e842921fba2438c41b42c1ed97f5518cbcc5f9469de6eb3ce564` |
| `results/freight-replication-round5/provider-captures-and-checkpoints.tar.gz` (3,610 members, 2,335,887 bytes) | `ece70abbe16aac4955e98d879a6c947f9e18f9a8751fe4c65b3d78c7287effd3` |
| `results/freight-temperature-round6/provider-captures-and-checkpoints.tar.gz` (5,118 members, 3,293,738 bytes) | `d30f69b2630360cf0640c22cd2b952d9732dc34d55df215e5a151039844025c3` |

The source hash is enforced by `experiments/tau_retail_round2/fetch_source.py`,
which writes nothing unless the downloaded bytes match. The round 4 value is
produced by `experiments/freight_fixture_round4/fixture.py` and is stable across
runs. The archives are built deterministically (sorted member names, zero
timestamps and ownership, gzip without a timestamp), so rebuilding one from the
same files yields the same bytes.
