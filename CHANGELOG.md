# CHANGELOG


## v0.11.0 (2027-01-01)

### Documentation

- Redesign and rewrite the documentation site ([#28](https://github.com/fugacio/fugacio/pull/28),
  [`838029e`](https://github.com/fugacio/fugacio/commit/838029e58e29a6ea2e9e70cbef9b58bc2533e578))

### Features

- Make every result correct or clearly marked as failed
  ([#58](https://github.com/fugacio/fugacio/pull/58),
  [`94cb1f2`](https://github.com/fugacio/fugacio/commit/94cb1f2225b75a5bba8509819c891c187ed21607))


## v0.10.0 (2026-09-29)

### Features

- Unify process execution with a shared sparse runtime
  ([#27](https://github.com/fugacio/fugacio/pull/27),
  [`ed0a477`](https://github.com/fugacio/fugacio/commit/ed0a477e37dc0185a63a7e10b983d83df82f9df7))


## v0.9.0 (2026-09-22)

### Bug Fixes

- Bound the Intel-macOS resolver requirement by Python version
  ([#26](https://github.com/fugacio/fugacio/pull/26),
  [`8a5e655`](https://github.com/fugacio/fugacio/commit/8a5e655bdaf5a498ee393926be8b74bf60405a63))

### Features

- Report solve failures and compile kernels once ([#25](https://github.com/fugacio/fugacio/pull/25),
  [`46b7b8c`](https://github.com/fugacio/fugacio/commit/46b7b8cdd36dcc4242e110a32f135777d7a54d5e))


## v0.8.0 (2026-09-12)

### Features

- Add end-to-end reactive process workflows ([#24](https://github.com/fugacio/fugacio/pull/24),
  [`4c554b0`](https://github.com/fugacio/fugacio/commit/4c554b0509a9461634fb46b62810d8cc74321385))


## v0.7.0 (2026-09-10)

### Features

- Scale process solves and reusable derivatives ([#23](https://github.com/fugacio/fugacio/pull/23),
  [`1ca59b0`](https://github.com/fugacio/fugacio/commit/1ca59b0fdc3bb6f5b229fcbabc1088de03f97f5b))


## v0.6.0 (2026-09-08)

### Documentation

- Refine README and clarify project goals ([#21](https://github.com/fugacio/fugacio/pull/21),
  [`dd0112f`](https://github.com/fugacio/fugacio/commit/dd0112faae07f10667c99e16292240f9bcf78e45))

### Features

- Add reproducible process design workflows ([#22](https://github.com/fugacio/fugacio/pull/22),
  [`15cafcf`](https://github.com/fugacio/fugacio/commit/15cafcf6309b1b8c63accbb71f8513fc3c4e4f22))


## v0.5.0 (2026-09-07)

### Features

- Add measured thermodynamic qualification ([#20](https://github.com/fugacio/fugacio/pull/20),
  [`93a0b26`](https://github.com/fugacio/fugacio/commit/93a0b2605b3672dbaa1f0b12bf348a996da592cc))


## v0.4.0 (2026-09-06)

### Features

- Improve solver reliability and preserve phase states
  ([#19](https://github.com/fugacio/fugacio/pull/19),
  [`0660111`](https://github.com/fugacio/fugacio/commit/0660111e1bd5c92aa7df78101ed3b080fe09af7c))


## v0.3.0 (2026-09-04)

### Features

- Add property packages, MESH column, and auto-torn flowsheets
  ([#18](https://github.com/fugacio/fugacio/pull/18),
  [`f350806`](https://github.com/fugacio/fugacio/commit/f350806abb727814a56c34a5cd7c312901b26624))


## v0.2.0 (2026-06-25)

### Continuous Integration

- Upgrade python-semantic-release to v10 ([#16](https://github.com/fugacio/fugacio/pull/16),
  [`dbb943d`](https://github.com/fugacio/fugacio/commit/dbb943d198396d906249ef36608721e1af94d1e5))

### Features

- Add equation-oriented flowsheeting with simultaneous optimization
  ([#17](https://github.com/fugacio/fugacio/pull/17),
  [`295d461`](https://github.com/fugacio/fugacio/commit/295d46132071d3d80dc518133772dfd16351f327))


## v0.1.0 (2026-06-24)

### Continuous Integration

- Add lockstep semantic-release pipeline ([#14](https://github.com/fugacio/fugacio/pull/14),
  [`f38e71e`](https://github.com/fugacio/fugacio/commit/f38e71ec412b5861aa993d16c659156be61f07c0))

### Features

- Add fugacio umbrella meta-package ([#15](https://github.com/fugacio/fugacio/pull/15),
  [`3b5746e`](https://github.com/fugacio/fugacio/commit/3b5746e7933ddcf7214e6612ea0b440ad63f1562))


## v0.0.1 (2026-06-23)

### Bug Fixes

- Declare exclude-newer cooldown in config so uv sync --locked passes
  ([`da482a2`](https://github.com/fugacio/fugacio/commit/da482a2cda13318accd09333b3ca523f1018ec69))

### Continuous Integration

- Pin uv to the matrix Python so every version is actually tested
  ([`bf7b5e8`](https://github.com/fugacio/fugacio/commit/bf7b5e849e402a60ebc7648f3a850183f50b61d3))

### Documentation

- Add AGENTS.md with documentation style guidelines
  ([`996949f`](https://github.com/fugacio/fugacio/commit/996949f819b3ffdc6af88b11ca68e171daabf236))

- Add MkDocs site and enforce Google docstrings ([#11](https://github.com/fugacio/fugacio/pull/11),
  [`2baf308`](https://github.com/fugacio/fugacio/commit/2baf308c86a30bc48a08c37b69b05a9f91f103a9))

- Describe the open validation oracles that anchor correctness
  ([`ef79baf`](https://github.com/fugacio/fugacio/commit/ef79baf88f99637c4c82dbc9a81caa98cd867619))

- Replace em dashes with Chicago-style punctuation
  ([#12](https://github.com/fugacio/fugacio/pull/12),
  [`7dbfdc1`](https://github.com/fugacio/fugacio/commit/7dbfdc1916084599263b9df913682d48962361be))

### Features

- Add chemical reactions and reactors ([#4](https://github.com/fugacio/fugacio/pull/4),
  [`7370e65`](https://github.com/fugacio/fugacio/commit/7370e652de6961a4996abf0a328c79e09554f508))

- Add differentiable dynamics and process control layer
  ([#8](https://github.com/fugacio/fugacio/pull/8),
  [`06faf21`](https://github.com/fugacio/fugacio/commit/06faf21fda5a61df8e156b428f1683094dd49e03))

- Add differentiable heat integration and pinch analysis
  ([#9](https://github.com/fugacio/fugacio/pull/9),
  [`0cbe210`](https://github.com/fugacio/fugacio/commit/0cbe2105229b520552d31b6636b1a3e99e83c925))

- Add differentiable model predictive control and state estimation
  ([#10](https://github.com/fugacio/fugacio/pull/10),
  [`72bbc8b`](https://github.com/fugacio/fugacio/commit/72bbc8b06f26ade3f7ef58f86394ddb3529b32f5))

- Add differentiable optimization and an LLM-backed design copilot
  ([#5](https://github.com/fugacio/fugacio/pull/5),
  [`bb6510e`](https://github.com/fugacio/fugacio/commit/bb6510e255f563c03f987ce6ef7c2d11795cdd9d))

- Add differentiable PC-SAFT equation of state ([#13](https://github.com/fugacio/fugacio/pull/13),
  [`2bc963f`](https://github.com/fugacio/fugacio/commit/2bc963fc2e6e1cce3225486534be3877ead948c5))

- Add differentiable thermodynamics core with sim and copilot spikes
  ([#2](https://github.com/fugacio/fugacio/pull/2),
  [`4489985`](https://github.com/fugacio/fugacio/commit/448998563f0b432423c4e595a87bec182424f5aa))

- Add energy-aware differentiable flowsheet engine ([#3](https://github.com/fugacio/fugacio/pull/3),
  [`d129443`](https://github.com/fugacio/fugacio/commit/d129443a773a186f8c4c80fa9ac51b83ba429bd0))

- Add physical property foundation and oracle correctness harness
  ([#6](https://github.com/fugacio/fugacio/pull/6),
  [`ed8ab7d`](https://github.com/fugacio/fugacio/commit/ed8ab7d50829327a6ed04471f982132dab4741e7))

- Add reference Helmholtz EOS and steam tables ([#7](https://github.com/fugacio/fugacio/pull/7),
  [`84bab0e`](https://github.com/fugacio/fugacio/commit/84bab0e57e93f8f159474029aa0b0249932fe581))

- Scaffold differentiable thermo, sim, and copilot uv workspace
  ([`09c0e61`](https://github.com/fugacio/fugacio/commit/09c0e61c11cacaac7123477e01edde12e6d013d1))
