# Tools for format 0.2.0

- `ddd_h5.py`: NumPy/h5py reader (`Run`) and validator, with a JSON summary (`inspect`).
- `inspect_h5.py`: command-line inspector, for reports and for browsing a file. A port of
  DDJB `tools/scripts/h5/inspect_h5.py` built on `ddd_h5.Run`.

Neither tool executes embedded scripts, and neither converts units.

## Setup

Python 3.10 or later, from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r tools/requirements.txt
python -m unittest discover -s tools/tests -t tools -v
```

## Validate

```sh
python tools/ddd_h5.py validate examples/sparse_uniaxial.h5
python tools/ddd_h5.py validate --require-restart examples/sparse_uniaxial.h5
python tools/ddd_h5.py inspect examples/sparse_uniaxial.h5      # JSON summary
```

What is checked: [FORMAT.md](../schema/FORMAT.md#what-ddd_h5py-validate-checks) and
[RESTART.md](../schema/RESTART.md).

## Inspect

```sh
python tools/inspect_h5.py SIM.h5 -s              # short summary
python tools/inspect_h5.py SIM.h5 -S -p           # full report, with provenance and environment
python tools/inspect_h5.py SIM.h5 -t -m 20        # tree, up to 20 children per group
python tools/inspect_h5.py SIM.h5 jobs -at        # tree of jobs/ with every attr
python tools/inspect_h5.py SIM.h5 snap/latest -al # attrs and children of the last snapshot
python tools/inspect_h5.py SIM.h5 glo/raw -d      # print global_outputs/raw_table
python tools/inspect_h5.py SIM.h5 glo/raw -e -o raw_table.csv
```

Each part of PATH can be cut to a unique prefix (`glo/raw` is `/global_outputs/raw_table`).
`-e` writes a packed text file as it was, a prms group as JSON, or a table or array as CSV,
and never overwrites an existing file. Unlike DDJB's inspector, it doesn't export a snapshot
as an ExaDiS restart file; use DDJB `h5_to_restart.py` for that. The reports (`-s -S -p`)
need format 0.2.0 and stop with the upgrade hint on an older file; browsing a PATH works on
any HDF5 file.

## Read in Python

```python
import sys; sys.path.insert(0, "tools")
from ddd_h5 import Run

with Run("examples/sparse_uniaxial.h5") as run:
    print(run.steps)                    # from snapshots/index, in step order
    frame = run.snapshot(500)
    positions = frame["nodes"]["position"]          # units: run.units("snapshots")
    endpoints = frame["segments"][["node1_id", "node2_id"]]
    burgers = frame["segments"]["burgers_vector"]
    time = frame["header"]["tottime"]
    table = run.readouts()["raw_table"]  # resumed jobs' repeated rows dropped
    prms = run.prms(0)                   # job 0's parameters
    commits = run.provenance(0)          # repos, commits, dirty flags, diffs
    about = run.about()                  # title, summary, contributors, notes
```

Endpoint values are node IDs, not row indices. Files in older layouts (no `/about`) raise
`OldFormatError`; upgrade them with DDJB `tools/scripts/h5/maint/upgrade_h5.py`.
