# DDJB packed layout (format 0.2.0) for OpenDiS/ExaDiS runs

A proposal from one code, offered as input to the common format. Each file holds one
discrete dislocation dynamics simulation run with OpenDiS/ExaDiS. The layout is the one
the `ddtools` package of DislocationDynamicsJonBlack (DDJB) writes when it packs a run,
recorded in each file as `about/format_version = "0.2.0"`. Expect changes.

## In plain words

One HDF5 file per simulation, with four top-level groups:

- `snapshots/`: the dislocation network at saved steps. Each `step_<N>` holds the nodes
  (ID, position, constraint code), the segments (two node IDs, Burgers vector, slip-plane
  normal), the simulation cell and the rest of the ExaDiS restart header. `snapshots/index`
  lists the steps, and every frame carries a content hash (`snapshot_id`).
- `global_outputs/`: one row per output step (step, strain, stress, density, time, ...),
  arrays aligned with those rows, and a wall-clock timer.
- `jobs/`: each submission and resumption of the run, with its parameters, driver script,
  job log, the git commits (and diffs) of the code it ran, and its build and host. A sim
  started from another sim's frame names that frame in `jobs/parent`.
- `about/`: title, summary, contributors, notes.

Units are stated in the file (`units/` subgroups), not assumed. Lengths are in units of the
Burgers vector magnitude (`burgmag`).

Full description: [FORMAT.md](FORMAT.md). What can be checked about restarting a frame:
[RESTART.md](RESTART.md). Ideas left out and open conventions: [FUTURE.md](FUTURE.md).

## Core and provenance layer

The layout is larger than a minimal format. It can be read as two layers:

- **Core**: `snapshots/` and `global_outputs/` with their units. This is the part other codes
  would need to write to share dislocation networks and readouts.
- **Provenance layer**: `jobs/` and `about/`. It records what is needed to continue a stored
  frame in the exact code that produced it, and is what the restart-provenance check in
  [RESTART.md](RESTART.md) inspects. A minimal common format could make it optional.

## Known gaps

Relative to the scope of this repository:

- The header keys, the `constraints` codes and `burgmag` lengths are ExaDiS conventions.
- There is no explicit representation of junctions or line direction beyond segment endpoints.
- There is no MD/DXA mapping yet.
- The coordinate frame, whether the cell matrix `H` stores vectors as rows or columns, the
  Burgers-vector sign relative to segment direction, and how periodic segments are unwrapped
  are not yet stated in the file. [FUTURE.md](FUTURE.md) lists these.

DDJB `tools/ddtools/h5/__init__.py` is the attr-by-attr reference for this layout.

## Tools and example

[`tools/`](../tools/README.md) has a NumPy/h5py reader and validator (`ddd_h5.py`) and a
command-line inspector (`inspect_h5.py`). [`examples/`](../examples/README.md) has one small
run in this layout.

## Adding a run

Start with one small representative run before converting a large campaign.

1. Identify the simulator and exact code version, and list everything needed to resume
   one saved frame.
2. OpenDiS/ExaDiS runs: pack them with DDJB `tools/scripts/h5/pack_h5.py` (the job
   templates do this), so each job's provenance and environment are recorded at run time.
   Other codes: write a converter into this layout. Keep source precision and every header
   value, give each frame a `snapshot_id`, and record each job's inputs, code commits and
   environment under `jobs/job_<N>/`.
3. Describe the run in `/about`: title, summary, license and contributors (DDJB
   `setup_sim.py -a about.json`, or `tools/scripts/h5/maint/annotate_h5.py` afterwards).
4. Load the result with `tools/ddd_h5.py`. Check geometry and tensor conventions against
   the original simulator, including periodic segments and Burgers-vector signs.
5. Run `python tools/ddd_h5.py validate --require-restart your-run.h5`, and DDJB
   `verify_h5.py your-run.h5 -p parent.h5` if it has a parent. Review the physical meaning
   yourself; the validator can't check it.

## Licensing

Licenses for this proposal's code, specification and example data have not been chosen
yet. This repository's README intends GPL-3.0 for code and CC BY 4.0 for the specification
and example data; to be confirmed in the pull request.
