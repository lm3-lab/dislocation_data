# Example: `sparse_uniaxial.h5`

One run in the [DDJB packed layout, format 0.2.0](../schema/README.md), 2 MB.

- **Code**: OpenDiS/ExaDiS, packed by DDJB `tools/scripts/h5/pack_h5.py` and stored exactly as
  packed. The code commits, build and machine of the run are recorded in `jobs/job_0/`.
- **Setup**: sparse dislocation loops in FCC Cu under uniaxial tension, strain direction
  [1 2 3], strain rate 100/s, up to 0.01% strain. Started from step 1000 of a relaxation sim
  (`jobs/parent`; that file isn't included).
- **Contents**: 101 complete network snapshots (steps 0 to 1000, every 10 steps), the
  stress–strain–density table, the timer, the embedded inputs, driver and job log.
- **Checksum**: `sha256sum -c SHA256SUMS`.

The file keeps the original job log, machine names, paths and the author's GitHub noreply
email as recorded at run time, for provenance.

Quick look:

```sh
python tools/inspect_h5.py examples/sparse_uniaxial.h5 -s
python tools/ddd_h5.py validate --require-restart examples/sparse_uniaxial.h5
```
