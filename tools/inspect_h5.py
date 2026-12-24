#!/usr/bin/env python
""" inspect_h5.py
Inspect format 0.2.0 HDF5 simulation files.

PATH (default /) names a group or dataset; each part of it can be cut to a
unique prefix (glo/raw is /global_outputs/raw_table). The views of PATH
(-l, -a, -t, -d, -e) combine: -al prints its attrs and children, -at its
tree with every attr. PATH alone lists a group or describes a dataset.
The reports (-s, -S, -p) read the file through ddd_h5.Run; the views of
PATH work on any HDF5 file.

Jon Black, Gemini, and Copilot
2026-07-17; Revised 2026-12-14; ported from DDJB onto ddd_h5 2026-12-24

Execution:
    $ python tools/inspect_h5.py SIM.h5 -s
    $ python tools/inspect_h5.py SIM.h5 -S -p
    $ python tools/inspect_h5.py SIM.h5 -t -m 20
    $ python tools/inspect_h5.py SIM.h5 jobs -at
    $ python tools/inspect_h5.py SIM.h5 snap/latest -al
    $ python tools/inspect_h5.py SIM.h5 glo/raw -d
    $ python tools/inspect_h5.py SIM.h5 glo/raw -e -o raw_table.csv
"""

import argparse
import csv
import json
import os
import sys

import h5py
import numpy as np

from ddd_h5 import (FILE_TYPE, FORMAT_VERSION, UPGRADE_HINT, OldFormatError,
                    Run, _repo, _tree)

# Where the environment came from when DDJB read it from a job's log
LOG_SOURCE = "log"
# Kokkos execution spaces, in the order DDJB lists them
KOKKOS_BACKENDS = ("CUDA", "HIP", "SYCL", "OPENMPTARGET", "OPENMP", "THREADS",
                   "HPX", "SERIAL")
# Repos listed first in the provenance report (others follow, by name)
REPO_ORDER = ("OpenDiS", "DislocationDynamicsJonBlack")
# Pack's bookkeeping attrs
SOURCE_PATH_ATTR = "_source_path"
JSON_KEYS_ATTR = "_json_keys"
PRMS_PACK_ATTRS = (SOURCE_PATH_ATTR, "source_path")


# --- browsing (from DDJB ddtools/h5/browse.py) ---------------------------

class PathError(LookupError):
    """ A path that names nothing in the file, or more than one thing """

def resolve_path(h5f, path):
    """ The absolute path in the open file h5f that path names. Each
    component of path (with or without a leading /) is a child's name, or
    the start of exactly one child's name. Soft links are followed, but the
    path keeps their names (e.g. /snapshots/latest).
    PathError if a component matches no child, or several
    """
    cur = "/"
    for part in (p for p in path.split("/") if p):
        grp = h5f.get(cur)
        if grp is None:
            raise PathError(f"{cur} is a dangling link")
        if not isinstance(grp, h5py.Group):
            raise PathError(f"{cur} is a dataset, with no child {part!r}")
        names = list(grp.keys())
        if part in names:
            match = part
        else:
            matches = [n for n in names if n.startswith(part)]
            if not matches:
                raise PathError(f"{cur} has no child {part!r} (its children: "
                                f"{', '.join(names) or 'none'})")
            if len(matches) > 1:
                raise PathError(f"{part!r} in {cur} could be any of: "
                                f"{', '.join(matches)}")
            match = matches[0]
        cur = cur.rstrip("/") + "/" + match
    if h5f.get(cur) is None:
        raise PathError(f"{cur} is a dangling link")
    return cur

def child_entries(grp):
    """ [(name, link target or None, object or None)] of the children of grp:
    a soft or external link gets its target (and its object, None for an
    external or dangling link), and anything else its object """
    out = []
    for name in grp:
        link = grp.get(name, getlink=True)
        if isinstance(link, h5py.SoftLink):
            out.append((name, link.path, grp.get(name)))
        elif isinstance(link, h5py.ExternalLink):
            out.append((name, f"{link.filename}:{link.path}", None))
        else:
            out.append((name, None, grp[name]))
    return out

def human_size(n):
    """ A byte count as e.g. 512 B, 4.1 kB, 2.3 MB """
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"

def is_text(ds):
    """ Whether ds is a scalar string dataset (e.g. a packed input file or
    log) """
    return ds.shape == () and h5py.check_string_dtype(ds.dtype) is not None

def dataset_summary(ds):
    """ Shape, dtype and size of ds, e.g. "(1181,) 41 fields 2.3 MB", or
    "text 4.1 kB" for a scalar string """
    if is_text(ds):
        return f"text {human_size(len(ds[()]))}"
    if ds.dtype.names:
        kind = f"{len(ds.dtype.names)} fields"
    elif h5py.check_string_dtype(ds.dtype) is not None:
        kind = "strings"
    else:
        kind = str(ds.dtype)
    return f"{ds.shape} {kind} {human_size(ds.id.get_storage_size())}"

def describe(name, target, obj):
    """ One line for a child (see child_entries): name/ (N items) for a
    group, name and dataset_summary for a dataset, name -> target for a
    link """
    if target is not None:
        return f"{name} -> {target}"
    if isinstance(obj, h5py.Group):
        n = len(obj)
        return f"{name.rstrip('/')}/ ({n} item{'' if n == 1 else 's'})"
    return f"{name} {dataset_summary(obj)}"

def _text(val):
    if isinstance(val, bytes):
        return val.decode(errors="replace")
    return str(val)

def short_value(val, full=False, width=100, n_items=6):
    """ An attr value as text. Unless full, on one line: an array as a list
    (of its first n_items and the count, if it has more), newlines as \\n,
    and text longer than width cut, with its length """
    if full:
        return _text(val)
    if isinstance(val, np.ndarray) and val.ndim:
        items = ", ".join(_text(v) for v in val.flat[:n_items])
        more = f", … ({val.size} items)" if val.size > n_items else ""
        orig = f"[{items}{more}]"
    else:
        orig = _text(val)
    text = orig.replace("\n", "\\n")
    if len(text) > width:
        return f"{text[:width]}… ({len(orig)} chars)"
    return text

def visible_attrs(obj, show_all=False):
    """ [(key, value)] of obj's attrs, without pack's bookkeeping attrs
    (named _*, e.g. _source_path) unless show_all """
    return [(k, v) for k, v in obj.attrs.items()
            if show_all or not k.startswith("_")]

def hidden_attrs(obj):
    """ The number of obj's _* attrs (see visible_attrs) """
    return sum(k.startswith("_") for k in obj.attrs)

def attr_lines(obj, indent="", full=False, show_all=False):
    """ Lines "@key: value" for obj's attrs (visible_attrs, short_value) """
    lines = []
    for key, val in visible_attrs(obj, show_all):
        text = short_value(val, full).replace("\n", "\n" + indent + "  ")
        lines.append(f"{indent}@{key}: {text}")
    return lines

def _more(indent, n):
    return f"{indent}... ({n} more items)"

def list_lines(grp, max_children=10):
    """ One line per child of grp (describe), the first max_children """
    entries = child_entries(grp)
    lines = [describe(*e) for e in entries[:max_children]]
    if len(entries) > max_children:
        lines.append(_more("", len(entries) - max_children))
    return lines

def tree_lines(obj, label=None, max_children=10, attrs=False, full=False,
               show_all=False, depth=0):
    """ Lines of the tree under obj (a group or dataset), labelled label
    (default: its name). Each group lists its first max_children children;
    links are shown, not followed. attrs: each object's attrs (attr_lines)
    under it """
    pad = "  " * depth
    lines = [pad + describe(obj.name if label is None else label, None, obj)]
    if attrs:
        lines += attr_lines(obj, pad + "    ", full, show_all)
    if isinstance(obj, h5py.Group):
        entries = child_entries(obj)
        for name, target, child in entries[:max_children]:
            if target is not None:
                lines.append(pad + "  " + describe(name, target, child))
            else:
                lines += tree_lines(child, name, max_children, attrs, full,
                                    show_all, depth + 1)
        if len(entries) > max_children:
            lines.append(_more(pad + "  ", len(entries) - max_children))
    return lines

def table_columns(data, name):
    """ [(column name, 1-D array)] of an array with a row per entry: a
    structured array's fields (a field with a shape splits into
    <field>_<i>[_<j>...]), or the columns of a plain array (1-D: one, named
    name; more: name_<i>[_<j>...]). ValueError for a scalar or object
    references """
    if data.ndim == 0:
        raise ValueError("a scalar isn't a table")
    def split(col, base):
        if col.ndim == 1:
            return [(base, col)]
        return [(f"{base}_{'_'.join(map(str, idx))}", col[(slice(None),) + idx])
                for idx in np.ndindex(col.shape[1:])]
    fields = data.dtype.names or (None,)
    cols = []
    for field in fields:
        col = data if field is None else data[field]
        if h5py.check_ref_dtype(col.dtype) is not None:
            raise ValueError(f"{field or name} holds object references")
        cols += split(col, name if field is None else field)
    return cols

def table_to_csv(ds, out):
    """ Write the dataset ds to the CSV file out, a column per table_columns
    entry (with a header row) and a row per entry. Numbers are written to
    full precision. Returns the number of rows. """
    cols = table_columns(ds[()], ds.name.split("/")[-1])
    with open(out, "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name for name, _ in cols])
        values = [[_text(v) if isinstance(v, bytes) else v
                   for v in col.tolist()] for _, col in cols]
        writer.writerows(zip(*values))
    return len(cols[0][1])


# --- reports ---------------------------------------------------------------

def recursive_read_attrs(grp, indent=0, show_all=False):
    """Recursively reconstructs and prints nested attribute groups, without
    pack's bookkeeping attrs (named _*, e.g. _source_path) unless show_all"""
    spacing = " " * indent
    for key, val in visible_attrs(grp, show_all):
        print(f"{spacing}{key}: {val}")

    for sub_name, sub_obj in grp.items():
        if isinstance(sub_obj, h5py.Group):
            print(f"\n{spacing}{sub_name}:")
            recursive_read_attrs(sub_obj, indent + 4, show_all)


def repo_line(name, info):
    """ One line describing a repo's provenance dict (Run.provenance) """
    parts = [f"{name}: {str(info.get('commit', '?'))[:12]}"]
    if "branch" in info:
        parts.append(f"on {info['branch']}")
    if info.get("dirty"):
        n_diff = len(str(info.get("diff", "")).splitlines())
        parts.append(f"dirty (+{n_diff} diff lines)")
    if info.get("untracked") is not None and len(info["untracked"]):
        parts.append(f"{len(info['untracked'])} untracked")
    if "url" in info:
        parts.append(str(info["url"]))
    if "error" in info:
        parts.append(f"ERROR: {info['error']}")
    return ", ".join(parts)

def repo_names(repos):
    """ The names of repos (a dict), REPO_ORDER first """
    return sorted(repos, key=lambda n: (REPO_ORDER.index(n) if n in REPO_ORDER
                                        else len(REPO_ORDER), n))

def kokkos_backends(build):
    """ The Kokkos execution spaces a build dict enables """
    enabled = set(build.get("Kokkos_ENABLE", []))
    return [b for b in KOKKOS_BACKENDS if b in enabled]

def env_lines(env):
    """ Lines summarizing a job's environment dict (Run.environment) """
    lines = []
    host = env.get("host", {})
    hw = []
    cpu = host.get("cpu", {})
    if cpu.get("Model name"):
        hw.append(f"CPU {cpu['Model name']}" + (f" x{cpu['CPU(s)']}"
                  if cpu.get("CPU(s)") else ""))
    for i, gpu in host.get("gpus", {}).items():
        if isinstance(gpu, dict):
            hw.append(f"GPU {i} {gpu.get('name', '?')} (driver "
                      f"{gpu.get('driver_version', '?')})")
    if hw:
        lines.append("; ".join(hw))
    slurm = env.get("slurm", {})
    alloc = [f"{label} {slurm[k]}" for k, label in
             [("SLURM_JOB_PARTITION", "partition"),
              ("SLURM_JOB_NODELIST", "nodes"),
              ("SLURM_CPUS_PER_TASK", "cpus/task"), ("SLURM_GPUS", "gpus")]
             if k in slurm]
    modules = env.get("runtime", {}).get("modules")
    if isinstance(modules, str):
        modules = [modules]
    if alloc or modules:
        lines.append(", ".join(alloc + ([f"modules {' '.join(modules)}"]
                                        if modules else [])))
    build = env.get("build", {})
    if any(k in build for k in ("cmake_cache", "CMAKE_BUILD_TYPE",
                                "Kokkos_ENABLE")):
        comp = " ".join(str(build[k]) for k in ("CXX_compiler_id",
                        "CXX_compiler_version") if k in build)
        # A build read from the log has no type, rather than an empty one
        btype = build.get("CMAKE_BUILD_TYPE") or \
                ("" if build.get("source") == LOG_SOURCE else "(no type)")
        parts = [f"build {btype}".strip()]
        if comp:
            parts.append(comp)
        if build.get("CUDA_VERSION"):
            parts.append(f"CUDA {build['CUDA_VERSION']}")
        if kokkos_backends(build):
            parts.append(f"Kokkos {','.join(kokkos_backends(build))}")
        arch = build.get("Kokkos_ARCH", [])
        if isinstance(arch, str):
            arch = [arch]
        if len(arch):
            parts.append(f"arch {','.join(arch)}")
        lines.append(", ".join(parts))
    gpus = host.get("gpus", {})
    # Sections read from the log (host/gpus: tagged on each GPU)
    gpu_log = isinstance(gpus, dict) and any(isinstance(g, dict) and
            g.get("source") == LOG_SOURCE for g in gpus.values())
    from_log = [name for name, is_log in
                [("cpu", cpu.get("source") == LOG_SOURCE), ("gpus", gpu_log),
                 ("runtime", env.get("runtime", {}).get("source") == LOG_SOURCE),
                 ("build", build.get("source") == LOG_SOURCE),
                 ("slurm id (its name)", slurm.get("source") == LOG_SOURCE)]
                if is_log]
    if from_log:
        lines.append(f"(read from the job's log: {', '.join(from_log)})")
    for name, section in [("host", host), ("cpu", cpu),
                          ("gpus", gpus), ("slurm", slurm),
                          ("runtime", env.get("runtime", {})),
                          ("build", build)]:
        if isinstance(section, dict) and "error" in section:
            lines.append(f"{name}: ERROR: {section['error']}")
    return lines

def provenance_report(run):
    """ Print the software provenance & environment of each job, and the
    pack's provenance """
    print("PROVENANCE")
    print("-" * 40)
    jobs = run.jobs()
    if not jobs:
        print("\tJobs: none recorded")
    for n in jobs:
        env = run.environment(n)
        host = env.get("host", {}).get("hostname")
        sid = env.get("slurm", {}).get("SLURM_JOB_ID")
        # When provenance was recorded (just before the driver ran)
        prov = run.file.get(f"jobs/job_{n}/provenance")
        utc = None if prov is None else prov.attrs.get("utc")
        where = ", ".join(f"{label} {_text(val)}" for label, val in
                          [("utc", utc), ("host", host),
                           ("SLURM job", sid)] if val is not None)
        print(f"\tjob_{n}" + (f": {where}" if where else ""))
        for line in env_lines(env):
            print(f"\t    {line}")
        repos = run.provenance(n)
        for name in repo_names(repos):
            print(f"\t    {repo_line(name, repos[name])}")
            subs = repos[name].get("submodules", {})
            for key in sorted(subs, key=lambda k: subs[k].get("path", k)):
                sub = subs[key]
                line = f"\t        {repo_line(sub.get('path', key), sub)}"
                if not sub.get("matches_gitlink", True):
                    line += "  WARNING: not at the superproject's gitlink"
                print(line)
    other = run.file.get("jobs/other")
    if other is not None:
        print(f"\tjobs/other: {len(other)} item{'s' * (len(other) != 1)} "
              "matching no job (inspect_h5.py SIM.h5 jobs/other -t)")
    pack = run.file.get("jobs/pack")
    if pack is None:
        print("\tPacked with: not recorded")
    else:
        repos = {k: _repo(v) for k, v in pack.items()
                 if isinstance(v, h5py.Group)}
        for name in repo_names(repos) or ["?"]:
            print(f"\tPacked with {repo_line(name, repos.get(name, {}))}")
        print(f"\t    at {pack.attrs.get('utc', '?')} on "
              f"{pack.attrs.get('host', '?')}")
    print("-" * 40)

def history_columns(run, names):
    """ The raw_table history (Run.readouts) columns names, each None if the
    table lacks it; all None if there's no raw_table """
    glo = run.file.get("global_outputs")
    if glo is None or "raw_table" not in glo:
        return [None] * len(names)
    table = run.readouts()["raw_table"]
    return [table[n] if n in (table.dtype.names or ()) else None
            for n in names]

def last_values_line(run):
    """ "last step N: strain ..., stress ..., density ..." from the
    raw_table's last row of history, or None if there's no raw_table """
    names = ["Strain", "Stress", "Density"]
    step, *vals = history_columns(run, ["Step"] + names)
    if step is None or not len(step):
        return None
    units = run.units("global_outputs")
    parts = [f"{n.lower()} {v[-1]:.4g}" + (f" {units[n]}" if units.get(n,
             "1") != "1" else "") for n, v in zip(names, vals) if v is not None]
    return f"last step {step[-1]}: " + ", ".join(parts)

def version_note(version):
    return "" if version == FORMAT_VERSION else \
        f" (current {FORMAT_VERSION}: {UPGRADE_HINT})"

def short_report(run):
    """ Print a summary of the sim in a few lines """
    print(f"{os.path.basename(run.file.filename)}:", end=" ")
    desc = run.about()
    if desc.get("file_type") != FILE_TYPE:
        print(f"not a packed sim (file_type {desc.get('file_type')!r})")
        return
    version = run.format_version
    print(f"{desc.get('title', '(no title)')}  (format {version}" +
          ("" if version == FORMAT_VERSION else ", old: upgrade it") + ")")
    sim_id = run.sim_id
    line = f"sim {run.sim_name}" + (f" ({sim_id[:7]})" if sim_id else "")
    parent = run.parent
    if parent:
        line += f", parent {parent.get('sim_name', '?')}" + \
                (f" ({parent['sim_id'][:7]})" if "sim_id" in parent else "") + \
                (f" at step {parent['step']}" if "step" in parent else "")
    print(line)
    jobs = list(run.jobs().values())
    resumed = [str(j.get("start_step", "?")) for j in jobs[1:]]
    print(f"jobs: {len(jobs)}" + (f" (resumed at step{'s' * (len(resumed) > 1)}"
          f" {', '.join(resumed)})" if resumed else ""))
    if 0 in run.jobs() and "inputs/prms" in run.file["jobs/job_0"]:
        prms = run.prms(0)
        parts = [f"{k} {json.dumps(prms[k])}" for k in
                 ("edir", "erate", "max_strain", "threshold_strain")
                 if k in prms]
        ic = prms.get("initial_condition")
        if isinstance(ic, dict) and "method" in ic:
            parts.append(f"IC {ic['method']}")
        # A resumption can change the prms; these are job 0's
        print("prms from job_0: " + ", ".join(parts))
    steps = run.steps if "snapshots/index" in run.file else []
    print(f"snapshots: {len(steps)}" + ("" if not steps else
          f", step {steps[0]}" if len(steps) == 1 else
          f", steps {steps[0]} – {steps[-1]}"))
    line = last_values_line(run)
    if line:
        print(line)
    if desc.get("notes"):
        print(f"notes: {len(desc['notes'])} (inspect_h5.py SIM.h5 "
              "about/notes -d)")

def long_report(run, show_all=False):
    print("SIM SUMMARY REPORT")
    desc = run.about()
    print(f"\tFile type: {desc.get('file_type', '(none)')}, format "
          f"{run.format_version}{version_note(run.format_version)}")
    if "title" in desc:
        print(f"\tTitle: {desc['title']}")
    if "summary" in desc:
        print(f"\tSummary: {desc['summary']}")
    if desc.get("notes"):
        print(f"\tNotes: {len(desc['notes'])} (inspect_h5.py SIM.h5 "
              "about/notes -d)")
    if run.sim_name is not None:
        print(f"\tSim name: {run.sim_name}")
    if run.sim_id is not None:
        print(f"\tSim ID (truncated): {run.sim_id[0:7]}")
    parent = run.parent or {}
    if "sim_id" in parent:
        print(f"\tParent ID (truncated): {parent['sim_id'][0:7]}")
    if "sim_name" in parent:
        print(f"\tParent name: {parent['sim_name']}")
    if "step" in parent:
        print(f"\tParent step: {parent['step']}")
    if "snapshot_id" in parent:
        print(f"\tParent snapshot ID (truncated): {parent['snapshot_id'][0:7]}")
    print("-" * 40)

    jobs = run.jobs()
    if len(jobs) > 1:
        print("JOBS (the original, then resumptions)")
        print("-" * 40)
        for n, job in jobs.items():
            print(f"\tjob_{n}: utc {job.get('utc', '-')}, start step "
                  f"{job.get('start_step', '?')}, raw_table row "
                  f"{job.get('raw_table_row', '?')}" +
                  (f", timer row {job['timer_row']}" if "timer_row" in job
                   else ""))
        print("-" * 40)

    print("SIM INPUT PARAMETERS" + (" (job_0)" if len(jobs) > 1 else ""))
    print("-" * 40)
    prms = run.file.get("jobs/job_0/inputs/prms")
    if isinstance(prms, h5py.Group):
        recursive_read_attrs(prms, indent=2, show_all=show_all)
    else:
        print("Error: no packed prms group found in jobs/job_0/inputs/.")

    print("\nDISLOCATION NETWORK SUMMARY")
    print("-" * 40)
    if "snapshots/index" in run.file:
        steps = run.steps
        if len(steps) == 0:
            print("No simulation snapshots found inside 'snapshots/' group.")
        else:
            print(f"Number of snapshots: {len(steps)}")
            for label, step in (("Initial", steps[0]), ("Final", steps[-1])):
                if label == "Final" and len(steps) == 1:
                    print("\n* Only one snapshot step exists in this file.")
                    break
                frame = run.snapshot(step)
                print(f"\n{label} Snapshot (step {step}):")
                print(f"  - Nodes:    {len(frame['nodes'])}")
                print(f"  - Segments: {len(frame['segments'])}")
    else:
        print("Error: 'snapshots/index' missing.")

    print("\nGLOBAL OUTPUTS SUMMARY")
    print("-" * 40)
    if "global_outputs" in run.file:
        # The history (rows a resumed job rewrote dropped); a column the
        # table lacks comes back as None
        time, dens, step = history_columns(run, ["Time", "Density", "Step"])
        if step is not None:
            print(f"Number of steps with data: {step.size}")
            print(f"Last step: {step[-1]}")
        if time is not None:
            print(f"\n  Final simulation time: {time[-1]} seconds")
        if dens is not None:
            print(f"  Initial dislocation density: {dens[0]:.5g}")
            print(f"  Final dislocation density: {dens[-1]:.5g}")
    else:
        print("Error: 'global_outputs' group missing")


# --- views of PATH -----------------------------------------------------------

def fail(msg):
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)

def print_attributes(obj, path, full=False, show_all=False):
    """ Print the attrs of a group or dataset """
    lines = attr_lines(obj, "  ", full, show_all)
    hidden = 0 if show_all else hidden_attrs(obj)
    note = f" ({hidden} _* attrs hidden; --all shows them)" if hidden else ""
    if not lines:
        print(f"No attributes on {path}{note}")
        return
    print(f"Attributes of {path}{note}:")
    for line in lines:
        print(line)

def print_dataset(obj, path):
    """ Print a dataset's shape, dtype and data """
    if not isinstance(obj, h5py.Dataset):
        fail(f"{path} is a group. Use -l to list its children.")
    print(f"Dataset {path}:")
    print(f"  Shape: {obj.shape}")
    print(f"  Datatype: {obj.dtype}")
    print("  Data:")
    data = obj[()]
    if is_text(obj):
        data = data.decode(errors="replace")
    print(data)

def is_snapshot(obj):
    """ Whether obj is a snapshot (a group with nodes and segments) """
    return isinstance(obj, h5py.Group) and "nodes" in obj and "segments" in obj

def is_dict_group(obj):
    """ Whether obj is a group packed from a dict (e.g. a prms group) """
    if not isinstance(obj, h5py.Group):
        return False
    src = _text(obj.attrs.get(SOURCE_PATH_ATTR, ""))
    name = obj.name.split("/")[-1]
    return name == "prms" or JSON_KEYS_ATTR in obj.attrs or src.endswith(".json")

def group_dict(grp):
    """ The dict packed in grp: attrs, subgroups as dicts, values stored as
    JSON (listed in _json_keys) decoded, without pack's attrs """
    def decode(d):
        for key in d.pop(JSON_KEYS_ATTR, []):
            d[key] = json.loads(d[key])
        for val in d.values():
            if isinstance(val, dict):
                decode(val)
        return d
    return decode(_tree(grp, skip=PRMS_PACK_ATTRS))

def default_out(obj, ext):
    """ The basename of obj's _source_path, else its name + ext """
    if SOURCE_PATH_ATTR in obj.attrs:
        return os.path.basename(_text(obj.attrs[SOURCE_PATH_ATTR]))
    return obj.name.split("/")[-1] + ext

def check_new(out):
    """ Fail if out exists (-e never overwrites) """
    if os.path.exists(out):
        fail(f"{out} exists; remove it or choose another name with -o.")

def extract(obj, path, out=None):
    """ Write obj to a file: a packed text file as it was, a prms (dict)
    group as JSON, a table or array as CSV """
    if is_snapshot(obj):
        fail(f"{path} is a snapshot: exporting one as an ExaDiS restart file "
             "is not supported here. Use DDJB tools/scripts/h5/h5_to_restart.py,"
             " or -e on its nodes or segments for CSV.")
    if isinstance(obj, h5py.Dataset) and is_text(obj):
        out = out or default_out(obj, ".txt")
        check_new(out)
        with open(out, "xb") as f_out:
            f_out.write(obj[()])
    elif is_dict_group(obj):
        out = out or default_out(obj, ".json")
        check_new(out)
        # Without pack's _source_path, so it can be used as a prms file
        with open(out, "x") as f_out:
            json.dump(group_dict(obj), f_out, indent="\t")
    elif isinstance(obj, h5py.Dataset):
        out = out or obj.name.split("/")[-1] + ".csv"
        check_new(out)
        try:
            n = table_to_csv(obj, out)
        except ValueError as e:
            os.remove(out)
            fail(f"can't write {path} as CSV: {e}")
        print(f"{n} rows written to {out}")
        return
    else:
        fail(f"can't extract {path}. -e writes a packed text file, a prms "
             "group (as JSON), or a table or array (as CSV).")
    print(f"{path} written to {out}")

def path_views(f, args):
    """ The views of args.path (-l -a -t -d -e) """
    try:
        path = resolve_path(f, args.path or "/")
    except PathError as e:
        fail(str(e))
    obj = f[path]
    is_group = isinstance(obj, h5py.Group)
    if not (args.list or args.attrs or args.tree or args.data or args.extract):
        # PATH alone: list a group, describe a dataset
        args.list = True
    if args.attrs and not args.tree:
        print_attributes(obj, path, args.full, args.all)
    if args.list:
        print(describe(path, None, obj))
        if is_group:
            for line in list_lines(obj, args.max_children):
                print("  " + line)
    if args.tree:
        for line in tree_lines(obj, path, args.max_children, args.attrs,
                               args.full, args.all):
            print(line)
    if args.data:
        print_dataset(obj, path)
    if args.extract:
        extract(obj, path, args.output)


# --- CLI ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect format 0.2.0 HDF5 simulation files. PATH "
        "(default /) names a group or dataset; each part of it can be cut to "
        "a unique prefix (glo/raw is /global_outputs/raw_table). The views of "
        "PATH (-l -a -t -d -e) combine, e.g. -al or -at. PATH with no view "
        "lists a group or describes a dataset."
    )
    parser.add_argument("filepath", help="Path to the HDF5 file to inspect")
    parser.add_argument("path", nargs="?", metavar="PATH", help="A group or "
            "dataset in the file, for -l -a -t -d -e (default: /)")
    parser.add_argument("-s", "--summary", action="store_true", help="Print a short summary of the sim")
    parser.add_argument("-S", "--long-summary", action="store_true", help="Print the full simulation summary report")
    parser.add_argument("-p", "--provenance", action="store_true", help="Print the software provenance & environment of each job, and the pack's provenance")
    parser.add_argument("-l", "--list", action="store_true", help="List the children of PATH")
    parser.add_argument("-a", "--attrs", action="store_true", help="Print the attributes of PATH (with -t: of everything in its tree)")
    parser.add_argument("-t", "--tree", action="store_true", help="Print the tree of groups and datasets under PATH")
    parser.add_argument("-d", "--data", action="store_true", help="Print the contents of the dataset PATH")
    parser.add_argument("-e", "--extract", action="store_true", help="Write PATH to a new file: a packed text file as it was, a prms group as JSON, a table or array as CSV")
    parser.add_argument("-o", "--output", metavar="OUT", help="The file -e writes, which must not exist (default: the packed file's name, or <name>.json/.csv, in the current directory)")
    parser.add_argument(
        "-m",
        "--max-children",
        type=int,
        default=10,
        help="Maximum number of items to display before truncating (default: %(default)s)",
    )
    parser.add_argument("-f", "--full", action="store_true", help="Print attr values in full, not cut to one line")
    parser.add_argument("--all", action="store_true", help="Also show pack's bookkeeping attrs (named _*, e.g. _source_path)")

    args = parser.parse_args()

    if not os.path.exists(args.filepath):
        print(f"Error: File '{args.filepath}' does not exist.", file=sys.stderr)
        sys.exit(1)

    # If no option was selected, print help
    if args.path is None and not (args.list or args.attrs or args.tree or
            args.data or args.extract or args.summary or args.long_summary or
            args.provenance):
        parser.print_help()
        sys.exit(1)

    return args

def reports(args):
    """ The reports (-s -S -p), through ddd_h5.Run """
    try:
        run = Run(args.filepath)
    except OldFormatError as e:
        fail(str(e))
    with run:
        if args.summary:
            short_report(run)
        if args.long_summary:
            long_report(run, args.all)
        if args.provenance:
            provenance_report(run)

def main():
    args = parse_args()
    if args.summary or args.long_summary or args.provenance:
        reports(args)
    if args.path is not None or args.list or args.attrs or args.tree \
            or args.data or args.extract:
        with h5py.File(args.filepath, "r") as f:
            path_views(f, args)

if __name__ == "__main__":
    main()
