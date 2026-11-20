# Dislocation data and metadata

A shared space for agreeing on a **minimal, common data and metadata format for dislocation output** from discrete dislocation dynamics (DDD) and molecular dynamics (MD, with dislocation extraction by DXA).

The initiative is based on a first meeting during the MMM12 conference in 2026.

> **Status: early draft.** There is no agreed format yet. Everything here is a proposal until it is merged into `main` and tagged with a version.

## Purpose

Different codes and groups store dislocation data in different ways. This repository is where we collect the current formats and converge on the smallest format that works for everyone.

The format should cover:

- **Geometry:** nodes/points, segments, and junctions of the dislocation network
- **Segment attributes:** for example Burgers vector and line direction
- **Simulation metadata:** loading conditions, crystallographic orientation, material, temperature, box size, code and version, and similar parameters
- **Time/step information** for trajectories

Out of scope for now: analysis of the data (graphs, avalanches, prediction) and any particular software framework but might come in the future. We also aim for this format to be such that, in principle, the data can also be read in again by different simulation codes.

## How to contribute

The proposed workflow is branch-based. Every contributor proposes their own format on their own branch, and we compare and merge toward a common one once we have input from a first round of people.

1. **Create a branch** from `main`, named `<contributor>/<short-description>`, for example `jdoe/ddd-codeX-schema`.
2. **Add your current schema** in a `schema/` folder on that branch. Any machine-readable or documented form is fine (JSON Schema, YAML, HDF5 layout description, a text file). Add a short `schema/README.md` that explains it in plain words.
3. **Add example data** in an `examples/` folder: one or a few small files (ideally below a few MB) that follow your schema, plus a note on how they were produced (code, version, setup). Please do not commit large datasets; link to them instead.
4. **Open a pull request** against `main` as soon as the branch is readable. A PR here is a discussion starting point, not a request to merge immediately. Mark it as a draft if it is still changing.
5. **Discuss in the PR and in issues.**
   - Use PR comments for questions about one specific proposal.
   - Use issues for questions that concern all proposals, for example "how do we represent junctions?" or "which units?". Use one issue per topic, and give it a short, specific title.
6. **Converge.** Open questions are settled in issues. The agreed result is written into a common schema in `schema/` on `main` through a PR that references the issues it resolves.
7. **Version.** Once a common format is stable enough to use, we tag it (for example `v0.1.0`). Changes after that follow semantic versioning: breaking changes increase the major version, backward-compatible additions the minor version. Before `v1.0.0`, minor versions may still contain breaking changes.

### Conventions

- Use SI units or state units explicitly in the schema. Document coordinate conventions (box, periodic boundaries, orientation) in the metadata.
- Keep PRs focused on one proposal or one topic.
- Be specific and constructive in review: say what is unclear and, if possible, suggest an alternative.
- Do not commit credentials or unpublished data you are not allowed to share.

## Repository layout (planned)

```
schema/      common schema on main; contributor schemas on their branches
examples/    small example files following the schema
LICENSE      GPL-3.0
```

The layout will be filled in as the first proposals arrive.

## License

- Any **code** (converters, validators) is released under the GNU General Public License v3.0, see [`LICENSE`](LICENSE).
- The **schema/specification and example data** are intended to be released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is not final and will be confirmed with the contributors before the first release. Please only add data you have the right to share under these terms.

## Contact

Markus Stricker, Interdisciplinary Centre for Advanced Materials Simulation (ICAMS), Ruhr University Bochum, Germany. For now, please open an issue for anything related to this repository.
