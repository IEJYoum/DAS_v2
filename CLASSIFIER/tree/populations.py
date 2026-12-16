"""Population vocabulary, membership and per-model label projection. No model or image I/O.

A population is what a cell has been established to be.
  positive:  ID -> parent ID (CELL is the root). Siblings are disjoint, so the tree of
             positive populations is also the disjointness map used for projection.
  negative:  scoped residual, {"within": W, "excludes": [E, ...]}: in W and in none of E.
  non_cell:  outputs such as the legacy ARTIFACT that are not cell populations; never routed.
  not_affirmative: {population: note} for label classes that mean "could not resolve further",
             not "resolved as none of the siblings" (gating 'immune other'). Membership is the same;
             only label-compatible scoring reads it: such a label affirms just its parent.
Routing uses exact population IDs. Membership below is only for label projection and scoring.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

IN, OUT, UNKNOWN = 'in', 'out', 'unknown'


class Populations:
    def __init__(self, path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        spec = json.loads(raw)
        self.version, self.sha256 = spec['version'], hashlib.sha256(raw).hexdigest()
        self.parent = dict(spec['positive'])
        self.negative = {k: {'within': v['within'], 'excludes': sorted(v['excludes'])}
                         for k, v in spec.get('negative', {}).items()}
        self.non_cell = set(spec.get('non_cell', []))
        self.not_affirmative = dict(spec.get('not_affirmative', {}))
        roots = [k for k, v in self.parent.items() if v is None]
        if roots != ['CELL']:
            raise ValueError(f'{path}: exactly one positive root, CELL; found {roots}')
        ids = list(self.parent) + list(self.negative) + list(self.non_cell)
        if len(set(ids)) != len(ids):
            raise ValueError(f'{path}: population IDs repeat across positive/negative/non_cell')
        for child, parent in self.parent.items():
            if parent is not None and parent not in self.parent:
                raise ValueError(f'{path}: {child} within unknown positive population {parent}')
            seen = {child}
            while parent is not None:  # cycle check
                if parent in seen:
                    raise ValueError(f'{path}: cycle through {parent}')
                seen.add(parent)
                parent = self.parent[parent]
        for name, rule in self.negative.items():
            for ref in [rule['within'], *rule['excludes']]:
                if ref not in self.parent and ref not in self.negative:
                    raise ValueError(f'{path}: negative {name} references unknown population {ref}')
            if not rule['excludes']:
                raise ValueError(f'{path}: negative {name} excludes nothing')
        for name in self.not_affirmative:
            if self.parent.get(name) is None:
                raise ValueError(f'{path}: not_affirmative {name} must be a positive population with a parent')

    def known(self, name):
        return name in self.parent or name in self.negative or name in self.non_cell

    def ancestors(self, name):
        """Positive ancestors, nearest first, including name itself."""
        chain = []
        while name is not None:
            chain.append(name)
            name = self.parent[name]
        return chain

    def affirmed(self, concept):
        """What a label affirmatively says: its parent for a not-affirmative class, else itself."""
        return self.parent[concept] if concept in self.not_affirmative else concept

    def compatible(self, concept, call):
        """A call is compatible with a label unless it lies outside what the label affirms.

        Coarse labels count (MYELOID vs a CD4_T call is incompatible); not-affirmative labels affirm
        only their parent (an 'immune other' label is compatible with any immune call).
        """
        return self.relation(self.affirmed(concept), call) != OUT

    def relation(self, concept, population):
        """Is a cell known to be `concept` (positive) inside `population`? in / out / unknown.

        unknown: the concept is coarser than the population boundary (e.g. LYMPHOID vs T).
        """
        if concept not in self.parent:
            raise ValueError(f'Truth concept {concept!r} is not a positive population')
        if population in self.non_cell:
            return OUT
        if population in self.parent:
            if population in self.ancestors(concept):
                return IN
            return UNKNOWN if concept in self.ancestors(population) else OUT
        rule = self.negative[population]
        within = self.relation(concept, rule['within'])
        excluded = [self.relation(concept, e) for e in rule['excludes']]
        if within == OUT or IN in excluded:
            return OUT
        return IN if within == IN and all(r == OUT for r in excluded) else UNKNOWN


def read_label_map(path, populations):
    """Store file: source_label -> population (deepest known) or blank (dropped, with a note)."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {'source_label', 'population'} <= set(table) or table.source_label.duplicated().any():
        raise ValueError(f'{path}: needs unique source_label and a population column')
    mapping = {}
    for row in table.itertuples(index=False):
        if row.population and row.population not in populations.parent:
            raise ValueError(f'{path}: {row.source_label!r} -> unknown positive population {row.population!r}')
        mapping[row.source_label] = row.population or None
    return mapping


def project(spec, populations, label_map, counts):
    """Map every source label to one model output or to no supervision, with reasons.

    spec: applies_to, outputs (ordered population IDs), exclude {population: reason}.
    counts: DataFrame source_label x split (train/val/test) of labelled cells.
    A label inside applies_to must fall in exactly one output; otherwise it must be listed
    in exclude (by its population) or the projection stops. Outside applies_to is zero
    weight ("outside parent"). Returns (label_mapping, rows).
    """
    applies_to, outputs, exclude = spec['applies_to'], spec['outputs'], spec.get('exclude', {})
    for name in [applies_to, *outputs, *exclude]:
        if not populations.known(name):
            raise ValueError(f"{spec['id']}: unknown population {name!r}")
    unknown_labels = sorted(set(counts.index) - set(label_map))
    if unknown_labels:
        raise ValueError(f'Source labels missing from the label map: {unknown_labels}')
    mapping, rows, problems, used_exclusions = {}, [], [], set()
    for label in counts.index:
        concept = label_map[label]
        row = {'source_label': label, 'population': concept, **counts.loc[label].to_dict()}
        if concept is None:
            mapping[label], row['outcome'] = None, 'dropped by the store label map'
        else:
            scope = populations.relation(concept, applies_to)
            hits = [o for o in outputs if populations.relation(concept, o) == IN]
            unsure = [o for o in outputs if populations.relation(concept, o) == UNKNOWN]
            if scope == OUT:
                mapping[label], row['outcome'] = None, f'outside {applies_to} (zero weight)'
            elif concept in exclude:
                used_exclusions.add(concept)
                mapping[label], row['outcome'] = None, f'excluded: {exclude[concept]}'
            elif len(hits) > 1:
                raise ValueError(f"{spec['id']}: outputs {hits} overlap for {concept}; outputs must be disjoint")
            elif scope == IN and len(hits) == 1 and not unsure:
                mapping[label], row['outcome'] = hits[0], hits[0]
            else:
                problems.append(f'{label!r} ({concept}): scope {scope}, in {hits}, undecided {unsure}')
                continue
        rows.append(row)
    if problems:
        raise ValueError(f"{spec['id']}: labels inside {applies_to} that map to no single output; "
                         f"list their population in exclude with a reason, or fix outputs: {problems}")
    unused = sorted(set(exclude) - used_exclusions)
    if unused:
        raise ValueError(f"{spec['id']}: exclude lists populations with no labelled cells: {unused}")
    table = pd.DataFrame(rows)
    for output in outputs:
        for split in ('train', 'val', 'test'):
            if table.loc[table.outcome.eq(output), split].sum() == 0:
                raise ValueError(f"{spec['id']}: output {output} has no {split} cells")
    return mapping, table


def residual_contents(spec, table):
    """Per output: which source labels formed it, with counts (manifest documentation)."""
    result = {}
    for output in spec['outputs']:
        part = table.loc[table.outcome.eq(output)]
        result[output] = {r.source_label: {s: int(getattr(r, s)) for s in ('train', 'val', 'test')}
                          for r in part.itertuples(index=False)}
    return result
