"""Output: fields as XDMF + HDF5 or VTK XML (.vtu), diagnostics as JSON, and
provenance (deepearth version, git commit, PETSc version, the full resolved input)
in every file, so any output can be traced back to the run that made it.

XDMF files open in ParaView and VisIt (reader: "XDMF Reader").  Quadratic
cells are written as such (Triangle_6 / Quadrilateral_9, VTK quadratic
triangle / biquadratic quad), so P2/Q2 fields are shown at full order.

Distributed meshes are written in pieces, one per process and no process
gathers the mesh: every process writes its own cells to <name>_pNNNN.h5
(or <name>_<grid>_pNNNN.vtu), and process 0 writes the index that joins
them (<name>.xdmf: one spatial collection per grid; <name>_<grid>.pvtu).

Time-dependent models also write snapshots (<name>_<step>.xdmf/.h5 or
.vtu/.pvtu) and a time-series index that ParaView and VisIt open as one
animation: <name>_series.xdmf (an XDMF temporal collection) or
<name>_series.pvd.  The index lists every snapshot inline (no XInclude), and
<name>_series.json keeps the list so a restarted run extends it.
"""
import datetime
import json
import os
import platform
import subprocess
import sys

import numpy as np

XDMF_TOPOLOGY = {6: 'Triangle_6', 9: 'Quadrilateral_9', 8: 'Hexahedron'}
VTK_CELL = {6: 22, 9: 28, 8: 12}   # VTK_QUADRATIC_TRIANGLE, VTK_BIQUADRATIC_QUAD, VTK_HEXAHEDRON (3D: Q2 cells split in 8)


def _git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        r = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=here, capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return None
        commit = r.stdout.strip()
        d = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=here,
                           capture_output=True, text=True, timeout=5)
        return commit + ('-dirty' if d.stdout.strip() else '')
    except (OSError, subprocess.SubprocessError):
        return None


def provenance(cfg, argv=None):
    """Where a result came from: code versions, time, command and full input."""
    from . import __version__
    from petsc4py import PETSc
    v = PETSc.Sys.getVersion()
    return {
        'deepearth_version': __version__,
        'deepearth_git_commit': _git_commit(),
        'petsc_version': '.'.join(map(str, v)),
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
        'processes': PETSc.COMM_WORLD.getSize(),
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'command': ' '.join(sys.argv if argv is None else argv),
        'input': cfg,
    }


def _vec3(a, depth_down=False):
    """2D vectors -> 3 components (ParaView expects 3 for glyphs and streamlines);
    the vertical component flips with the coordinates of depth-down grids."""
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 2:
        return np.column_stack([a[:, 0], -a[:, 1] if depth_down else a[:, 1], np.zeros(len(a))])
    return a


def _coords3(grid):
    """Mesh coordinates as 3D points.  Depth-positive-down models
    (kinematic_slab) are written with y = -depth, so the surface is on top."""
    x = grid.mesh.x
    if x.shape[1] == 3:
        return np.asarray(x, float)
    y = -x[:, 1] if grid.depth_down else x[:, 1]
    return np.column_stack([x[:, 0], y, np.zeros(len(x))])


def _xdmf_grid(g, h5base, ne, nn, gname=None):
    """XDMF <Grid> lines for one grid stored in h5base:/<g.name>/..."""
    npc = g.mesh.cells.shape[1]
    lines = [f'      <Grid Name="{gname or g.name}" GridType="Uniform">',
             f'        <Topology TopologyType="{XDMF_TOPOLOGY[npc]}" NumberOfElements="{ne}">',
             f'          <DataItem Dimensions="{ne} {npc}" NumberType="Int" Precision="8" Format="HDF">'
             f'{h5base}:/{g.name}/topology</DataItem>', '        </Topology>',
             '        <Geometry GeometryType="XYZ">',
             f'          <DataItem Dimensions="{nn} 3" NumberType="Float" Precision="8" Format="HDF">'
             f'{h5base}:/{g.name}/geometry</DataItem>', '        </Geometry>']
    for center, data, n in (('Node', g.point_data, nn), ('Cell', g.cell_data, ne)):
        folder = 'point' if center == 'Node' else 'cell'
        for k, v in data.items():
            v = _vec3(v, g.depth_down) if center == 'Node' else np.asarray(v)
            vec = v.ndim == 2
            dims = f'{n} 3' if vec else f'{n}'
            nt, prec = ('Int', 8) if np.issubdtype(v.dtype, np.integer) else ('Float', 8)
            lines += [f'        <Attribute Name="{k}" AttributeType="{"Vector" if vec else "Scalar"}" '
                      f'Center="{center}">',
                      f'          <DataItem Dimensions="{dims}" NumberType="{nt}" Precision="{prec}" '
                      f'Format="HDF">{h5base}:/{g.name}/{folder}/{k}</DataItem>', '        </Attribute>']
    lines.append('      </Grid>')
    return lines


def write_xdmf(path, grids, prov, index=True):
    """One HDF5 file with every grid's mesh and fields, plus an XDMF index
    (``index=False``: the HDF5 file only)."""
    return _write_xdmf(path, grids, prov, index)[0]


def _write_xdmf(path, grids, prov, index=True):
    """write_xdmf; also returns the XDMF <Grid> lines (for a series index)."""
    import h5py
    h5name = os.path.splitext(path)[0] + '.h5'
    with h5py.File(h5name, 'w') as h5:
        h5.attrs['provenance'] = json.dumps(prov)
        for g in grids:
            G = h5.create_group(g.name)
            G.create_dataset('geometry', data=_coords3(g))
            G.create_dataset('topology', data=np.asarray(g.mesh.cells, np.int64))
            for k, v in g.point_data.items():
                G.create_dataset(f'point/{k}', data=_vec3(v, g.depth_down))
            for k, v in g.cell_data.items():
                G.create_dataset(f'cell/{k}', data=np.asarray(v))
    if not index:
        return [h5name], None
    h5base = os.path.basename(h5name)
    inner = []
    for g in grids:
        inner += _xdmf_grid(g, h5base, g.mesh.cells.shape[0], g.mesh.nn)
    _write_xdmf_file(path, inner, prov)
    return [path, h5name], inner


def _write_xdmf_file(path, inner, prov):
    """An XDMF file with one spatial collection of the given <Grid> lines."""
    lines = ['<?xml version="1.0" ?>', '<Xdmf Version="3.0">', '  <Domain>',
             '    <Information Name="provenance"><![CDATA[' + json.dumps(prov) + ']]></Information>',
             '    <Grid Name="deepearth" GridType="Collection" CollectionType="Spatial">']
    lines += inner + ['    </Grid>', '  </Domain>', '</Xdmf>', '']
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def _vtk_array(name, v, ncomp=1):
    v = np.asarray(v)
    t = 'Int64' if np.issubdtype(v.dtype, np.integer) else 'Float64'
    body = ' '.join(repr(x) for x in v.ravel().tolist())
    return (f'        <DataArray type="{t}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">'
            f'{body}</DataArray>')


def write_vtu(path, grid, prov):
    """One grid as a VTK XML unstructured grid (ascii; no extra dependency)."""
    m = grid.mesh
    ne, npc = m.cells.shape
    lines = ['<?xml version="1.0"?>',
             '<!-- DeepEarth provenance: ' + json.dumps(prov).replace('--', '- -') + ' -->',
             '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">',
             '  <UnstructuredGrid>', f'    <Piece NumberOfPoints="{m.nn}" NumberOfCells="{ne}">',
             '      <Points>', _vtk_array('Points', _coords3(grid), 3), '      </Points>',
             '      <Cells>', _vtk_array('connectivity', np.asarray(m.cells, np.int64)),
             _vtk_array('offsets', np.arange(1, ne + 1, dtype=np.int64) * npc),
             _vtk_array('types', np.full(ne, VTK_CELL[npc], np.int64)), '      </Cells>', '      <PointData>']
    for k, v in grid.point_data.items():
        v = _vec3(v, grid.depth_down)
        lines.append(_vtk_array(k, v, 3 if v.ndim == 2 else 1))
    lines.append('      </PointData>')
    lines.append('      <CellData>')
    for k, v in grid.cell_data.items():
        lines.append(_vtk_array(k, v))
    lines += ['      </CellData>', '    </Piece>', '  </UnstructuredGrid>', '</VTKFile>', '']
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    return [path]


def _piece(g):
    """The part of a distributed grid this process writes: its owned cells
    and the nodes they use, renumbered."""
    from .models import Grid
    own = np.asarray(g.owned_cells, bool)
    cells = np.asarray(g.mesh.cells)[own]
    used = np.unique(cells)
    new = np.full(g.mesh.nn, -1, np.int64)
    new[used] = np.arange(len(used))

    class _M:
        pass
    m = _M()
    m.x, m.cells, m.nn = g.mesh.x[used], new[cells], len(used)
    pd = {k: np.asarray(v)[used] for k, v in g.point_data.items()}
    cd = {k: np.asarray(v)[own] for k, v in g.cell_data.items()}
    return Grid(g.name, m, pd, cd, g.depth_down)


def _write_pieces(d, name, fmt, grids, prov, comm):
    """Every process writes its piece of every grid; process 0 writes the index."""
    from .distributed import allreduce_sum
    rank, size = comm.getRank(), comm.getSize()
    pieces = [_piece(g) for g in grids]
    counts = np.zeros((len(grids), size, 2))
    for i, g in enumerate(pieces):
        counts[i, rank] = g.mesh.cells.shape[0], g.mesh.nn
    counts = allreduce_sum(counts.ravel(), comm).reshape(counts.shape).astype(np.int64)
    files, inner = [], None
    if fmt == 'xdmf':
        h5 = os.path.join(d, f'{name}_p{rank:04d}.h5')
        write_xdmf(h5[:-3] + '.xdmf', [g for g in pieces if g.mesh.cells.shape[0]], prov, index=False)
        files.append(h5)
        if rank == 0:
            path, inner = _xdmf_index(os.path.join(d, name + '.xdmf'), name, pieces, counts, prov)
            files.append(path)
    else:
        for i, g in enumerate(pieces):
            if g.mesh.cells.shape[0]:
                files += write_vtu(os.path.join(d, f'{name}_{g.name}_p{rank:04d}.vtu'), g, prov)
            if rank == 0:
                files.append(_pvtu(os.path.join(d, f'{name}_{g.name}.pvtu'), name, g, counts[i], prov))
    return files, inner


def _xdmf_index(path, name, pieces, counts, prov):
    lines = []
    for i, g in enumerate(pieces):
        lines.append(f'      <Grid Name="{g.name}" GridType="Collection" CollectionType="Spatial">')
        for r, (ne, nn) in enumerate(counts[i]):
            if ne:
                lines += ['  ' + l for l in _xdmf_grid(g, f'{name}_p{r:04d}.h5', ne, nn, f'{g.name}_p{r:04d}')]
        lines.append('      </Grid>')
    _write_xdmf_file(path, lines, prov)
    return path, lines


def _pvtu(path, name, g, counts, prov):
    def decl(tag, data, center):
        out = [f'    <{tag}>']
        for k, v in data.items():
            v = _vec3(v, g.depth_down) if center else np.asarray(v)
            t = 'Int64' if np.issubdtype(v.dtype, np.integer) else 'Float64'
            out.append(f'      <PDataArray type="{t}" Name="{k}" NumberOfComponents="{3 if v.ndim == 2 else 1}"/>')
        return out + [f'    </{tag}>']
    lines = ['<?xml version="1.0"?>',
             '<!-- DeepEarth provenance: ' + json.dumps(prov).replace('--', '- -') + ' -->',
             '<VTKFile type="PUnstructuredGrid" version="1.0" byte_order="LittleEndian">',
             '  <PUnstructuredGrid GhostLevel="0">',
             '    <PPoints>', '      <PDataArray type="Float64" Name="Points" NumberOfComponents="3"/>',
             '    </PPoints>']
    lines += decl('PPointData', g.point_data, True) + decl('PCellData', g.cell_data, False)
    for r, (ne, _) in enumerate(counts):
        if ne:
            lines.append(f'    <Piece Source="{name}_{g.name}_p{r:04d}.vtu"/>')
    lines += ['  </PUnstructuredGrid>', '</VTKFile>', '']
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    return path


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def write_fields(d, name, fmt, grids, prov, comm):
    """Write the fields of ``grids`` as <d>/<name>... (in pieces when the
    grids are distributed).  Returns (files of this process, index entry):
    the entry (process 0 only) describes the files for a time-series index."""
    pieces = comm.getSize() > 1 and any(g.owned_cells is not None for g in grids)
    rank = comm.getRank()
    if fmt == 'none':
        return [], None
    if pieces:
        files, inner = _write_pieces(d, name, fmt, grids, prov, comm)
        if rank != 0:
            return files, None
        if fmt == 'xdmf':
            return files, {'xdmf': inner}
        return files, {'vtu': [f'{name}_{g.name}.pvtu' for g in grids]}
    if rank != 0:
        return [], None
    if fmt == 'xdmf':
        files, inner = _write_xdmf(os.path.join(d, name + '.xdmf'), grids, prov)
        return files, {'xdmf': inner}
    files = []
    for g in grids:
        files += write_vtu(os.path.join(d, f'{name}_{g.name}.vtu'), g, prov)
    return files, {'vtu': [f'{name}_{g.name}.vtu' for g in grids]}


class SeriesWriter:
    """Snapshots of a time-dependent run and their time-series index
    (<name>_series.xdmf or .pvd, plus <name>_series.json).  ``start_step``:
    on a restart, snapshots after this step (from the interrupted run) are
    dropped from the index."""

    def __init__(self, cfg, argv=None, start_step=None):
        from petsc4py import PETSc
        self.comm = PETSc.COMM_WORLD
        self.cfg, self.fmt = cfg, cfg['output']['format']
        self.d = cfg['output']['directory']
        self.name = cfg['name'] or cfg['model']
        self.prov = _jsonable(provenance(cfg, argv))
        self.entries = []
        self.index_json = os.path.join(self.d, self.name + '_series.json')
        if self.comm.getRank() == 0:
            os.makedirs(self.d, exist_ok=True)
            if start_step is not None and os.path.exists(self.index_json):
                with open(self.index_json) as f:
                    self.entries = [e for e in json.load(f) if e['step'] <= start_step]
        self.comm.barrier()

    def write(self, grids, step, time):
        """Write one snapshot and update the index; returns this process's files."""
        if self.fmt == 'none':
            return []
        name = f'{self.name}_{step:06d}'
        files, entry = write_fields(self.d, name, self.fmt, grids, self.prov, self.comm)
        if self.comm.getRank() == 0:
            self.entries = [e for e in self.entries if e['step'] != step]
            self.entries.append(dict(entry, step=int(step), time=float(time)))
            files += self._index()
        return files

    def _index(self):
        with open(self.index_json + '.tmp', 'w') as f:
            json.dump(self.entries, f)
        os.replace(self.index_json + '.tmp', self.index_json)
        if self.fmt == 'xdmf':
            path = os.path.join(self.d, self.name + '_series.xdmf')
            lines = ['<?xml version="1.0" ?>', '<Xdmf Version="3.0">', '  <Domain>',
                     '    <Information Name="provenance"><![CDATA[' + json.dumps(self.prov) + ']]></Information>',
                     '    <Grid Name="series" GridType="Collection" CollectionType="Temporal">']
            for e in self.entries:
                lines += [f'    <Grid Name="step_{e["step"]:06d}" GridType="Collection" CollectionType="Spatial">',
                          f'      <Time Value="{e["time"]!r}"/>']
                lines += ['  ' + l for l in e['xdmf']] + ['    </Grid>']
            lines += ['    </Grid>', '  </Domain>', '</Xdmf>', '']
        else:
            path = os.path.join(self.d, self.name + '_series.pvd')
            lines = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', '  <Collection>']
            for e in self.entries:
                lines += [f'    <DataSet timestep="{e["time"]!r}" part="{k}" file="{fn}"/>'
                          for k, fn in enumerate(e['vtu'])]
            lines += ['  </Collection>', '</VTKFile>', '']
        with open(path + '.tmp', 'w') as f:
            f.write('\n'.join(lines))
        os.replace(path + '.tmp', path)
        return [path, self.index_json]


def write(result, cfg, argv=None):
    """Write fields, diagnostics and the resolved input; returns the file list
    (of this process).  Call it on every process: replicated results are
    written by process 0, distributed grids by every process (in pieces)."""
    from petsc4py import PETSc
    import yaml
    comm = PETSc.COMM_WORLD
    out = cfg['output']
    d = out['directory']
    name = cfg['name'] or cfg['model']
    if comm.getRank() == 0:
        os.makedirs(d, exist_ok=True)
    comm.barrier()
    prov = _jsonable(provenance(cfg, argv))
    files = write_fields(d, name, out['format'], result.grids, prov, comm)[0]
    if comm.getRank() != 0:
        return files
    diag = os.path.join(d, name + '_diagnostics.json')
    with open(diag, 'w') as f:
        json.dump({'diagnostics': _jsonable(result.diagnostics), 'provenance': prov}, f, indent=1)
    files.append(diag)
    inp = os.path.join(d, name + '_input.yaml')
    with open(inp, 'w') as f:
        f.write(f'# Full input of run {name!r}, defaults filled in (deepearth {prov["deepearth_version"]}, '
                f'{prov["created_utc"]}). Rerun with: deepearth run {inp}\n')
        yaml.safe_dump(_jsonable(cfg), f, sort_keys=False)
    files.append(inp)
    return files
