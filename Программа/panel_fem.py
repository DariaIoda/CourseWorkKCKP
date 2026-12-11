"""Линейная трёхмерная упругость. Учебный решатель Tet4.

Единицы СИ. Порядок деформаций: exx, eyy, ezz, gxy, gyz, gxz.
Порядок напряжений: sxx, syy, szz, txy, tyz, txz.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import warnings
from xml.etree.ElementTree import Element, SubElement, ElementTree

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

VERSION = "2.0"
MATERIAL_NAMES = ("outer_skin", "core", "inner_skin", "reinforcement")
SPLIT = np.array(((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
                  (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)))
EXTERNAL_COLUMNS = ("case_id", "node_id", "x_m", "y_m", "z_m",
                    "ux_m", "uy_m", "uz_m")


@dataclass(frozen=True)
class Parameters:
    width: float = 0.06
    height: float = 0.04
    curvature_radius: float = 0.0525
    latitude_deg: float = 32.0
    hole_radius: float = 0.008
    hole_x: float = 0.0
    hole_y: float = 0.02
    ring_width: float = 0.0025
    reinforced: bool = True
    outer_thickness: float = 0.001
    core_thickness: float = 0.004
    inner_thickness: float = 0.001
    skin_E: float = 2.0e11
    skin_nu: float = 0.3
    core_E: float = 5.0e7
    core_nu: float = 0.25
    ring_E: float = 2.0e11
    ring_nu: float = 0.3
    force_y: float = -500.0
    angular_divisions: int = 24
    radial_divisions: int = 4
    core_divisions: int = 2
    demonstration: bool = True
    geometry: str = "spherical_trapezoid_cylindrical_bore"

    @property
    def thickness(self):
        return self.outer_thickness + self.core_thickness + self.inner_thickness

    @property
    def case_id(self):
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]

    def validate(self):
        numeric = [f.name for f in fields(self)
                   if f.name not in ("reinforced", "demonstration", "geometry")]
        for name in numeric:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name}: требуется число.")
            if not math.isfinite(value):
                raise ValueError(f"{name}: требуется конечное число.")
        for name in ("width", "height", "hole_radius", "ring_width",
                     "outer_thickness", "core_thickness", "inner_thickness",
                     "skin_E", "core_E", "ring_E"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name}: значение должно быть положительным.")
        for name in ("skin_nu", "core_nu", "ring_nu"):
            if not -1 < getattr(self, name) <= 0.45:
                raise ValueError(f"{name}: для Tet4 допускается −1 < nu ≤ 0.45.")
        for name in ("reinforced", "demonstration"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name}: требуется true или false.")
        if self.geometry != "spherical_trapezoid_cylindrical_bore":
            raise ValueError("Ожидается геометрия версии 1.2: сферическая трапеция с цилиндрическим отверстием.")
        if self.curvature_radius < 0:
            raise ValueError("Радиус кривизны: 0 для плоской панели либо > 0.")
        if self.curvature_radius:
            r = self.curvature_radius
            center = math.radians(self.latitude_deg)
            if (r <= self.thickness / 2 or self.width / (2*r) > math.pi/3
                    or center-self.height/(2*r) < 0
                    or center+self.height/(2*r) >= math.radians(80)):
                raise ValueError("Нужны 0° ≤ нижняя широта < верхняя < 80°, половина угла по ширине ≤ 60°.")
            if abs(self.hole_x) > 1e-12 or abs(self.hole_y-self.height/2) > 1e-12:
                raise ValueError("Сферическая модель: ось отверстия проходит через центр параметрического участка.")
            _, outer = spherical_outline(self, np.linspace(0, 2*math.pi, 720, endpoint=False))
            if self.hole_radius+self.ring_width >= (r-self.thickness/2)*outer.min()*0.95:
                raise ValueError("Цилиндрическое отверстие с кольцом выходит к краю внутренней сферы.")
        clearance = min(self.width / 2 - abs(self.hole_x), self.hole_y,
                        self.height - self.hole_y)
        if self.hole_radius + self.ring_width >= clearance * 0.95:
            raise ValueError("Отверстие с кольцевой зоной должно находиться внутри панели.")
        for name, lo, hi in (("angular_divisions", 12, 80),
                             ("radial_divisions", 2, 10),
                             ("core_divisions", 1, 4)):
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name}: требуется целое число от {lo} до {hi}.")
        estimate = (self.angular_divisions + 4) * (self.radial_divisions + 1)
        estimate *= (self.core_divisions + 2) * 6
        if estimate > 22000:
            raise ValueError("Сетка превышает учебный предел 22 000 тетраэдров.")
        if self.force_y == 0:
            raise ValueError("Для расчёта задайте ненулевую силу.")
        return self

    def materials(self):
        return ((self.skin_E, self.skin_nu), (self.core_E, self.core_nu),
                (self.skin_E, self.skin_nu), (self.ring_E, self.ring_nu))


@dataclass
class Mesh:
    points: np.ndarray
    reference: np.ndarray
    tets: np.ndarray
    material: np.ndarray


@dataclass
class Result:
    parameters: Parameters
    mesh: Mesh
    displacement: np.ndarray
    stress: np.ndarray
    strain: np.ndarray
    volume: np.ndarray
    force: np.ndarray
    reactions: np.ndarray
    summary: dict


def load_parameters(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("JSON проекта должен содержать объект параметров.")
    allowed = {f.name for f in fields(Parameters)}
    extra = set(raw) - allowed
    if extra:
        raise ValueError("Неизвестные параметры: " + ", ".join(sorted(extra)))
    # Отсутствующие поля намеренно отклоняются: старый файл не дополняется новыми значениями без ведома пользователя.
    missing = allowed - set(raw)
    if missing:
        raise ValueError("Не заполнены параметры: " + ", ".join(sorted(missing)))
    return Parameters(**raw).validate()


def save_parameters(p, path):
    p.validate()
    Path(path).write_text(json.dumps(asdict(p), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def layer_coordinates(p):
    z0 = -p.thickness / 2
    z1 = z0 + p.inner_thickness
    z2 = z1 + p.core_thickness
    z = np.r_[z0, np.linspace(z1, z2, p.core_divisions + 1), z2 + p.outer_thickness]
    return z, [2] + [1] * p.core_divisions + [0]


def _orient_mesh(points, reference, tets, material):
    points = np.asarray(points, dtype=float)
    reference = np.asarray(reference, dtype=float)
    tets = np.asarray(tets, dtype=np.int64)
    material = np.asarray(material, dtype=np.int64)
    c = np.concatenate((np.ones((len(tets), 4, 1)), points[tets]), axis=2)
    determinants = np.linalg.det(c)
    if np.any(np.abs(determinants) < 1e-18):
        raise ValueError("Обнаружен вырожденный тетраэдр.")
    negative = determinants < 0
    first = tets[negative, 0].copy()
    tets[negative, 0] = tets[negative, 1]
    tets[negative, 1] = first
    if len(np.unique(tets)) != len(points):
        raise ValueError("В сетке обнаружены неиспользуемые узлы.")
    return Mesh(points, reference, tets, material)


def generate_mesh(p):
    """Согласованная O-сетка. В сфере цилиндрическая стенка отверстия."""
    p.validate()
    if p.curvature_radius:
        return generate_spherical_trapezoid(p)
    corners = [math.atan2(y - p.hole_y, x - p.hole_x) % (2 * math.pi)
               for x in (-p.width / 2, p.width / 2) for y in (0, p.height)]
    angles = sorted(set(round(v, 13) for v in
                        [*np.linspace(0, 2 * math.pi, p.angular_divisions, endpoint=False),
                         *corners]))
    na = len(angles)
    nr = p.radial_divisions + 2
    zlevels, layers = layer_coordinates(p)
    xy = []
    for k in range(nr):
        for a in angles:
            dx, dy = math.cos(a), math.sin(a)
            tx = ((p.width / 2 - p.hole_x) / dx if dx > 1e-12 else
                  (-p.width / 2 - p.hole_x) / dx if dx < -1e-12 else math.inf)
            ty = ((p.height - p.hole_y) / dy if dy > 1e-12 else
                  -p.hole_y / dy if dy < -1e-12 else math.inf)
            outer = min(tx, ty)
            if k == 0:
                r = p.hole_radius
            else:
                r = p.hole_radius + p.ring_width
                r += (outer - r) * (k - 1) / p.radial_divisions
            xy.append((p.hole_x + r * dx, p.hole_y + r * dy))
    reference = np.array([(x, y, z) for z in zlevels for x, y in xy])
    points = reference.copy()
    if p.curvature_radius:
        points = spherical_map(reference, p)
    tets, mids = [], []
    nplane = len(xy)
    for iz, layer in enumerate(layers):
        for k in range(nr - 1):
            for i in range(na):
                j = (i + 1) % na
                lower = np.array((k * na + i, (k + 1) * na + i,
                                  (k + 1) * na + j, k * na + j)) + iz * nplane
                hexahedron = np.r_[lower, lower + nplane]
                tets.extend(hexahedron[SPLIT])
                mid = 3 if layer == 1 and k == 0 and p.reinforced else layer
                mids.extend([mid] * 6)
    return _orient_mesh(points, reference, tets, mids)


def spherical_map(reference, p):
    """Подъём ортогональной XY-проекции на сферу радиуса R+z.

    XY не масштабируются по толщине, поэтому окружность XY образует цилиндр.
    """
    reference = np.asarray(reference, dtype=float)
    if p.curvature_radius == 0:
        return reference.copy()
    r = p.curvature_radius
    points = reference.copy()
    square = (r + reference[:, 2])**2 - reference[:, 0]**2 - (reference[:, 1]-p.height/2)**2
    if np.any(square <= 0):
        raise ValueError("Проекция вышла за видимую полусферу.")
    points[:, 2] = np.sqrt(square)-r
    return points


def angular_coordinates(directions, p):
    """Широта и долгота единичного направления в локальном базисе панели."""
    c = math.radians(p.latitude_deg)
    x, y, z = np.asarray(directions).T
    latitude = np.arcsin(np.clip(y*math.cos(c)+z*math.sin(c), -1, 1))
    longitude = np.arctan2(x, z*math.cos(c)-y*math.sin(c))
    return longitude, latitude


def spherical_outline(p, angles=None):
    """Луч из центра проекции до меридианов/параллелей; расстояние на единичной сфере."""
    r = p.curvature_radius
    c = math.radians(p.latitude_deg)
    low, high = c-p.height/(2*r), c+p.height/(2*r)
    half = p.width/(2*r)
    if angles is None:
        corners = []
        for longitude in (-half, half):
            for latitude in (low, high):
                x = math.cos(latitude)*math.sin(longitude)
                y = math.sin(latitude)*math.cos(c)-math.cos(latitude)*math.cos(longitude)*math.sin(c)
                corners.append(math.atan2(y, x) % (2*math.pi))
        angles = np.unique(np.round(np.r_[np.linspace(0, 2*math.pi, p.angular_divisions, endpoint=False),
                                         corners], 13))
    angles = np.asarray(angles)
    lo = np.zeros(len(angles))
    hi = np.full(len(angles), math.pi/2-1e-8)
    for _ in range(55):
        gamma = (lo+hi)/2
        xyz = np.c_[np.sin(gamma)*np.cos(angles), np.sin(gamma)*np.sin(angles), np.cos(gamma)]
        longitude, latitude = angular_coordinates(xyz, p)
        inside = (np.abs(longitude) <= half) & (latitude >= low) & (latitude <= high)
        lo = np.where(inside, gamma, lo)
        hi = np.where(inside, hi, gamma)
    return angles, np.sin((lo+hi)/2)


def generate_spherical_trapezoid(p):
    """Наружный контур радиальный; стенка отверстия и кольцо цилиндрические."""
    angles, outer_unit = spherical_outline(p)
    na, nr = len(angles), p.radial_divisions+2
    zlevels, layers = layer_coordinates(p)
    points, reference = [], []
    c = math.radians(p.latitude_deg)
    low = c-p.height/(2*p.curvature_radius)
    for z in zlevels:
        rho = p.curvature_radius+z
        for k in range(nr):
            t = np.full(na, p.hole_radius)
            if k:
                t += p.ring_width
                t += (rho*outer_unit-t)*(k-1)/p.radial_divisions
            projected = np.c_[t*np.cos(angles), p.height/2+t*np.sin(angles), np.full(na, z)]
            xyz = spherical_map(projected, p)
            direction = (xyz-[0, p.height/2, -p.curvature_radius])/rho
            longitude, latitude = angular_coordinates(direction, p)
            ref = np.c_[p.curvature_radius*longitude,
                        p.curvature_radius*(latitude-low), np.full(na, z)]
            points.extend(xyz)
            reference.extend(ref)
    tets, mids = [], []
    nplane = na*nr
    for iz, layer in enumerate(layers):
        for k in range(nr-1):
            for i in range(na):
                j = (i+1) % na
                lower = np.array((k*na+i, (k+1)*na+i, (k+1)*na+j, k*na+j))+iz*nplane
                tets.extend(np.r_[lower, lower+nplane][SPLIT])
                mids.extend([3 if layer == 1 and k == 0 and p.reinforced else layer]*6)
    return _orient_mesh(points, reference, tets, mids)


def generate_block(p, nx=2, ny=3):
    """Прямой многослойный брус без выреза для аналитического эталона."""
    p.validate()
    zs, layers = layer_coordinates(p)
    xs, ys = np.linspace(-p.width / 2, p.width / 2, nx + 1), np.linspace(0, p.height, ny + 1)
    points = np.array([(x, y, z) for z in zs for y in ys for x in xs])
    tets, mids = [], []
    nplane = (nx + 1) * (ny + 1)
    for iz, mid in enumerate(layers):
        for iy in range(ny):
            for ix in range(nx):
                a = iz * nplane + iy * (nx + 1) + ix
                lower = np.array((a, a + 1, a + nx + 2, a + nx + 1))
                tets.extend(np.r_[lower, lower + nplane][SPLIT])
                mids.extend([mid] * 6)
    return _orient_mesh(points, points.copy(), tets, mids)


def elasticity(E, nu):
    if not math.isfinite(E) or E <= 0 or not math.isfinite(nu) or not -1 < nu < 0.5:
        raise ValueError("Некорректные упругие константы.")
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    d = np.zeros((6, 6))
    d[:3, :3] = lam
    d[np.arange(3), np.arange(3)] += 2 * mu
    d[np.arange(3, 6), np.arange(3, 6)] = mu
    return d


def element_kinematics(points, tets):
    c = np.concatenate((np.ones((len(tets), 4, 1)), points[tets]), axis=2)
    determinant = np.linalg.det(c)
    if np.any(determinant <= 1e-18):
        raise ValueError("Объём элемента должен быть положительным.")
    gradients = np.linalg.inv(c)[:, 1:, :]
    b = np.zeros((len(tets), 6, 12))
    for i in range(4):
        dx, dy, dz = gradients[:, :, i].T
        b[:, 0, 3 * i] = dx
        b[:, 1, 3 * i + 1] = dy
        b[:, 2, 3 * i + 2] = dz
        b[:, 3, 3 * i] = dy
        b[:, 3, 3 * i + 1] = dx
        b[:, 4, 3 * i + 1] = dz
        b[:, 4, 3 * i + 2] = dy
        b[:, 5, 3 * i] = dz
        b[:, 5, 3 * i + 2] = dx
    return determinant / 6, b


def boundary_faces(tets):
    faces = np.concatenate([tets[:, f] for f in ((0, 1, 2), (0, 1, 3),
                                                (0, 2, 3), (1, 2, 3))])
    faces = np.sort(faces, axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Некорректная топология: грань принадлежит более чем двум элементам.")
    return unique[counts == 1]


def loading(mesh, p):
    faces = boundary_faces(mesh.tets)
    top = faces[np.all(np.isclose(mesh.reference[faces, 1], p.height, atol=1e-10, rtol=0), axis=1)]
    if not len(top):
        raise ValueError("Верхняя нагруженная поверхность пуста.")
    xyz = mesh.points[top]
    areas = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0],
                                    xyz[:, 2] - xyz[:, 0]), axis=1) / 2
    total_area = areas.sum()
    if total_area <= 0:
        raise ValueError("Нулевая площадь нагружаемой поверхности.")
    f = np.zeros((len(mesh.points), 3))
    np.add.at(f[:, 1], top.ravel(), np.repeat(p.force_y * areas / (3 * total_area), 3))
    bottom = np.flatnonzero(np.isclose(mesh.reference[:, 1], 0, atol=1e-10, rtol=0))
    if len(bottom) < 3:
        raise ValueError("Нижняя закреплённая поверхность пуста.")
    fixed = (3 * bottom[:, None] + np.arange(3)).ravel()
    return f.ravel(), fixed, float(total_area)


def solve(p, mesh=None, progress=None):
    p.validate()
    log = progress or (lambda text: None)
    if mesh is None:
        mesh = generate_mesh(p)
    log(f"Сетка: {len(mesh.points)} узлов, {len(mesh.tets)} элементов.")
    volume, b = element_kinematics(mesh.points, mesh.tets)
    matrices = np.array([elasticity(*m) for m in p.materials()])
    d = matrices[mesh.material]
    ke = np.einsum("eai,eab,ebj,e->eij", b, d, b, volume, optimize=True)
    dofs = (3 * mesh.tets[:, :, None] + np.arange(3)).reshape(-1, 12)
    row = np.broadcast_to(dofs[:, :, None], ke.shape).ravel()
    col = np.broadcast_to(dofs[:, None, :], ke.shape).ravel()
    size = len(mesh.points) * 3
    k = coo_matrix((ke.ravel(), (row, col)), shape=(size, size)).tocsr()
    f, fixed, top_area = loading(mesh, p)
    free = np.setdiff1d(np.arange(size), fixed)
    log(f"Решение системы: {len(free)} свободных степеней свободы.")
    u = np.zeros(size)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        u[free] = spsolve(k[free][:, free], f[free])
    if not np.all(np.isfinite(u)):
        raise ValueError("Решатель вернул нечисловые перемещения.")
    residual = k @ u - f
    reactions = np.zeros(size)
    reactions[fixed] = residual[fixed]
    force_norm = max(np.linalg.norm(f[free]), np.finfo(float).tiny)
    free_error = np.linalg.norm(residual[free]) / force_norm
    balance_vector = f.reshape(-1, 3).sum(axis=0) + reactions.reshape(-1, 3).sum(axis=0)
    balance = np.linalg.norm(balance_vector) / abs(p.force_y)
    energy = float(u @ (k @ u) / 2)
    work = float(u @ f / 2)
    if energy <= 0 or free_error > 1e-6 or balance > 1e-6:
        raise ValueError(f"Контроль решения не пройден: невязка={free_error:.3g}, баланс={balance:.3g}.")
    strain = np.einsum("eij,ej->ei", b, u[dofs])
    stress = np.einsum("eij,ej->ei", d, strain)
    vm = von_mises(stress)
    norms = np.linalg.norm(u.reshape(-1, 3), axis=1)
    layer_values = {}
    for mid, name in enumerate(MATERIAL_NAMES):
        selected = mesh.material == mid
        if selected.any():
            layer_values[name] = {
                "elements": int(selected.sum()), "volume_m3": float(volume[selected].sum()),
                "max_von_mises_Pa": float(vm[selected].max())}
    summary = {
        "program_version": VERSION, "case_id": p.case_id,
        "geometry": "flat" if p.curvature_radius == 0 else "spherical trapezoid with cylindrical bore",
        "bore_radius_m": p.hole_radius,
        "bore_axis": "local Z, normal to midsurface at parameter center",
        "reference_coordinates": "s=R*longitude, eta=R*(latitude-lower_latitude), z=radial offset",
        "sphere_center_m": [0.0, p.height / 2, -p.curvature_radius],
        "inner_radius_m": p.curvature_radius - p.thickness / 2 if p.curvature_radius else None,
        "outer_radius_m": p.curvature_radius + p.thickness / 2 if p.curvature_radius else None,
        "demonstration": p.demonstration, "solver": "Python linear elasticity Tet4",
        "nodes": len(mesh.points), "elements": len(mesh.tets), "free_dofs": len(free),
        "max_displacement_m": float(norms.max()), "max_node_id": int(norms.argmax()) + 1,
        "max_von_mises_Pa": float(vm.max()), "max_element_id": int(vm.argmax()) + 1,
        "force_y_N": float(f.reshape(-1, 3)[:, 1].sum()),
        "reaction_N": reactions.reshape(-1, 3).sum(axis=0).tolist(),
        "top_area_m2": top_area, "total_volume_m3": float(volume.sum()),
        "free_residual_relative": float(free_error), "force_balance_relative": float(balance),
        "strain_energy_J": energy, "half_external_work_J": work,
        "energy_error_relative": abs(energy - work) / energy,
        "layers": layer_values,
        "limitations": [
            "Демонстрационные параметры требуют согласования." if p.demonstration else
            "Статус исходных параметров задаётся пользователем.",
            "Линейная изотропная упругость, малые перемещения, идеальное сцепление.",
            "Tet4 требует отдельного исследования точности при изгибе.",
            "Разрушение, потеря устойчивости, контакт и расслоение не рассчитываются.",
            "Сравнение данного расчёта с внешним решателем выполняется по отдельному CSV."]}
    log(f"Готово: |u|max = {norms.max() * 1e3:.6g} мм.")
    return Result(p, mesh, u.reshape(-1, 3), stress, strain, volume,
                  f.reshape(-1, 3), reactions.reshape(-1, 3), summary)


def von_mises(stress):
    sx, sy, sz, xy, yz, xz = np.asarray(stress).T
    return np.sqrt(((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) / 2
                   + 3 * (xy ** 2 + yz ** 2 + xz ** 2))


def write_csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _vtu(result, path):
    mesh = result.mesh
    root = Element("VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian")
    piece = SubElement(SubElement(root, "UnstructuredGrid"), "Piece",
                       NumberOfPoints=str(len(mesh.points)), NumberOfCells=str(len(mesh.tets)))
    def data(parent, name, arr, kind="Float64", components=1):
        el = SubElement(parent, "DataArray", type=kind, Name=name, format="ascii",
                        NumberOfComponents=str(components))
        flat = np.asarray(arr).ravel()
        el.text = "\n" + " ".join(str(int(v)) if kind.startswith("Int") or kind == "UInt8"
                                  else f"{v:.12g}" for v in flat) + "\n"
    data(SubElement(piece, "Points"), "Points", mesh.points, components=3)
    cells = SubElement(piece, "Cells")
    connectivity = getattr(mesh, "tet10", mesh.tets)
    data(cells, "connectivity", connectivity, "Int64")
    data(cells, "offsets", np.arange(1, len(mesh.tets) + 1) * connectivity.shape[1], "Int64")
    data(cells, "types", np.full(len(mesh.tets), 24 if connectivity.shape[1]==10 else 10), "UInt8")
    pd = SubElement(piece, "PointData", Vectors="displacement_m")
    data(pd, "displacement_m", result.displacement, components=3)
    data(pd, "displacement_norm_m", np.linalg.norm(result.displacement, axis=1))
    cd = SubElement(piece, "CellData", Scalars="von_mises_Pa")
    data(cd, "von_mises_Pa", von_mises(result.stress))
    data(cd, "material_id", mesh.material, "Int64")
    data(cd, "stress_Pa", result.stress, components=6)
    data(cd, "strain", result.strain, components=6)
    ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def export_result(result, folder, comparison=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Экспорт в новую папку защищает предыдущий результат и внешний CSV.
    if any(folder.iterdir()):
        raise ValueError("Выберите пустую папку экспорта или создайте новую.")
    save_parameters(result.parameters, folder / "parameters.json")
    (folder / "summary.json").write_text(json.dumps(result.summary, ensure_ascii=False, indent=2,
                                                   allow_nan=False), encoding="utf-8")
    m = result.mesh
    connectivity = getattr(m, "tet10", m.tets)
    write_csv(folder / "nodes.csv",
              ["node_id", "x_m", "y_m", "z_m", "s_m", "reference_y_m", "thickness_z_m",
               "ux_m", "uy_m", "uz_m", "displacement_m", "fx_N", "fy_N", "fz_N",
               "rx_N", "ry_N", "rz_N"],
              ([i + 1, *xyz, *ref, *u, np.linalg.norm(u), *f, *r]
               for i, (xyz, ref, u, f, r) in enumerate(zip(m.points, m.reference,
                   result.displacement, result.force, result.reactions))))
    write_csv(folder / "elements.csv",
              ["element_id", *[f"n{i+1}" for i in range(connectivity.shape[1])], "material", "volume_m3",
               "sxx_Pa", "syy_Pa", "szz_Pa", "txy_Pa", "tyz_Pa", "txz_Pa",
               "exx", "eyy", "ezz", "gxy", "gyz", "gxz", "von_mises_Pa"],
              ([i + 1, *(tet + 1), MATERIAL_NAMES[mid], vol, *s, *e, vm]
               for i, (tet, mid, vol, s, e, vm) in enumerate(zip(connectivity, m.material,
                   result.volume, result.stress, result.strain, von_mises(result.stress)))))
    write_csv(folder / "external_template.csv", EXTERNAL_COLUMNS, [])
    _vtu(result, folder / "result.vtu")
    (folder / "README.txt").write_text(
        "Результат собственного Python-решателя, единицы СИ.\n"
        "parameters.json — полный проект; summary.json — контроль решения.\n"
        "nodes.csv — узлы и реакции; elements.csv — напряжения по элементам.\n"
        "result.vtu — объёмная сетка и поля, открывается в ParaView.\n"
        "external_template.csv — пустой шаблон независимых перемещений.\n"
        "Для сравнения нужны case_id, исходные ID и координаты совпадающих узлов.\n"
        "Экспорт не подтверждает верификацию в ANSYS.\n", encoding="utf-8")
    if comparison is not None:
        (folder / "comparison.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(folder.iterdir()) if p.is_file()}
    (folder / "manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return folder


def compare_external(result, path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(EXTERNAL_COLUMNS):
            raise ValueError("Ожидаются столбцы: " + ", ".join(EXTERNAL_COLUMNS))
        rows = list(reader)
    if len(rows) < 3:
        raise ValueError("Для сравнения требуется не менее трёх независимых узлов.")
    ids, external = [], []
    for row in rows:
        if row["case_id"] != result.parameters.case_id:
            raise ValueError("case_id внешнего расчёта не совпадает с текущим проектом.")
        try:
            node = int(row["node_id"]) - 1
            xyz = np.array([float(row[k]) for k in ("x_m", "y_m", "z_m")])
            u = np.array([float(row[k]) for k in ("ux_m", "uy_m", "uz_m")])
        except (ValueError, TypeError):
            raise ValueError("Некорректный номер узла или числовые значения.") from None
        if node in ids or not 0 <= node < len(result.mesh.points):
            raise ValueError("Повторяющийся или отсутствующий узел.")
        if not np.all(np.isfinite(np.r_[xyz, u])):
            raise ValueError("CSV содержит нечисловые значения.")
        if not np.allclose(xyz, result.mesh.points[node], atol=1e-8, rtol=0):
            raise ValueError("Координаты внешнего узла не совпадают.")
        ids.append(node)
        external.append(u)
    external = np.asarray(external)
    delta = result.displacement[ids] - external
    norm = float(np.linalg.norm(external))
    return {"case_id": result.parameters.case_id, "matched_nodes": len(ids),
            "max_difference_m": float(np.linalg.norm(delta, axis=1).max()),
            "relative_L2": float(np.linalg.norm(delta) / norm) if norm > 1e-15 else None,
            "note": "Сравнение только перечисленных узлов; происхождение CSV подтверждает пользователь."}


def main():
    parser = argparse.ArgumentParser(description="Сэндвич-панель — учебный Tet4 решатель")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Записать демонстрационные параметры")
    demo.add_argument("path")
    run = sub.add_parser("solve", help="Рассчитать и экспортировать проект")
    run.add_argument("project")
    run.add_argument("--out", required=True)
    run.add_argument("--compare")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            save_parameters(Parameters(), args.path)
        else:
            result = solve(load_parameters(args.project), progress=print)
            comparison = None
            if args.compare:
                comparison = compare_external(result, args.compare)
            export_result(result, args.out, comparison=comparison)
            if comparison is not None:
                print(json.dumps(comparison, ensure_ascii=False, indent=2))
            print(json.dumps(result.summary, ensure_ascii=False, indent=2))
    except (ValueError, OSError, MatrixRankWarning) as error:
        parser.exit(2, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
