"""Физические и файловые проверки учебного решателя. python -m unittest -v"""
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

import numpy as np

from panel_fem import (EXTERNAL_COLUMNS, Parameters, boundary_faces, compare_external,
                       elasticity, element_kinematics, export_result, generate_block,
                       generate_mesh, load_parameters, loading, save_parameters, solve,
                       von_mises, write_csv, spherical_map, spherical_outline, angular_coordinates)


class ElementTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        self.tets = np.array([[0, 1, 2, 3]])

    def test_volume_and_affine_patch(self):
        volume, b = element_kinematics(self.points, self.tets)
        self.assertAlmostEqual(volume[0], 1 / 6)
        gradient = np.array([[0.1, 0.2, 0.3], [0.4, -0.2, 0.5], [0.6, 0.7, 0.8]])
        u = self.points @ gradient.T + [7, -2, 4]
        expected = [0.1, -0.2, 0.8, 0.6, 1.2, 0.9]
        np.testing.assert_allclose(b[0] @ u.ravel(), expected, atol=1e-14)

    def test_rigid_motion_has_no_strain(self):
        _, b = element_kinematics(self.points, self.tets)
        omega = np.array([0.2, -0.1, 0.3])
        u = np.cross(omega, self.points) + [1, 4, -2]
        np.testing.assert_allclose(b[0] @ u.ravel(), np.zeros(6), atol=1e-14)

    def test_isotropic_law_and_von_mises(self):
        d = elasticity(2e11, 0.3)
        np.testing.assert_allclose(d, d.T)
        self.assertTrue(np.all(np.linalg.eigvalsh(d) > 0))
        stress = d @ np.array([0.001, -0.0003, -0.0003, 0, 0, 0])
        np.testing.assert_allclose(stress, [2e8, 0, 0, 0, 0, 0], atol=1e-6)
        self.assertAlmostEqual(von_mises(np.array([[0, 0, 0, 2e6, 0, 0]]))[0],
                               math.sqrt(3) * 2e6)

    def test_invalid_material_and_element(self):
        with self.assertRaises(ValueError):
            elasticity(1e9, 0.5)
        with self.assertRaises(ValueError):
            elasticity(-1e9, 0.3)
        points = self.points.copy()
        points[3] = points[2]
        with self.assertRaises(ValueError):
            element_kinematics(points, self.tets)


class MeshAndSolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Parameters()
        cls.r = solve(cls.p)

    def test_conforming_closed_boundary(self):
        mesh = self.r.mesh
        faces = boundary_faces(mesh.tets)
        # Для замкнутой триангулированной поверхности каждое ребро встречается дважды.
        edges = np.sort(np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)],
                                        faces[:, (0, 2)]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        np.testing.assert_array_equal(counts, np.full(len(counts), 2))
        self.assertTrue(np.all(self.r.volume > 0))
        self.assertEqual(set(mesh.material), {0, 1, 2, 3})

    def test_material_volumes_flat_panel(self):
        p = replace(self.p, curvature_radius=0.0)
        m = generate_mesh(p)
        v, _ = element_kinematics(m.points, m.tets)
        # Площадь отверстия вычисляется по фактическому полигону внутренней кромки.
        first_plane = m.reference[np.isclose(m.reference[:, 2], -p.thickness / 2)]
        radii = np.linalg.norm(first_plane[:, :2] - [p.hole_x, p.hole_y], axis=1)
        inner = first_plane[np.isclose(radii, p.hole_radius)]
        angles = np.arctan2(inner[:, 1] - p.hole_y, inner[:, 0] - p.hole_x)
        inner = inner[np.argsort(angles)]
        area = abs(np.sum(inner[:, 0] * np.roll(inner[:, 1], -1)
                          - inner[:, 1] * np.roll(inner[:, 0], -1))) / 2
        expected = (p.width * p.height - area) * p.thickness
        self.assertAlmostEqual(v.sum(), expected, places=12)
        self.assertAlmostEqual(v[m.material == 0].sum() / p.outer_thickness,
                               v[m.material == 2].sum() / p.inner_thickness, places=11)

    def test_surface_force_and_support(self):
        r = self.r
        self.assertAlmostEqual(r.force[:, 1].sum(), self.p.force_y, places=9)
        self.assertLess(r.summary["force_balance_relative"], 1e-8)
        self.assertLess(r.summary["free_residual_relative"], 1e-8)
        bottom = np.isclose(r.mesh.reference[:, 1], 0, atol=1e-10)
        np.testing.assert_array_equal(r.displacement[bottom], np.zeros((bottom.sum(), 3)))
        top = np.isclose(r.mesh.reference[:, 1], self.p.height, atol=1e-10)
        self.assertFalse(np.allclose(r.force[top, 1], r.force[top, 1][0]))
        self.assertTrue(np.all(r.force[~top] == 0))

    def test_energy_and_load_scaling(self):
        self.assertLess(self.r.summary["energy_error_relative"], 1e-8)
        doubled = solve(replace(self.p, force_y=2 * self.p.force_y))
        np.testing.assert_allclose(doubled.displacement, 2 * self.r.displacement,
                                   rtol=1e-9, atol=1e-13)
        np.testing.assert_allclose(doubled.stress, 2 * self.r.stress, rtol=1e-9, atol=1e-3)
        self.assertAlmostEqual(doubled.summary["strain_energy_J"] /
                               self.r.summary["strain_energy_J"], 4, places=8)

    def test_analytic_homogeneous_compression(self):
        p = replace(self.p, curvature_radius=0.0, skin_nu=0.0, core_nu=0.0,
                    core_E=self.p.skin_E)
        mesh = generate_block(p)
        r = solve(p, mesh)
        area = p.width * p.thickness
        expected = p.force_y * mesh.points[:, 1] / (p.skin_E * area)
        np.testing.assert_allclose(r.displacement[:, 1], expected, rtol=1e-9, atol=1e-14)
        np.testing.assert_allclose(r.displacement[:, (0, 2)], 0, atol=1e-14)
        np.testing.assert_allclose(r.stress[:, 1], p.force_y / area, rtol=1e-9, atol=1e-3)
        np.testing.assert_allclose(r.stress[:, (0, 2, 3, 4, 5)], 0, atol=1e-3)

    def test_reinforcement_and_curvature_change_model(self):
        unreinforced = solve(replace(self.p, reinforced=False))
        np.testing.assert_array_equal(self.r.mesh.tets, unreinforced.mesh.tets)
        self.assertNotIn(3, unreinforced.mesh.material)
        self.assertGreater(unreinforced.summary["strain_energy_J"],
                           self.r.summary["strain_energy_J"])
        flat = generate_mesh(replace(self.p, curvature_radius=0.0))
        np.testing.assert_allclose(flat.points, flat.reference)
        self.assertGreater(np.max(abs(self.r.mesh.points - self.r.mesh.reference)), 0.005)

    def test_shifted_hole_and_mesh_limits(self):
        p = replace(self.p, curvature_radius=0.0, hole_x=0.0035, hole_y=0.018, angular_divisions=12,
                    radial_divisions=2, core_divisions=1)
        r = solve(p)
        self.assertLess(r.summary["force_balance_relative"], 1e-8)
        for values in ({"hole_radius": 0.2}, {"skin_nu": 0.49},
                       {"angular_divisions": 24.0}, {"curvature_radius": 0.02},
                       {"force_y": float("nan")}, {"reinforced": "false"},
                       {"angular_divisions": 80, "radial_divisions": 10, "core_divisions": 4}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(self.p, **values).validate()

    def test_project_identity_includes_materials_and_mesh(self):
        for field, value in (("core_E", 4e7), ("force_y", -1000),
                             ("angular_divisions", 28), ("reinforced", False)):
            self.assertNotEqual(self.p.case_id, replace(self.p, **{field: value}).case_id)

    def test_nodes_on_concentric_spheres_from_cad_radii(self):
        m, p = self.r.mesh, self.p
        center = np.array([0.0, p.height / 2, -p.curvature_radius])
        actual = np.linalg.norm(m.points - center, axis=1)
        np.testing.assert_allclose(actual, p.curvature_radius + m.reference[:, 2], atol=2e-16)
        self.assertAlmostEqual(actual.min(), 0.0495, places=14)
        self.assertAlmostEqual(actual.max(), 0.0555, places=14)

    def test_double_curvature_regression_against_cylinder(self):
        p = self.p
        d = 0.01
        reference = np.array([[0, p.height/2, 0],
                              [d, p.height/2, 0], [-d, p.height/2, 0],
                              [0, p.height/2+d, 0], [0, p.height/2-d, 0]])
        xyz = spherical_map(reference, p)
        sag_x = xyz[0, 2] - (xyz[1, 2] + xyz[2, 2])/2
        sag_y = xyz[0, 2] - (xyz[3, 2] + xyz[4, 2])/2
        self.assertGreater(sag_x, 0.0008)
        self.assertAlmostEqual(sag_x, sag_y, places=14)

    def test_centered_hole_is_closed_circle_on_each_sphere(self):
        m, p = self.r.mesh, self.p
        radial = np.linalg.norm(m.points[:, :2] - [0, p.height/2], axis=1)
        on_hole = np.isclose(radial, p.hole_radius)
        self.assertGreater(on_hole.sum(), 30)
        # Независимое уравнение цилиндра, одинаковое на каждом радиальном слое.
        np.testing.assert_allclose(radial[on_hole], p.hole_radius, atol=1e-14)
        xy = []
        for z in np.unique(m.reference[:, 2]):
            selected = on_hole & np.isclose(m.reference[:, 2], z)
            xy.append(m.points[selected, :2])
        for layer in xy[1:]:
            np.testing.assert_allclose(layer, xy[0], atol=1e-14)

    def test_trapezoid_top_shorter_and_radial_outer_walls(self):
        m, p = self.r.mesh, self.p
        lower = np.isclose(m.reference[:, 1], 0, atol=1e-12)
        upper = np.isclose(m.reference[:, 1], p.height, atol=1e-12)
        self.assertLess(np.ptp(m.points[upper, 0]), .7*np.ptp(m.points[lower, 0]))
        # На всех радиальных слоях внешний контур имеет те же направления.
        side = lower | upper | np.isclose(abs(m.reference[:, 0]), p.width/2, atol=1e-12)
        directions = m.points-[0, p.height/2, -p.curvature_radius]
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        arrays = [directions[side & np.isclose(m.reference[:, 2], z)]
                  for z in np.unique(m.reference[:, 2])]
        for other in arrays[1:]:
            np.testing.assert_allclose(other, arrays[0], atol=1e-13)
        # Разность радиусов постоянна: обшивки не получены смещением вдоль Z.
        self.assertAlmostEqual(p.thickness, .015)

    def test_invalid_taper_and_bore_are_rejected(self):
        for change in ({"latitude_deg": 0}, {"latitude_deg": 75},
                       {"hole_radius": .017}, {"hole_x": .001},
                       {"geometry": "sphere"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.p, **change).validate()


class ExchangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = solve(Parameters())

    def test_json_and_export_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save_parameters(self.r.parameters, path / "project.json")
            self.assertEqual(load_parameters(path / "project.json"), self.r.parameters)
            export_result(self.r, path / "result")
            dest = path / "result"
            tree = ElementTree.parse(dest / "result.vtu")
            piece = tree.find("./UnstructuredGrid/Piece")
            self.assertEqual(int(piece.get("NumberOfCells")), len(self.r.mesh.tets))
            self.assertEqual(int(piece.get("NumberOfPoints")), len(self.r.mesh.points))
            with (dest / "nodes.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), len(self.r.mesh.points))
            with self.assertRaises(ValueError):
                export_result(self.r, dest)
            with self.assertRaises(ValueError):
                compare_external(self.r, dest / "external_template.csv")
            raw = json.loads((path / "project.json").read_text(encoding="utf-8"))
            legacy = raw.copy()
            del legacy["geometry"]
            (path / "legacy.json").write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_parameters(path / "legacy.json")
            del raw["skin_E"]
            (path / "bad.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_parameters(path / "bad.json")

    def test_external_comparison_valid_and_bad_rows(self):
        # Синтетические строки проверяют обмен, а не независимую точность МКЭ.
        ids = [30, 100, 500]
        rows = [[self.r.parameters.case_id, i + 1, *self.r.mesh.points[i],
                 *(self.r.displacement[i] * 1.01)] for i in ids]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.csv"
            write_csv(path, EXTERNAL_COLUMNS, rows)
            info = compare_external(self.r, path)
            self.assertAlmostEqual(info["relative_L2"], 0.01 / 1.01, places=10)
            export_result(self.r, Path(folder) / "with-comparison", comparison=info)
            manifest = json.loads((Path(folder) / "with-comparison" /
                                   "manifest.json").read_text(encoding="utf-8"))
            self.assertIn("comparison.json", manifest)
            for column, replacement in ((0, "wrong"), (1, 0), (2, 999),
                                        (5, float("nan"))):
                bad = [row.copy() for row in rows]
                bad[0][column] = replacement
                write_csv(path, EXTERNAL_COLUMNS, bad)
                with self.subTest(column=column), self.assertRaises(ValueError):
                    compare_external(self.r, path)
            write_csv(path, EXTERNAL_COLUMNS, [rows[0], rows[0], rows[1]])
            with self.assertRaises(ValueError):
                compare_external(self.r, path)


if __name__ == "__main__":
    unittest.main()
