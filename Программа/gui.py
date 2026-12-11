"""Окно программы для начального этапа курсового проекта"""
from dataclasses import asdict
import json
import math
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from panel_fem import (Parameters, boundary_faces, compare_external, export_result,
                       generate_mesh, load_parameters, save_parameters, solve, von_mises)
from quadratic_fem import solve as solve_quadratic


GEOMETRY = [
    ("width", "Дуга R·Δθ по долготе, м"), ("height", "Дуга R·Δφ по меридиану, м"),
    ("curvature_radius", "Радиус сферы, м  ·  0 = плоская"),
    ("latitude_deg", "Средняя широта участка, градусы"),
    ("hole_radius", "Радиус цилиндрического отверстия, м"),
    ("ring_width", "Радиальная ширина кольца, м"),
    ("outer_thickness", "Толщина наружной обшивки, м"),
    ("core_thickness", "Толщина заполнителя, м"),
    ("inner_thickness", "Толщина внутренней обшивки, м"),
    ("force_y", "Сила по y, Н"),
    ("angular_divisions", "Деления по окружности"),
    ("radial_divisions", "Деления снаружи кольца"),
    ("core_divisions", "Деления по толщине заполнителя")]
MATERIALS = [
    ("skin_E", "Обшивки  ·  модуль E, Па"), ("skin_nu", "Обшивки  ·  коэффициент ν"),
    ("core_E", "Заполнитель  ·  модуль E, Па"), ("core_nu", "Заполнитель  ·  коэффициент ν"),
    ("ring_E", "Усиление  ·  модуль E, Па"), ("ring_nu", "Усиление  ·  коэффициент ν")]
INTEGERS = {"angular_divisions", "radial_divisions", "core_divisions"}
COLORS = ("#2d6676", "#d9a349", "#739d82", "#a25349")


def palette(fraction):
    stops = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140],
                      [94, 201, 98], [253, 231, 37]], dtype=float)
    value = min(max(float(fraction), 0.0), 1.0) * 4
    i = min(int(value), 3)
    c = np.round(stops[i] * (1 - value + i) + stops[i + 1] * (value - i)).astype(int)
    return "#%02x%02x%02x" % tuple(c)


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Сэндвич-панель")
        self.geometry("1240x900")
        self.minsize(1060, 800)
        self.configure(background="#f1f2ee")
        self.result = None
        self.mesh = None
        self.mesh_parameters = None
        self.busy = False
        self.messages = queue.Queue()
        self.fields = {}
        self.reinforced = tk.BooleanVar(value=True)
        self.demonstration = tk.BooleanVar(value=True)
        self.view = tk.StringVar(value="Материалы")
        self.method = tk.StringVar(value="Tet10")
        self.result_method = None
        self.angle = tk.DoubleVar(value=-22)
        self.show_edges = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Демонстрационные исходные данные")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10))
        style.configure("TFrame", background="#f1f2ee")
        style.configure("TLabel", background="#f1f2ee")
        style.configure("TButton", padding=(9, 7))
        top = ttk.Frame(self, padding=(16, 12))
        top.pack(fill="x")
        ttk.Label(top, text="СЭНДВИЧ-ПАНЕЛЬ", font=("Segoe UI", 17, "bold")).pack(side="left")
        ttk.Label(top, text="Сферическая трапеция · цилиндрическое отверстие",
                  foreground="#566366").pack(side="left", padx=22)
        toolbar = ttk.Frame(self, padding=(16, 0, 16, 10))
        toolbar.pack(fill="x")
        self.buttons = []
        for text, command in (("Открыть проект", self.open_project),
                              ("Сохранить проект", self.save_project),
                              ("Построить сетку", self.preview),
                              ("Рассчитать", self.calculate),
                              ("Экспорт", self.export),
                              ("Сравнить CSV", self.compare),
                              ("Модель ANSYS", self.export_ansys)):
            button = ttk.Button(toolbar, text=text, command=command)
            button.pack(side="left", padx=(0, 7))
            self.buttons.append(button)
        main = ttk.Panedwindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=16)
        left = ttk.Notebook(main, width=350)
        main.add(left, weight=0)
        for tabname, entries in (("Геометрия и нагрузка", GEOMETRY), ("Материалы", MATERIALS)):
            pane = ttk.Frame(left)
            left.add(pane, text=tabname)
            scroll = tk.Canvas(pane, background="#f1f2ee", highlightthickness=0, width=330)
            scrollbar = ttk.Scrollbar(pane, orient="vertical", command=scroll.yview)
            scrollbar.pack(side="right", fill="y")
            scroll.pack(side="left", fill="both", expand=True)
            scroll.configure(yscrollcommand=scrollbar.set)
            tab = ttk.Frame(scroll, padding=10)
            window = scroll.create_window((0, 0), window=tab, anchor="nw")
            tab.bind("<Configure>", lambda event, c=scroll: c.configure(scrollregion=c.bbox("all")))
            scroll.bind("<Configure>", lambda event, c=scroll, item=window:
                        c.itemconfigure(item, width=event.width))
            for row, (key, text) in enumerate(entries):
                ttk.Label(tab, text=text).grid(row=row * 2, column=0, sticky="w", pady=(2, 0))
                variable = tk.StringVar()
                self.fields[key] = variable
                ttk.Entry(tab, textvariable=variable, width=33).grid(
                    row=row * 2 + 1, column=0, sticky="ew", pady=(0, 3))
            if tabname.startswith("Геометрия"):
                ttk.Checkbutton(tab, text="Кольцевое усиление заполнителя",
                                variable=self.reinforced).grid(row=len(entries)*2, column=0, sticky="w", pady=5)
                ttk.Checkbutton(tab, text="Демонстрационные данные",
                                variable=self.demonstration).grid(row=len(entries)*2+1, column=0, sticky="w")
                ttk.Label(tab, text="Ось y: снизу вверх. Сжатие: Fy < 0.\n"
                          "Нижняя кромка закреплена полностью.",
                          foreground="#566366").grid(row=len(entries)*2+2, column=0, sticky="w", pady=9)
        right = ttk.Frame(main)
        main.add(right, weight=1)
        controls = ttk.Frame(right, padding=(10, 0, 0, 8))
        controls.pack(fill="x")
        ttk.Combobox(controls, state="readonly", textvariable=self.method,
                     values=("Tet10", "Tet4"), width=7).pack(side="left", padx=(0,8))
        combo = ttk.Combobox(controls, state="readonly", textvariable=self.view,
                            values=("Материалы", "Перемещения", "Напряжения Мизеса"), width=23)
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda event: self.draw())
        ttk.Checkbutton(controls, text="Сетка", variable=self.show_edges,
                        command=self.draw).pack(side="left", padx=8)
        ttk.Label(controls, text="Поворот").pack(side="left", padx=(14, 6))
        ttk.Scale(controls, from_=-180, to=180, variable=self.angle,
                  command=lambda value: self.draw()).pack(side="left", fill="x", expand=True)
        self.canvas = tk.Canvas(right, background="#ffffff", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=(10, 0))
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.log = tk.Text(right, height=11, font=("Consolas", 10), wrap="word",
                           relief="flat", background="#e6ebe7", padx=12, pady=8, state="disabled")
        self.log.pack(fill="x", padx=(10, 0), pady=(8, 0))
        ttk.Label(self, textvariable=self.status, padding=(16, 9),
                  foreground="#374d50").pack(fill="x")
        self.set_parameters(Parameters())
        self.after(150, self.preview)
        self.after(100, self.poll)

    def set_parameters(self, p):
        for key, variable in self.fields.items():
            variable.set(str(getattr(p, key)))
        self.reinforced.set(p.reinforced)
        self.demonstration.set(p.demonstration)

    def parameters(self):
        values = {}
        for key, variable in self.fields.items():
            text = variable.get().strip().replace(",", ".")
            try:
                values[key] = int(text) if key in INTEGERS else float(text)
            except ValueError:
                raise ValueError(f"{key}: проверьте формат числа.") from None
        return Parameters(**values, hole_x=0.0, hole_y=values["height"]/2, reinforced=self.reinforced.get(),
                          demonstration=self.demonstration.get()).validate()

    def append(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", str(text) + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def fail(self, error):
        self.status.set("Проверьте параметры или входной файл")
        messagebox.showerror("Сэндвич-панель", str(error), parent=self)

    def preview(self):
        if self.busy:
            return
        try:
            p = self.parameters()
            mesh = generate_mesh(p)
            self.mesh, self.mesh_parameters, self.result = mesh, p, None
            self.view.set("Материалы")
            self.status.set(f"Сетка вершин: {len(mesh.points)} узлов · {len(mesh.tets)} ячеек · {p.case_id}")
            self.append("Построена геометрия. Для получения полей нажмите «Рассчитать».")
            self.draw()
        except Exception as error:
            self.fail(error)

    def calculate(self):
        if self.busy:
            return
        try:
            p = self.parameters()
        except Exception as error:
            self.fail(error)
            return
        self.busy = True
        self.result = None
        for button in self.buttons:
            button.configure(state="disabled")
        self.status.set("Выполняется расчёт…")
        chosen_method = self.method.get()
        def worker():
            try:
                solver = solve_quadratic if chosen_method=="Tet10" else solve
                result = solver(p, progress=lambda text: self.messages.put(("log", text)))
                self.result_method = chosen_method
                self.messages.put(("result", result))
            except Exception as error:
                self.messages.put(("error", error))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "log":
                    self.append(value)
                else:
                    self.busy = False
                    for button in self.buttons:
                        button.configure(state="normal")
                    if kind == "error":
                        self.fail(value)
                    else:
                        self.result, self.mesh = value, value.mesh
                        self.mesh_parameters = value.parameters
                        s = value.summary
                        self.append(f"|u|max: {s['max_displacement_m'] * 1e3:.6g} мм\n"
                                    f"σМизес,max: {s['max_von_mises_Pa'] / 1e6:.6g} МПа\n"
                                    f"Невязка: {s['free_residual_relative']:.3e}; "
                                    f"баланс сил: {s['force_balance_relative']:.3e}\n"
                                    "Напряжения показаны в центрах элементов.\n"
                                    "Для текущего проекта сравнение выполняется кнопкой «Сравнить CSV».")
                        self.view.set("Перемещения")
                        self.status.set(f"Расчёт завершён · {value.parameters.case_id}"
                                        + (" · демонстрационные данные" if value.parameters.demonstration else ""))
                        self.draw()
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def open_project(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("Проект JSON", "*.json")])
        if path:
            try:
                self.set_parameters(load_parameters(path))
                self.preview()
                self.append(f"Открыт проект: {path}")
            except Exception as error:
                self.fail(error)

    def save_project(self):
        try:
            p = self.parameters()
            path = filedialog.asksaveasfilename(parent=self, defaultextension=".json",
                                               filetypes=[("Проект JSON", "*.json")])
            if path:
                save_parameters(p, path)
                self.append(f"Сохранён проект: {path}")
        except Exception as error:
            self.fail(error)

    def current_result(self):
        if self.result is None:
            raise ValueError("Сначала выполните расчёт.")
        if self.parameters().case_id != self.result.parameters.case_id:
            raise ValueError("Параметры изменены. Выполните новый расчёт.")
        if self.method.get() != self.result_method:
            raise ValueError("Тип элемента изменён. Выполните новый расчёт.")
        return self.result

    def export_ansys(self):
        try:
            result = self.current_result()
            folder = filedialog.askdirectory(parent=self, title="Пустая папка модели ANSYS")
            if folder:
                from ansys_bridge import export_model
                export_model(result, folder)
                self.append(f"Модель ANSYS сохранена: {folder}\nЗапуск: Run_ANSYS.bat")
        except Exception as error:
            self.fail(error)

    def export(self):
        try:
            result = self.current_result()
            folder = filedialog.askdirectory(parent=self, title="Выберите пустую папку результата")
            if folder:
                export_result(result, folder)
                self.append(f"Экспорт: {folder}")
        except Exception as error:
            self.fail(error)

    def compare(self):
        try:
            result = self.current_result()
            path = filedialog.askopenfilename(parent=self, filetypes=[("Внешние перемещения", "*.csv")])
            if path:
                info = compare_external(result, path)
                self.append("Сравнение CSV:\n" + json.dumps(info, ensure_ascii=False, indent=2))
        except Exception as error:
            self.fail(error)

    def draw(self):
        self.canvas.delete("all")
        if self.mesh is None:
            return
        mesh = self.mesh
        w, h = max(self.canvas.winfo_width(), 300), max(self.canvas.winfo_height(), 300)
        a = math.radians(self.angle.get())
        elev = math.radians(18)
        points = mesh.points - (mesh.points.max(axis=0) + mesh.points.min(axis=0)) / 2
        horizontal = points[:, 0] * math.cos(a) + points[:, 2] * math.sin(a)
        depth0 = -points[:, 0] * math.sin(a) + points[:, 2] * math.cos(a)
        vertical = points[:, 1] * math.cos(elev) - depth0 * math.sin(elev)
        depth = points[:, 1] * math.sin(elev) + depth0 * math.cos(elev)
        scale = min((w - 60) / max(np.ptp(horizontal), 1e-12),
                    (h - 120) / max(np.ptp(vertical), 1e-12))
        screen = np.column_stack((w / 2 + horizontal * scale, h / 2 - vertical * scale))
        # Сопоставление наружной грани с её элементом сохраняет разрыв
        # напряжений на границах материалов.
        face_owner = {}
        for eid, tet in enumerate(mesh.tets):
            for selection in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                face = tuple(sorted(tet[list(selection)]))
                face_owner[face] = eid if face not in face_owner else -1
        faces = [(face, owner) for face, owner in face_owner.items() if owner >= 0]
        faces.sort(key=lambda pair: np.mean(depth[list(pair[0])]))
        mode = self.view.get()
        maximum = 0
        if self.result is not None:
            values = (von_mises(self.result.stress) / 1e6 if mode.startswith("Напряжения")
                      else np.linalg.norm(self.result.displacement, axis=1) * 1e3)
            maximum = float(values.max())
        for face, owner in faces:
            ids = list(face)
            if mode == "Материалы" or self.result is None:
                color = COLORS[mesh.material[owner]]
                triangle = points[ids]
                normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                normal /= max(np.linalg.norm(normal), 1e-30)
                light = np.array([0.2, 0.5, 1.0])
                light /= np.linalg.norm(light)
                shade = 0.58 + 0.42 * abs(float(normal @ light))
                rgb = [int(int(color[j:j+2], 16) * shade) for j in (1, 3, 5)]
                color = "#%02x%02x%02x" % tuple(rgb)
            else:
                value = values[owner] if mode.startswith("Напряжения") else values[ids].mean()
                color = palette(value / max(maximum, 1e-30))
            coords = screen[ids].ravel().tolist()
            self.canvas.create_polygon(coords, fill=color,
                                       outline="#ffffff" if self.show_edges.get() else color,
                                       width=0.35)
        title = mode + (" · МПа" if mode.startswith("Напряжения") else
                        " · мм" if mode == "Перемещения" else "")
        self.canvas.create_text(18, 22, text=title, anchor="w",
                                font=("Segoe UI", 12, "bold"), fill="#263b43")
        if self.mesh_parameters and self.mesh_parameters.demonstration:
            self.canvas.create_text(w - 18, 22, text="ДЕМОНСТРАЦИЯ", anchor="e",
                                    fill="#996d2d", font=("Segoe UI", 10, "bold"))
        if self.result and mode != "Материалы":
            for i in range(160):
                self.canvas.create_rectangle(24 + i, h - 43, 25 + i, h - 29,
                                             fill=palette(i / 159), outline="")
            self.canvas.create_text(24, h - 17, text="0", anchor="w")
            self.canvas.create_text(184, h - 17, text=f"{maximum:.5g}", anchor="e")
            self.canvas.create_text(w - 18, h - 24, text="Геометрия без увеличения деформаций",
                                    anchor="e", fill="#59686b")
        else:
            text = "Обшивки   ·   Заполнитель   ·   Кольцо в заполнителе"
            self.canvas.create_text(w / 2, h - 25, text=text, fill="#59686b")


if __name__ == "__main__":
    Application().mainloop()
