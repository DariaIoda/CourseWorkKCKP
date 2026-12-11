"""Export a reproducible Mechanical APDL input file. SI units."""
from pathlib import Path
import numpy as np
import panel_fem as fem
def deck(result, folder, quadratic=False):
    mesh = result.mesh
    p = result.parameters
    _, fixed, _ = fem.loading(mesh, p)
    points=mesh.points.tolist()
    edge_nodes={}
    edges=((0,1),(1,2),(0,2),(0,3),(1,3),(2,3))
    t10=[]
    qforce={}
    qfixed=set(np.unique(fixed//3))
    if quadratic:
        for tet in mesh.tets:
            ids=[]
            for a,b in edges:
                edge=tuple(sorted((int(tet[a]),int(tet[b]))))
                if edge not in edge_nodes:
                    edge_nodes[edge]=len(points)
                    points.append(((mesh.points[edge[0]]+mesh.points[edge[1]])/2).tolist())
                    if all(v in qfixed for v in edge):
                        qfixed.add(edge_nodes[edge])
                ids.append(edge_nodes[edge])
            t10.append([*tet,*ids])
        faces=fem.boundary_faces(mesh.tets)
        top=faces[np.all(np.isclose(mesh.reference[faces,1],p.height,atol=1e-10,rtol=0),axis=1)]
        xyz=mesh.points[top]
        areas=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
        for face,area in zip(top,areas):
            for a,b in ((0,1),(1,2),(2,0)):
                mid=edge_nodes[tuple(sorted((int(face[a]),int(face[b]))))]
                qforce[mid]=qforce.get(mid,0)+p.force_y*area/(3*areas.sum())
    lines = [
        "/BATCH", "/CLEAR,NOSTART", "/FILNAME,panel",
        "/TITLE,Pinchuk 6 mm spherical sandwich panel",
        "/PREP7", "ET,1,187" if quadratic else "ET,1,185",
        "KEYOPT,1,6,0",
        "/NOPR",
    ]
    for i, (E, nu) in enumerate(p.materials(), 1):
        lines += [f"MP,EX,{i},{E:.17g}", f"MP,PRXY,{i},{nu:.17g}"]
    for i, xyz in enumerate(points, 1):
        lines.append(f"N,{i}," + ",".join(f"{v:.17g}" for v in xyz))
    for i, (tet, mat) in enumerate(zip(mesh.tets+1, mesh.material+1), 1):
        if quadratic:
            conn=np.array(t10[i-1])+1
            lines += [f"MAT,{mat}",f"EN,{i},"+",".join(map(str,conn[:8])),
                      "EMORE,"+",".join(map(str,conn[8:]))]
        else:
            a,b,c,d = tet
            lines += [f"MAT,{mat}", f"EN,{i},{a},{b},{c},{c},{d},{d},{d},{d}"]
    for node in sorted(qfixed if quadratic else np.unique(fixed//3)):
        node+=1
        lines.append(f"D,{node},ALL,0")
    if quadratic:
        for node,value in qforce.items():
            lines.append(f"F,{node+1},FY,{value:.17g}")
    else:
        for i, force in enumerate(result.force, 1):
            if force[1]:
                lines.append(f"F,{i},FY,{force[1]:.17g}")
    lines += [
        "/GOPR", "ALLSEL,ALL", "SAVE", "FINISH", "/SOLU",
        "ANTYPE,STATIC", "NLGEOM,OFF", "EQSLV,SPARSE", "OUTRES,ALL,ALL",
        "SOLVE", "FINISH", "/POST1", "SET,LAST", "RSYS,0",
        "*CFOPEN,nodes,txt",
        "*DO,ii,1,"+str(len(points)),
        "*GET,xx,NODE,ii,LOC,X", "*GET,yy,NODE,ii,LOC,Y",
        "*GET,zz,NODE,ii,LOC,Z", "*GET,uxx,NODE,ii,U,X",
        "*GET,uyy,NODE,ii,U,Y", "*GET,uzz,NODE,ii,U,Z",
        "*VWRITE,ii,xx,yy,zz,uxx,uyy,uzz",
        "(F10.0,6(1X,E24.16))", "*ENDDO", "*CFCLOS",
        "ETABLE,sxx,S,X", "ETABLE,syy,S,Y", "ETABLE,szz,S,Z",
        "ETABLE,sxy,S,XY", "ETABLE,syz,S,YZ", "ETABLE,sxz,S,XZ",
        "ETABLE,seqv,S,EQV", "ETABLE,sene,SENE",
        "*CFOPEN,elements,txt",
        "*DO,ii,1,"+str(len(mesh.tets)),
    ]
    for name in ("sxx","syy","szz","sxy","syz","sxz","seqv","sene"):
        lines.append(f"*GET,v{name},ELEM,ii,ETAB,{name}")
    lines += [
        "*VWRITE,ii,vsxx,vsyy,vszz,vsxy,vsyz,vsxz,vseqv,vsene",
        "(F10.0,8(1X,E24.16))", "*ENDDO", "*CFCLOS",
        "*CFOPEN,reactions,txt",
    ]
    for node in sorted(qfixed if quadratic else np.unique(fixed//3)):
        node+=1
        lines += [f"*GET,rxx,NODE,{node},RF,FX",
                  f"*GET,ryy,NODE,{node},RF,FY",
                  f"*GET,rzz,NODE,{node},RF,FZ",
                  f"*VWRITE,{node},rxx,ryy,rzz", "(F10.0,3(1X,E24.16))"]
    lines += ["*CFCLOS", "/SHOW,PNG", "/GRAPHICS,FULL", "/EDGE,1,1",
              "/VIEW,1,1,-2,1", "/VUP,1,Z", "/TITLE,Total displacement (m)",
              "PLNSOL,U,SUM", "/TITLE,Element equivalent stress (Pa)",
              "PLESOL,S,EQV", "/SHOW,CLOSE", "FINISH", "/EXIT,NOSAVE"]
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"model.inp").write_text("\n".join(lines)+"\n",encoding="ascii")
    fem.save_parameters(p, folder/"parameters.json")
    fem.export_result(result, folder/"python")
    np.savez_compressed(folder/"mesh.npz",points=points,
        elements=t10 if quadratic else mesh.tets,material=mesh.material)


def export_model(result, folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Выберите пустую папку модели ANSYS.")
    linear=fem.solve(result.parameters)
    deck(linear,folder,hasattr(result.mesh,"tet10"))
    (folder/"Run_ANSYS.bat").write_text("@echo off\ncd /d %~dp0\nset \"MAPDL=%AWP_ROOT212%\\ansys\\bin\\winx64\\ANSYS212.exe\"\nif not exist \"%MAPDL%\" set \"MAPDL=C:\\Program Files\\ANSYS Inc\\v212\\ansys\\bin\\winx64\\ANSYS212.exe\"\nif not exist \"%MAPDL%\" (echo Edit MAPDL path in this file. & pause & exit /b 1)\n\"%MAPDL%\" -b -smp -np 2 -j panel -i model.inp -o solve.out\necho Results: panel.rst, nodes.txt, elements.txt\npause\n".replace('\\','\\'),encoding="ascii")
    return folder
