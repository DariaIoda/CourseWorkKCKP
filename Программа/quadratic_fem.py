"""Quadratic 10-node tetrahedra on the same piecewise planar geometry.

Four-point degree-two quadrature exactly integrates the stiffness of an affine
Tet10 with constant elastic coefficients. Stresses exported at element centres.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import panel_fem as base

EDGES=((0,1),(1,2),(0,2),(0,3),(1,3),(2,3))
A=(5+3*np.sqrt(5))/20
B=(5-np.sqrt(5))/20
QUADRATURE=np.full((4,4),B)
np.fill_diagonal(QUADRATURE,A)


@dataclass
class QuadraticMesh(base.Mesh):
    tet10: np.ndarray


def elevate(mesh):
    points=mesh.points.tolist()
    reference=mesh.reference.tolist()
    edge_nodes={}
    connectivity=[]
    for tet in mesh.tets:
        ids=[]
        for a,b in EDGES:
            key=tuple(sorted((int(tet[a]),int(tet[b]))))
            if key not in edge_nodes:
                edge_nodes[key]=len(points)
                points.append(((mesh.points[key[0]]+mesh.points[key[1]])/2).tolist())
                reference.append(((mesh.reference[key[0]]+mesh.reference[key[1]])/2).tolist())
            ids.append(edge_nodes[key])
        connectivity.append([*tet,*ids])
    result=QuadraticMesh(np.asarray(points),np.asarray(reference),mesh.tets,
                         mesh.material,np.asarray(connectivity))
    return result,edge_nodes


def strain_matrix(gradients,barycentric):
    n=len(gradients)
    g=np.empty((n,10,3))
    for i in range(4):
        g[:,i,:]=(4*barycentric[i]-1)*gradients[:,:,i]
    for e,(i,j) in enumerate(EDGES,4):
        g[:,e,:]=4*(barycentric[j]*gradients[:,:,i]+barycentric[i]*gradients[:,:,j])
    mat=np.zeros((n,6,30))
    mat[:,0,0::3]=g[:,:,0]
    mat[:,1,1::3]=g[:,:,1]
    mat[:,2,2::3]=g[:,:,2]
    mat[:,3,0::3]=g[:,:,1]
    mat[:,3,1::3]=g[:,:,0]
    mat[:,4,1::3]=g[:,:,2]
    mat[:,4,2::3]=g[:,:,1]
    mat[:,5,0::3]=g[:,:,2]
    mat[:,5,2::3]=g[:,:,0]
    return mat


def quadratic_loading(mesh,p,edge_nodes):
    faces=base.boundary_faces(mesh.tets)
    top=faces[np.all(np.isclose(mesh.reference[faces,1],p.height,atol=1e-10,rtol=0),axis=1)]
    xyz=mesh.points[top]
    areas=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
    forces=np.zeros_like(mesh.points)
    for face,area in zip(top,areas):
        for a,b in ((0,1),(1,2),(2,0)):
            mid=edge_nodes[tuple(sorted((int(face[a]),int(face[b]))))]
            forces[mid,1]+=p.force_y*area/(3*areas.sum())
    bottom=np.flatnonzero(np.isclose(mesh.reference[:,1],0,atol=1e-10,rtol=0))
    fixed=(3*bottom[:,None]+np.arange(3)).ravel()
    return forces.ravel(),fixed,float(areas.sum())


def solve(p,mesh=None,progress=None):
    p.validate()
    log=progress or (lambda text: None)
    linear=base.generate_mesh(p) if mesh is None else mesh
    mesh,edges=elevate(linear)
    log(f"Tet10: {len(mesh.points)} узлов, {len(mesh.tets)} элементов.")
    coordinates=np.concatenate((np.ones((len(mesh.tets),4,1)),mesh.points[mesh.tets]),axis=2)
    volume=np.linalg.det(coordinates)/6
    gradients=np.linalg.inv(coordinates)[:,1:,:]
    d=np.array([base.elasticity(*v) for v in p.materials()])[mesh.material]
    ke=np.zeros((len(mesh.tets),30,30))
    for bary in QUADRATURE:
        b=strain_matrix(gradients,bary)
        ke+=np.einsum("eai,eab,ebj,e->eij",b,d,b,volume/4,optimize=True)
    dofs=(3*mesh.tet10[:,:,None]+np.arange(3)).reshape(-1,30)
    rows=np.broadcast_to(dofs[:,:,None],ke.shape).ravel()
    cols=np.broadcast_to(dofs[:,None,:],ke.shape).ravel()
    ndof=3*len(mesh.points)
    k=coo_matrix((ke.ravel(),(rows,cols)),shape=(ndof,ndof)).tocsr()
    del ke,rows,cols
    f,fixed,area=quadratic_loading(mesh,p,edges)
    free=np.setdiff1d(np.arange(ndof),fixed)
    log(f"Решение: {len(free)} свободных степеней свободы.")
    u=np.zeros(ndof)
    u[free]=spsolve(k[free][:,free],f[free])
    residual=k@u-f
    reactions=np.zeros(ndof)
    reactions[fixed]=residual[fixed]
    error=float(np.linalg.norm(residual[free])/np.linalg.norm(f[free]))
    balance=float(np.linalg.norm(f.reshape(-1,3).sum(axis=0)+reactions.reshape(-1,3).sum(axis=0))/abs(p.force_y))
    energy=float(u@(k@u)/2)
    work=float(u@f/2)
    if not np.isfinite(u).all() or error>1e-6 or balance>1e-6 or energy<=0:
        raise ValueError(f"Контроль Tet10: невязка {error:.3g}, баланс {balance:.3g}.")
    b=strain_matrix(gradients,np.full(4,.25))
    strain=np.einsum("eij,ej->ei",b,u[dofs])
    stress=np.einsum("eij,ej->ei",d,strain)
    vm=base.von_mises(stress)
    gp_vm=[]
    for bary in QUADRATURE:
        gs=np.einsum("eij,ej->ei",d,np.einsum("eij,ej->ei",strain_matrix(gradients,bary),u[dofs]))
        gp_vm.append(base.von_mises(gs))
    gp_max=np.max(gp_vm,axis=0)
    norms=np.linalg.norm(u.reshape(-1,3),axis=1)
    summary={
        "program_version":base.VERSION,"case_id":p.case_id,
        "solver":"Python linear elasticity Tet10","element_order":2,
        "geometry":p.geometry,"demonstration":p.demonstration,
        "nodes":len(mesh.points),"elements":len(mesh.tets),"free_dofs":len(free),
        "max_displacement_m":float(norms.max()),"max_node_id":int(norms.argmax())+1,
        "max_von_mises_Pa":float(vm.max()),"max_element_id":int(vm.argmax())+1,
        "stress_location":"element centroid; not nodal averaging",
        "max_gauss_von_mises_Pa":float(gp_max.max()),
        "force_y_N":float(f.reshape(-1,3)[:,1].sum()),
        "reaction_N":reactions.reshape(-1,3).sum(axis=0).tolist(),
        "free_residual_relative":error,"force_balance_relative":balance,
        "strain_energy_J":energy,"half_external_work_J":work,
        "energy_error_relative":abs(energy-work)/energy,
        "top_area_m2":area,"total_volume_m3":float(volume.sum()),
        "layers":{name:{"elements":int((mesh.material==i).sum()),
            "max_von_mises_Pa":float(vm[mesh.material==i].max()),
            "max_gauss_von_mises_Pa":float(gp_max[mesh.material==i].max()),
            "volume_m3":float(volume[mesh.material==i].sum())}
            for i,name in enumerate(base.MATERIAL_NAMES) if (mesh.material==i).any()},
        "limitations":["Принятые материалы, нагрузка и распределение слоёв.",
            "Линейная изотропная упругость; идеальное сцепление.",
            "Геометрия аппроксимирована плоскими гранями.",
            "Локальные пики зависят от сетки; критерии разрушения и устойчивость не рассчитываются."]
    }
    log(f"Готово: |u|max = {norms.max()*1000:.6g} мм.")
    return base.Result(p,mesh,u.reshape(-1,3),stress,strain,volume,
                       f.reshape(-1,3),reactions.reshape(-1,3),summary)
