import numpy as np
import pytest
from scipy import linalg
from nystrom_project.course_project import gaussian, select, SchurSystem, solve_case


@pytest.mark.parametrize('selector', ['uniform','fps','rpcholesky'])
def test_selected_schur_identity_and_solution(selector):
    rng=np.random.default_rng(34)
    X=rng.normal(size=(37,4));b=rng.normal(size=37);lam=.02
    K=gaussian(X,X,1.7);I=select(K,9,selector,2)
    assert len(np.unique(I))==9
    op=SchurSystem(K,lam,I);A=K+lam*np.eye(len(K))
    S=A[np.ix_(op.J,op.J)]-op.B.T@linalg.solve(A[np.ix_(I,I)],op.B,assume_a='pos')
    v=rng.normal(size=len(op.J))
    assert np.allclose(op.apply(v),S@v,atol=1e-12)
    y=linalg.solve(S,op.reduce(b),assume_a='pos')
    assert np.linalg.norm(A@op.lift(b,y)-b)<1e-10
    assert np.linalg.eigvalsh(S)[0]>0


@pytest.mark.parametrize('method', ['schur','nystrom','cg','direct'])
def test_full_original_accuracy_and_reference(method):
    rng=np.random.default_rng(6);X=rng.normal(size=(72,3));b=rng.normal(size=72)
    x,row=solve_case(X,b,1.5,.01,method,rank=16,selector='rpcholesky')
    A=gaussian(X,X,1.5)+.01*np.eye(72)
    ref=linalg.solve(A,b,assume_a='pos')
    assert row['status']=='converged'
    assert np.linalg.norm(A@x-b)/np.linalg.norm(b)<=1e-8
    assert np.linalg.norm(x-ref)/np.linalg.norm(ref)<1e-7


def test_same_selection_and_rank_exhaustion():
    rng=np.random.default_rng(8);X=rng.normal(size=(55,3));b=rng.normal(size=55)
    rows=[solve_case(X,b,1.2,.001,m,rank=14,selector='fps',seed=3)[1] for m in ['schur','nystrom']]
    assert rows[0]['selected_indices_sha256']==rows[1]['selected_indices_sha256']
    assert len(select(np.ones((12,12)),8,'rpcholesky',0))==1
