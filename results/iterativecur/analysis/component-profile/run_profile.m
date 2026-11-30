addpath('C:\users\maosen\cs6220\project\research\iterativecur');
maxNumCompThreads(8);
d=load('C:\users\maosen\cs6220\project\literature\IterativeCUR_code\src\matrix_generation\sparse_matrices\g7jac200.mat');
A=d.Problem.A;
profile clear; profile on;
[C,U,T,R,info]=component_core_cur(A,3e-7,250,2);
profile off; profiling=profile('info');
save('C:\users\maosen\cs6220\project\results\iterativecur\analysis\component-profile\profile.mat','profiling','info');
