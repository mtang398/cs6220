# Read-only execution observation

Observed 2026-11-30 at approximately17:28:18–17:28:36 Asia/Shanghai. The active worker is MATLAB PID47000; its command line identifies this c-67 `run_case.m`. PID52212 is the launcher.

- Worker CPU time increased from1075.609375 to1171.656250 seconds between observations. It remained responding.
- Working set changed from3,015,303,168 to2,646,519,808 bytes; observed peak was3,611,815,936 bytes (3.36GiB).
- Latest Windows free physical memory was7,926,004KiB (7.56GiB), out of33,250,652KiB total.
- The diary still contains `Generated Matrix`, without an error or later method-completion marker.

The unchanged author script prints `SVD Sketch` only after all ten SVDSketch calls and their postconstruction error calculations finish. Each repetition performs `BigNormLeft` and `BigNormRight`, which traverse the full matrix in1000-column blocks and form dense projection intermediates. Thus the diary does not distinguish a particular SVDSketch call from its subsequent audits. Growing CPU time confirms active computation; the observations do not establish the exact internal stage or an estimated completion time.

No process was stopped, restarted, instrumented or changed. No additional experiment was launched, and no runtime cap was imposed.

## Follow-up, 17:43–17:44 Asia/Shanghai

At17:43:46, worker47000 had6458.375CPU seconds, working set2,537,435,136 bytes, and remained responding. At17:44:26, CPU time was6686.15625 seconds, working set2,648,281,088 bytes, peak4,991,094,784 bytes (4.65GiB). Free Windows physical memory was7,621,892KiB (7.27GiB). The worker accumulated227.78CPU seconds across approximately39seconds of wall time, confirming continued parallel computation.

The diary still had no `SVD Sketch` batch-completion marker and no error. This establishes a live computation, not a completed batch. The author evaluation is substantial even for a sparse input: `BigNormLeft` forms dense Q*(Q'*Ablock), and `BigNormRight` forms dense Q*Qblock' before multiplying A. For square n and returned rank r, those two dense products together require approximately4*n^2*r arithmetic operations per trial, in addition to sparse multiplications and residual norms. Blocking reduces memory, not that arithmetic count. The actual current returned rank and active stack are not exposed by the diary, so no exact audit duration or current stage is inferred.

## Follow-up, 18:06 Asia/Shanghai

At 18:06:26, worker 47000 remained responsive, with 14384.03125 CPU seconds and a working set of 2671546368 bytes. Session 46077 remained active on polling. CPU time increased from the previous observation. The diary still ended at `Generated Matrix`; no complete result tables were available.
