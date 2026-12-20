# 3.0e monitor log

**FLAG 2026-12-11 20:16: the trainer is gone after update 5 (run-update 4), at 20:15:19, far short of 120 updates / 10:28.** No python process names run.toml. watch/reaper.log: "20:15:19 the trainer exited", "20:15:22 done: nothing of the run is left". trainer.log after "update 5 done" holds only worker-process Tracebacks (BrokenPipeError [WinError 109] The pipe has been ended; EOFError at `remote.recv()` in multiprocessing/connection.py) from Process-20..30; no error from the trainer itself, no nan. I could not read from the files why it exited (no stop line, no signal text). No check had started (no checks\ folder). Not touched; a resume is only on the owner's word.

## 2026-12-11 19:52
- Trainer alive: python process 36152, started 19:28:45, naming docs\runs\3.0e\run.toml.
- trainer.log: "update 2 done: run-update 1" (update 1 = run-update 0). No Traceback/Error/nan seen in the tail.
- checks\ folder does not exist yet (first check due at run-update 20).

## 2026-12-11 20:16
- Updates 3, 4, 5 finished (run-update 2, 3, 4) by 20:15. Then the trainer exited (see flag). metrics.jsonl last written 20:08:32; trainer.log last write 20:15:17. Monitor stopped.

## 2026-12-11 21:55 (restart, W-139)
- Trainer alive: python 23672, started 21:50:11, run.toml; reaper 20788 watching. trainer.log at 21:50:24 shows setup only (no rollout/update line yet, no Traceback/nan); first update not done. checks\ not yet (first at run-update 20). Earlier flag (20:16) was the stopped first start.

## 2026-12-11 21:58 (monitor session start)
- Trainer 23672 alive (since 21:50:11). Readout: no update of the run's own yet; trainer.log written 1.5 min ago. Plan: card as written; first check at run-update 20.

## 2026-12-11 22:29
- Trainer 23672 alive. Update 5 (run-update 4) done, ~7 min/update. No Traceback/nan (one 'refused' word is a stat in the update-1 line). mean_err 3.6e-6 to 7.5e-6 (limit 0.001). No-lightning games: target lightning 0 of readings at all 5 updates (change 19 mask holds). rail shots/min owning rail (no-LG games) 1.66 -> 1.08, falling, near the 1/min line. No check yet.

## 2026-12-11 23:00
- Trainer 23672 alive; update 9 (run-update 8) done, log written 4 min ago. No Traceback/nan (the 'refused' stat only). mean_err max 1.2e-5. Lightning target in no-LG games 0 at all 9 updates. Rail shots/min owning rail (no-LG) 1.03-1.29, 1.05 now: at the 1/min line. Real-game lightning frag share 0.88 (was 0.77 at update 1 and 0.81 at 5), rail frag share 0.007. No check yet.

## 2026-12-11 23:30
- Trainer 23672 alive; update 14 (run-update 13) done, log 1 min old. No Traceback/nan (refused stat only). mean_err max 1.1e-5. Rail shots/min owning rail (no-LG) 1.004 at u14. Real-game lightning frag share 0.83, rl 0.13, rg 0.004. No check yet.

## 2026-12-12 00:00
- Trainer 23672 alive; update 18 (run-update 17) done, log 4 min old. No Traceback/nan. mean_err max 1.7e-5. No-LG lightning target 0 all updates. Rail shots/min owning rail (no-LG): 1.21, 0.95, 0.83, 0.81 over updates 15-18: UNDER 1/min now (card line is judged at u20). Real-game rail pad target share 0.068 (>3%). Real-game lg frag share 0.855. No check yet.

## 2026-12-12 00:26
- Trainer 23672 alive; update 22 (run-update 21) done. Check u265 (run-update 20) started 00:08:58, running (no result yet, no FLAG). No Traceback/nan. Rail shots/min (no-LG) 1.15 at u22.

## 2026-12-12 00:47
- Trainer 23672 alive; update 25 (run-update 24) done. Check u265 still running (started 00:08:58, 38 min), 8 per-map job files so far; no FLAG. No Traceback/nan. Rail shots/min (no-LG) 1.21.

## 2026-12-12 01:08
- Trainer alive; update 28 (run-update 27). Check u265 still running at 60 min (16 job result files, newest 12/12/2026 01:00:49). No FLAG, no Traceback/nan. Rail shots/min (no-LG) 1.70. Real lg frag share 0.856.

## 2026-12-12 01:29
- Trainer alive; update 31 (run-update 30). CHECK u265 (run-update 20) done 01:14:51: 41-159, 20.5%, frag share 37.4%, FLAG under 40% (expected per W-129; pre-start was 35-165). Rail shots/min owning rail 1.29 (his) vs 0.23 (control); rail pad target share 0.059; rocket off-point fire 0.90 vs lg 0.56, rail 0.51 vs lg 0.56 (228 frames); crossing rl 0.124 vs 0.120 control. No Traceback/nan.

## 2026-12-12 02:00
- Trainer alive; update 36 (run-update 35), log 1 min old. No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 36. Rail shots/min (no-LG) 1.49-1.75 over u32-36. No new watch.log lines since the u265 FLAG. Real lg frag share 0.80.

## 2026-12-12 02:30
- Trainer alive; update 40 (run-update 39), log 5 min old. Check u285 (run-update 40) started 02:24:38. No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 40. Rail shots/min (no-LG) 1.42; real lg frag share 0.75 (under 90%), rl 0.22.

## 2026-12-12 03:00
- Trainer alive; update 45 (run-update 44), log fresh. Check u285 still running (since 02:24:38). No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 45. Rail shots/min (no-LG) 1.47; real lg 0.78, rl 0.18.

## 2026-12-12 03:30
- Trainer alive; update 49 (run-update 48). CHECK u285 (run-update 40) done 03:29:37: 45-155, 22.5%, frag share 36.2%, FLAG under 40% (expected W-129). Rail pad target 0.057; real-game lg frag share 0.70 (not >90%); rail shots/min owning rail in the check 0.61 (132 trigger frames), no-LG training metric 1.46; rail off-point 0.51 vs lg 0.56; crossing rl 0.118 = control 0.118, rg 0.42 vs 0.32 (135 vs 37 shots). No Traceback/nan.

## 2026-12-12 04:01
- Trainer alive; update 54 (run-update 53), log 1 min old. No new watch.log lines (30). No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 54. Rail shots/min (no-LG) 1.87; real lg 0.70, rl 0.26. Hourly line posted.

## 2026-12-12 04:32
- Trainer alive; update 58 (run-update 57), log 5.5 min old (updates now ~8 min). No new watch.log lines. No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 58. Rail shots/min (no-LG) 1.05; real lg 0.71, rl 0.26.

## 2026-12-12 05:03
- Trainer alive; update 63 (run-update 62). Fade has begun: no_lgpg_p 0.45, lg_dmg_pay 0.325 (were 0.5 / 0.25). Check u305 (run-update 60) started 04:39:46, running. No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 63. Rail shots/min (no-LG) 1.69; real lg 0.69, rl 0.27.

## 2026-12-12 05:34
- Trainer alive; update 67 (run-update 66), log 5.7 min old. Fade: no_lgpg_p 0.35, lg_dmg_pay 0.475. Check u305 still running (since 04:39:46, 54 min). No Traceback/nan. Rail shots/min (no-LG) 1.74; real lg 0.63, rl 0.32.

## 2026-12-12 05:55
- Trainer alive; update 71 (run-update 70); fade no_lgpg_p 0.25, lg_dmg_pay 0.625. CHECK u305 (run-update 60) done 05:40:12: 44-156, 22.0%, frag share 37.6%, FLAG under 40% (expected W-129). rail pad target 0.053; real-game lg frag share 0.65; rail shots/min owning rail in check 0.69 (121 frames); crossing rl 0.1245 vs 0.114, rg 0.50 vs 0.475; off-point rail 0.49 vs lg 0.54. No Traceback/nan; no-LG lightning target 0 at all 71.

## 2026-12-12 06:26
- Trainer alive; update 75 (run-update 74), log 5 min old. Fade no_lgpg_p 0.15, lg_dmg_pay 0.775. No new watch.log lines (45). No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 75. Rail shots/min (no-LG) 1.67; real lg 0.66, rl 0.30.

## 2026-12-12 07:01 (morning report)
- Trainer alive; update 80 (run-update 79), log 7 min old. Fade finished: no_lgpg_p 0.025, lg_dmg_pay 0.9625 (real game from run-update 80). Check u325 (run-update 80) started 06:54:14. 3 checks: 41-159, 45-155, 44-156 (20.5/22.5/22.0%), all flagged under 40% (expected W-129). No Traceback/nan; mean_err max 1.7e-5; no-LG lightning target 0 at all 80. Rail shots/min (no-LG) 2.27, 2.11, 1.73 at u78-80; real lg 0.63, rl 0.30.

## 2026-12-12 07:32
- Trainer alive; update 85 (run-update 84), log 3 min old. Real game fully back (no_lgpg_p 0.0, lg_dmg_pay 1.0). Check u325 running (since 06:54:14). No Traceback/nan; mean_err max 1.7e-5. Real lg frag share 0.62, rl 0.33; lightning far 0.39.

## 2026-12-12 08:03
- Trainer alive; update 89 (run-update 88). CHECK u325 (run-update 80) done 07:58:46: 41-159, 20.5%, frag 36.9%, FLAG under 40% (expected W-129). lg frag 0.64, rl 0.32; rail owned 9%, rail shots/min owning rail 0.63 (104 frames); rail pad target 0.053; lg shots/min 73 vs 138. No Traceback/nan.

## 2026-12-12 08:34
- Trainer alive; update 94 (run-update 93), log 4.5 min old. No new watch.log lines (60). No Traceback/nan; mean_err max 1.7e-5. Real lg frag 0.62, rl 0.30.

## 2026-12-12 09:05
- Trainer alive; update 99 (run-update 98), log 2.5 min old. No new watch.log lines (60). No Traceback/nan; mean_err max 2.2e-5. Real lg frag 0.67, rl 0.28. Hourly line posted.

## 2026-12-12 09:36
- Trainer alive; update 103 (run-update 102), log 6 min old. Check u345 (run-update 100) started 09:09:10, running. No Traceback/nan; mean_err max 2.2e-5. Real lg frag 0.68, rl 0.24.

## 2026-12-12 10:07
- Trainer alive; update 108 (run-update 107), log 2 min old. u345 still running (since 09:09:10). No Traceback/nan; mean_err max 2.2e-5. Real lg frag 0.73, rl 0.21 (lightning share rising again). Hourly line posted.

## 2026-12-12 10:28
- Trainer alive; update 111 (run-update 110). CHECK u345 (run-update 100) done 10:14:49: 54-146, 27.0%, frag 40.6%, FLAG under 40% (expected W-129). Best so far. lg frag 0.71, rl 0.22; rail owned 9%, rail shots/min owning rail 0.74 (117 frames); rail pad target 0.043 (>3%); rail off-point 0.57 vs lg 0.52; crossing rl 0.130 vs 0.106 control, rg 0.34 vs 0.50. No Traceback/nan; mean_err max 2.2e-5.

## 2026-12-12 11:00
- Trainer alive; update 116 (run-update 115), log 1 min old. No new watch.log lines (75). No Traceback/nan; mean_err max 2.2e-5. Real lg frag 0.79 (up from 0.62 at u94), rl 0.14: rockets falling back as lightning returns. Hourly line posted. Final check starts after update 120 (~11:30).

## 2026-12-12 11:29
- TRAINING DONE: update 120 (run-update 119) finished; trainer 23672 exited cleanly at 11:21:21 (reaper.log 'the trainer exited', not a crash; no Traceback/nan). Final check u365 (run-update 120) started 11:21:12 (pid 23780, a finishing helper); expect ~12:27. Last updates: real lg frag 0.81, rl 0.14, lightning far 0.55.

## 2026-12-12 12:25 (final)
- Final check u365 (run-update 120) done 12:20:32: 58-142, 29.0%, frag 42.1%, FLAG under 40% (expected W-129). Reaper: finishing helper ended 12:20:41, 'done: nothing of the run is left'. Six checks: 20.5, 22.5, 22.0, 20.5, 27.0, 29.0%. Final report sent in chat; monitoring ends. STATE.md/WORKLOG have no 3.0e end row yet (W-139 is the start row).
