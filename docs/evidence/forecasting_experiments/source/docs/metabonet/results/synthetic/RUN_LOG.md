# Run log: smoke test W41

Dated events, newest last. The current state is in [README.md](README.md).

- 2026-10-14 17:50Z, laptop seat. Anton asked for a smoke test of whether simglucose and Tidepool
  models help a 24-hour past-only CITRAS forecaster, using the free capacity, and approved skipping the
  full corrected-iLet monitor, leaving AI-READI out and interrupting any inpainter or future-covariate
  arm for it. Read both simulator repositories and the trainer. Measured on the laptop: stock
  simglucose takes 1.9 s per simulated patient-day on one core.
- 2026-10-14, laptop seat. Wrote the model-channel kernels and checked them against Tidepool's package
  (9 tests pass), the cohort generator, the realism metrics, the tree benefit check and the report
  command, and ran each once on tiny inputs. Nothing has run on the server.
- 2026-10-14 18:17Z, laptop seat. Pushed everything as 9b1e630b5 (code, 15 tests, rows W41.1 to W41.4,
  W41.A, W41.B, W41.B1, W41.B2, recipes, plan section, this folder). The server's last commit before it
  was the secretary's refresh at 11:05Z, so no server tick has reacted to the push yet. The generated
  views normally refresh every few minutes, which means the secretary loop may not be running; nothing
  in W41 executes until a server session runs the tick.
- 2026-10-14 to 2026-10-15, server. W41.1 failed its realism gate; W41.2 gained 0.025 MARD for the model
  channels (under the 0.03 bar, so W41.4, W41.B2 and W41.B were closed); W41.3 showed CITRAS-FM accepts 0,
  3, 4 and 7 covariates; W41.A scored 17.30 MARD at 60 minutes in 3 h 8 min and trained the default 12-step
  head. Q27 was raised.
- 2026-10-15, laptop seat. Anton answered Q27 with option 1 and asked that pretraining run whether or not
  the realism gate passes, since synthetic experiments are part of the grant. Corrected the generator
  (partial meal logging, under-dosing, automatic micro-boluses, wider priors), rewrote the tuner (one seed
  per trial, spread-aware distance, shrinking steps), added `lowdata-manifest`, three 27-person manifests, a
  paired `report` and `scripts/w41_lowdata.sh`. Added rows W41.1b, W41.S1, W41.LA and W41.LB, re-planned
  W41.B1, and left a request for the requests seat so the GPU arms can take a card. Generator tests pass on
  the laptop (6); nothing new has run on the server.
