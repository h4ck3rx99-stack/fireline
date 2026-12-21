# THE BLACKOUT — common notes for every worker (read first)

Twist brief: C:/ootyhacks/fireline/data/raw_twist/PS1_THE_BLACKOUT_Participant_Release.pdf.
Not a dataset swap: reconstruct the hidden fire state from unreliable, late, conflicting sensors,
and forecast it. For BLIND01 and BLIND02 at cutoff steps 18/30/42/54/66 (checkpoints.csv), output
per cell p_burning_now, p_affected_now, p_new_affected_3 (30 min), p_new_affected_6 (60 min).
"Newly affected" = unaffected at the cutoff, affected within the horizon. CAL01 has truth at the
same cutoffs (calibration_truth.csv) for development only.

HARD RULE: at cutoff c use only packets with available_step <= c (thermal AND weather). All packet
access goes through `fireline.blackout.contract.available()`. Never filter on event_step alone.

- Contract (LEAD ONLY, do not edit): fireline/blackout/contract.py. Code against its dataclasses,
  column names and Protocols. If the contract blocks you, stop and say so in HANDOFF; don't fork it.
- Raw data is gitignored. Read it (read-only) from C:/ootyhacks/fireline/data/raw_twist/
  (checkpoints, scenario_catalog, sensor_sources, calibration_truth, thermal_packets,
  weather_packets, core_reference/{terrain,resources,weather,historical_transitions}.csv).
- Python: C:/ootyhacks/fireline/.venv-commander/Scripts/python.exe (numpy, pandas, scikit-learn,
  lightgbm, fastapi, pytest). No new packages. Offline. Never paste data into external services.
- Cell ids: C{y*64+x}; C2015 = (31, 31) = the ignition cell. Arrays indexed [y, x]. 100 m cells,
  10-min steps.
- Tests < 20 s; a `__main__` smoke. Deterministic: every random call takes a seed.
- Small commits on your branch in your worktree. When done, write your HANDOFF section (what
  works, how to run, numbers, known gaps), commit, and stop. Do not merge to main (lead merges).
- Do not touch files you don't own. Do not start servers on port 8000 (lead's dashboard).
