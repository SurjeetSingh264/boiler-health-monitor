SYNTHETIC DATA - SIMULATED, NOT PLANT RECORDS. For pipeline and model development only.
Period: 60 days from 2026-01-01 (notional dates).
minute_data.csv : instantaneous value every 60 s, full period. Other values may miss the trip instant.
  In this file trip_flag = 1 means a trip occurred within the 60 s starting at that timestamp.
event_windows_1s.csv : 1-second data, 30 min before to 5 min after each event.
event_log.csv : 24 trips and 24 recovered disturbances. event_time of a recovered disturbance is the disturbance peak.
Labels: trip_flag (1 at trip second), trip_within_next_5min (target), event_id (0 = no event), unit_online.
Do NOT use event_id, trip_flag or unit_online as model inputs. event_log columns are labels, not inputs.
Assumed: draft set point -10.0, trip limits -200.0/200.0 mmWC (applied instantaneously); 6 mills; all values illustrative.
Simplifications: trips are far more frequent than in a real unit; flame signal is one value per elevation;
one disturbance per event; control loops and process physics are not modelled.
Post-trip O2, draft and fan values are not realistic: exclude rows with unit_online = 0 from training.
