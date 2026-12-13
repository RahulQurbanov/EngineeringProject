# UML diagrams (report figures 3.2, 3.3, 4.2)

| Figure | File | Source | Render |
|---|---|---|---|
| 3.2 Component diagram | `fig_3_2_component.png` | `comp.dot` | `dot -Tpng -Gdpi=220 comp.dot -o fig_3_2_component.png` |
| 3.3 Sequence diagram (one processing cycle) | `fig_3_3_sequence.png` | `seq.mmd` | `mmdc -i seq.mmd -o fig_3_3_sequence.png -c cfg.json -s 2.5 -b white` |
| 4.2 State machine (attention status of one student) | `fig_4_2_state_machine.png` | `state.dot` | `dot -Tpng -Gdpi=220 state.dot -o fig_4_2_state_machine.png` |

The diagrams follow the code on `integration`: `data_abt_Armaan/time_rules/live_zoom.py` and `attention_time.py`
(final E5 rules: raw angles, optional 60 s personal baseline, direction per second, episode after 10 s, ends after 5 s;
a lost face = not visible and closes an open episode).
