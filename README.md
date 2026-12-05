Create one GitHub repo, smart-classroom-attention, and add all four people as collaborators.
Folder layout:
capture/      Raphael: camera, face, L2CS, calibration
decision/     Rahul: AttentionDecider, gaze correction, models
dashboard/    Rahul: Streamlit
experiments/  Tamara: lighting, end-to-end tests
data/abt/     Armaan: ABTs (from ABT_handoff.zip)
samples/      shared example CSVs (see section 3)
docs/INTERFACES.md   the contract (section 2)
Branches: everyone works on their own branch (raphael/calibration, rahul/integration, …) and merges through a pull request.
Pull request rule: at least one other person approves before merging. Raphael reviews Rahul's work and Rahul reviews Raphael's, because their code meets at the CSV.
Tasks as GitHub Issues, one per item in the task split, assigned to a person, on a GitHub Projects board with columns To do / Doing / Review / Done