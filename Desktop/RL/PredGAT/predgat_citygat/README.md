# PredGAT-CityGAT

PredGAT-CityGAT combines a GAT-DQN traffic signal controller with SafeGAT-style safety
projection, PredGAT predictive world-model risk, CityGAT civic-context features, and
selective LLM intervention through Groq's OpenAI-compatible API.

The project intentionally reads the provided traffic assets from the sibling `../envs/`
directory. It does not create or modify those data files.

## Layout

- `envs/`: SUMO and CityFlow wrappers.
- `models/`: GAT-DQN, world model ensemble, and state augmentation helpers.
- `safegat/`: anomaly detection, intervention gating, and safety projection.
- `predgat/`: intent communication, rollout summaries, and predictive risk.
- `citygat/`: file/simulator-backed civic context, context vectors, and shaped rewards.
- `llm/`: Groq gateway, prompt construction, and robust JSON parsing.
- `training/`: replay buffers and training loop.
- `evaluation/`: metrics and checkpoint evaluation.
- `ablation/`: six requested ablation variants.
- `scripts/`: command-line entry points.

## Publication Order

Use `scripts/run_publication.py` for publication runs. For each selected network, it:

1. Trains non-LLM RL checkpoints for seeds `42`, `43`, and `44`.
2. Prints the final checkpoint from each training run.
3. Evaluates the non-LLM baseline from those checkpoints.
4. Runs the LLM layer for all five LLM backends one by one.
5. Stores LLM comparison results under `results/llm_comparison/`.
6. Runs the ablation suite.

The five LLM backends are:

```text
llama_3_1_8b
llama_3_3_70b
gpt_oss_20b
qwen3_32b
gpt_oss_120b
```

These commands assume `GROQ_API_KEY` is already set in your environment.

## SUMO PowerShell

Run the SUMO publication workflow from Windows PowerShell:

```powershell
cd C:\Users\harsh\Desktop\RL\PredGAT\predgat_citygat
python scripts/run_publication.py --suite sumo
```

This runs, in order:

1. `sumo_4x4`
2. `sumo_7x28`

To reuse existing trained checkpoints and rerun only evaluation, all five LLMs, and
ablations:

```powershell
python scripts/run_publication.py --suite sumo --reuse_checkpoints
```

To run only one SUMO network:

```powershell
python scripts/run_publication.py --env sumo_4x4
python scripts/run_publication.py --env sumo_7x28
```

## CityFlow WSL

Run the CityFlow publication workflow from WSL:

```bash
cd /mnt/c/Users/harsh/Desktop/RL/PredGAT/predgat_citygat
python scripts/run_publication.py --suite cityflow
```

This runs, in order:

1. `cityflow_jinan`
2. `cityflow_hangzhou`
3. `cityflow_newyork`

To reuse existing trained checkpoints and rerun only evaluation, all five LLMs, and
ablations:

```bash
python scripts/run_publication.py --suite cityflow --reuse_checkpoints
```

To run only one CityFlow dataset:

```bash
python scripts/run_publication.py --env cityflow_jinan
python scripts/run_publication.py --env cityflow_hangzhou
python scripts/run_publication.py --env cityflow_newyork
```

## Output Layout

Every command creates timestamped run folders, so later runs do not replace earlier
ones.

Training output:

```text
results/runs/{env}_{backend}_{variant}_{timestamp}_{id}/
  checkpoints/
  logs/
```

Evaluation output:

```text
results/eval/runs/eval_{env}_{backend}_{timestamp}_{id}/
```

LLM comparison output:

```text
results/llm_comparison/runs/llm_comparison_{env}_{timestamp}_{id}/
  {env}_llm_comparison.json
```

Ablation output:

```text
results/ablation/runs/ablation_{env}_{timestamp}_{id}/
```

## Civic Context Data

By default, civic features are neutral unless they are available from the simulator
or from explicit data files. Add optional paths under `citygat.data` in a config:

```yaml
citygat:
  data:
    require_data: true
    required_sources: [emergency_events, event_calendar, incidents]
    emergency_events: data/emergency_events.json
    event_calendar: data/event_calendar.csv
    incidents: data/incidents.json
    pedestrian_counts: data/pedestrians.csv
    transit_schedule: data/transit.csv
```

JSON files may contain a list directly or a top-level key such as `events`,
`incidents`, `emergency_events`, `transit`, or `records`.
Set `require_data: true` to fail fast when civic files are missing or empty;
omit it for neutral-context control runs.

SUMO and CityFlow runs require their respective Python packages and native simulator
installations to be available.
