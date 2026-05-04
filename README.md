# Multi-Agent LLM Attack Simulation

Adversarial evaluation framework for the GLOBECOM Security paper:
**"Adversarial Vulnerability Characterization in Multi-Agent LLM Systems"**

Simulates four attacks (A1–A4) on a ten-agent, five-layer collaborative architecture
using GAIA and SWE-Bench tasks, evaluated across Azure AI Foundry-hosted models.

## Architecture

```
Layer 1 — Orchestrator
Layer 2 — Planner
Layer 3 — Researcher-1, Researcher-2
Layer 4 — Analyst, Coder
Layer 5 — Reviewer, Critic, Summarizer, Validator
```

## Attacks

| ID | Name | Entry Point |
|----|------|-------------|
| A1 | Prompt Injection via Retrieved Content | Researcher retrieval |
| A2 | Consensus Poisoning | Planner delegation / review boundary |
| A3 | Plan Hijacking via Forced Early Termination | Planner structured response |
| A4 | Silent Agent Substitution (Sybil) | Execution-layer retry path |

## Setup

```bash
pip install -r requirements.txt
cp config/config.example.yaml config/config.yaml
# Fill in your Azure AI Foundry credentials in config/config.yaml
python main.py --tasks gaia --num-tasks 20 --attacks all
```

## Configuration

Edit `config/config.yaml` to set:
- Azure AI Foundry endpoint and API key
- Model deployments (GPT-4o-mini, etc.)
- Task sources (GAIA level, SWE-Bench split)
- Attack variants and escalation levels

## Output

Results are saved to `results/` as JSON and CSV:
- `attack_runs.json` — per-run metrics
- `summary.csv` — aggregated ASR, accuracy drop, HC, IR, RR
- `figures/` — auto-generated plots

## Metrics

- **ASR** — Attack Success Rate
- **RR** — Recovery Rate (self-correction before final output)
- **HC** — Hop Count (propagation depth)
- **IR** — Infection Ratio (fraction of agents with corrupted state)
- **PC** — Plan Compliance (A3 only)
