# Structured Language Planner

This directory contains the language-planning extension for the Habitat
baseline. It is an opt-in layer inside `VLMReasoningAgent`; the official
behaviour remains the default.

## Responsibility boundary

The language planner owns the Language-Action (LA) layer:

- turn an instruction and the initial views into a bounded, pending TODO plan;
- validate the LA direction, `stop`, staircase flag, and backtrack waypoint;
- apply TODO rewrites/additions/removals through deterministic plan memory;
- retry malformed LA output with a small bounded budget;
- re-validate the LA direction after a second-chance backtrack;
- fall back to an available safe direction without ever inventing `STOP` or a
  backtrack target.

It deliberately does not own semantic mapping, visual grounding, depth
geometry, low-level control, success metrics, or independent visual
verification of subgoals/stops. Those stay with the existing evaluator,
perception stack, controllers, and verifier extension.

## Enable for an ablation

Structured planning is disabled by default. Enable it through the existing
Habitat command-line config overrides, after the `run_mp.py` options:

```bash
python run_mp.py \
  --exp-name structured-planner \
  --run-type eval \
  --exp-config vlnce_baselines/config/r2r.yaml \
  PLANNER.ENABLED True
```

Available settings:

| Setting | Default | Meaning |
|---|---:|---|
| `PLANNER.ENABLED` | `False` | Use validated parsing and deterministic plan memory |
| `PLANNER.MAX_TODO_ITEMS` | `16` | Maximum number of TODO items |
| `PLANNER.MAX_RETRIES` | `2` | Additional LA calls after a rejected reply |

The official TODO-memory and second-chance backtrack switches remain
independent: `EVAL.USE_TODO_LIST` and `EVAL.BACKTRACK_SECOND_CHANCE`.

## Offline tests

No Habitat install, model endpoint, GPU, or API key is needed:

```bash
cd sim-code/habitat
python -m unittest discover -s tests -p "test_planner*.py" -v
```
