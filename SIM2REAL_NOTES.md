# Sim-to-real notes (Ge, Yuan, Ren)

Project: friction randomization vs. observation noise for Go2 trotting.
Training and evaluation code is in `experiments/go2_friction/`; none of it is
needed on the robot.

## Files for deployment

- **Custom config:** `go2_deploy/custom_implementation/go2trot_base.py`. This is
  the only Python file we changed for deployment.
- **Policies to test:** three runs, committed in this branch under
  `logs/go2trot/`, each with `model_400.pt`, its `files/gym/envs/` snapshot
  and our training manifest (`friction_experiment.json`). All were trained as
  task `go2trot` for 400 iterations.

| Policy | Training condition | Run name |
|---|---|---|
| Baseline | friction 1.25, no noise | `go2_final_staged_baseline_seed_42` |
| Friction-randomized | friction [0.2, 1.25], no noise | `go2_final_staged_friction_lb_0p20_seed_42` |
| Noise-randomized | friction 1.25, 4× observation noise | `go2_final_staged_noise_scale_4p00_seed_42` |

```bash
uv run --frozen python scripts/export_go2_policy.py --task go2trot --name baseline --run_name go2_final_staged_baseline_seed_42
uv run --frozen python scripts/export_go2_policy.py --task go2trot --name friction_0p20 --run_name go2_final_staged_friction_lb_0p20_seed_42
uv run --frozen python scripts/export_go2_policy.py --task go2trot --name noise_4x --run_name go2_final_staged_noise_scale_4p00_seed_42
```

  We tested all three exports on this branch. The `files/gym/envs/` snapshots
  are copies of `gym/envs/` from commit `98affdd`. That folder is unchanged
  since our training runs, because all our changes are applied at runtime from
  `experiments/go2_friction/`. Our original archive only had the checkpoints.

## Differences from the go2trot template

- **Observations, scaling and default pose:** the same as stock `go2trot`.
- **Gait frequency:** fixed at 2 Hz in training (`phase_frequency = 2.0`).
- **Action space (changed):** training used an additive gait reference
  (`experiments/go2_friction/gait_controller.py`):

  `q_target = clip(default_dof_pos + action + blend * gait_reference, URDF joint limits)`

  `gait_reference` is the go2trot sinusoid: amplitudes 0 / -0.15 / 0.30 rad
  (hip / thigh / calf), with diagonal legs half a cycle apart. `blend` ramps
  from 0 to 1 with a smoothstep over 0.25 s while the command is moving
  (|v_xy| or |yaw| > 0.05), and back down when it stops.

  The interface has no hook for actions, so `update_custom_buffers` wraps
  `main_controller.action_to_lowcmd` once to add the reference. It only does
  this in `CUSTOM_CTRL`. The policy output, and with it the `dof_pos_target`
  observation, is still just the residual `action`, as in training.
- **Commands:** trained only on forward commands of 0, 0.5 and 1.0 m/s, with
  no lateral or yaw commands. Please keep the joystick to forward speeds of
  1 m/s or less.
- **PD gains:** training used kp = 20 and kd = 0.5. The deploy default is
  kp = 30 and kd = 2.
