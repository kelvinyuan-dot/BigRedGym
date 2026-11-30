# Sim-to-real notes (Ge, Yuan, Ren)

Project: friction randomization vs. observation noise for Go2 trotting.
Training and evaluation code is in `experiments/go2_friction/`; none of it is
needed on the robot.

## Files for deployment

- **Custom config:** `go2_deploy/custom_implementation/go2trot_base.py`. This is
  the only Python file we changed for deployment.
- **Policies:** 14 runs, all trained as task `go2trot` for 400 iterations. They
  are saved as `logs/go2_final_staged_<condition>_seed_<42|43>/staged_research_v2/model_400.pt`,
  with the env snapshot in `files/gym/envs/` next to the checkpoint. To export
  one, copy its run folder to `logs/go2trot/<run_name>/`. We will say which
  policies we want to test when we book.

| Training condition | Run prefix |
|---|---|
| Baseline (friction 1.25) | `go2_final_staged_baseline` |
| Friction [0.6, 1.25] | `go2_final_staged_friction_lb_0p60` |
| Friction [0.4, 1.25] | `go2_final_staged_friction_lb_0p40` |
| Friction [0.2, 1.25] | `go2_final_staged_friction_lb_0p20` |
| Observation noise 1× / 2× / 4× | `go2_final_staged_noise_scale_1p00` / `2p00` / `4p00` |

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
