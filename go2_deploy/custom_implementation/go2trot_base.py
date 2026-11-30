import math
import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State


# Deployment of the go2_final_staged_* friction/noise policies
# (experiments/go2_friction). Observations, scaling and default posture are the
# stock go2trot ones. The action space is NOT: training used the "additive"
# gait controller in experiments/go2_friction/gait_controller.py, which adds a
# sinusoidal trot reference to the PD target and clips it to the joint limits:
#
#   q_target = clip(default_dof_pos + action + blend * gait_reference)
#
# The policy output (and so the dof_pos_target observation) is still only the
# residual `action`; the reference is added when building the LowCmd_.
class Go2TrotBase(CustomConfig):
    task_name = "go2trot"

    # Observation that goes into the network
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "commands",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
    ]

    # Length of observation vector piece (dimensions)
    custom_obs_sizes = {
        "phase_obs": 2,
        "phase_frequency": 1,
    }

    # Default joint angles (rad): FL, FR, RL, RR; hip, thigh, calf in each leg
    default_dof_pos = 4 * [0.0, 0.96, -1.36]

    class DeployScaling:
        base_ang_vel = 0.3
        base_lin_vel = 0.4
        dof_vel = 4 * [2.0, 2.0, 4.0]
        base_height = 0.3
        dof_pos = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_obs = dof_pos
        dof_pos_target = 4 * [0.2, 0.3, 0.3]
        tau_ff = 4 * [23.7, 23.7, 45.43]
        commands = [3, 1, 3]

    # Additive gait reference (go2trot_config.control and gait_controller.py).
    # Training fixed the gait frequency at 2 Hz.
    phase_frequency = 2.0
    # Leg phase offsets in cycles (FL, FR, RL, RR): diagonal pairs move together
    gait_phase_offsets = [0.0, 0.5, 0.5, 0.0]
    gait_joint_offsets = 4 * [0.0, 0.0, 0.0]
    gait_joint_amplitudes = 4 * [0.0, -0.15, 0.30]
    # Seconds to blend the reference in (smoothstep) once a command is moving
    ramp_s = 0.25
    # m/s for planar speed, rad/s for yaw
    motion_threshold = 0.05
    # URDF joint limits (rad), FL, FR, RL, RR; hip, thigh, calf in each leg
    joint_limits_low = 2 * [-1.0472, -1.5708, -2.7227] + 2 * [-1.0472, -0.5236, -2.7227]
    joint_limits_high = 2 * [1.0472, 3.4907, -0.83776] + 2 * [1.0472, 4.5379, -0.83776]

    def __init__(self):
        self._dof_phase_offsets = (
            2 * math.pi * torch.tensor(self.gait_phase_offsets).repeat_interleave(3)
        )
        self._gait_joint_offsets = torch.tensor(self.gait_joint_offsets)
        self._gait_joint_amplitudes = torch.tensor(self.gait_joint_amplitudes)
        self._default_dof_pos = torch.tensor(self.default_dof_pos)
        self._joint_limits_low = torch.tensor(self.joint_limits_low)
        self._joint_limits_high = torch.tensor(self.joint_limits_high)

    # Initialize any custom buffers your implementation uses (for 1 environment)
    def get_custom_buffers_dict(self):
        buffer_dict = {
            "phase_frequency": self.phase_frequency,
            "phase": 0.0,
            "gait_ramp": 0.0,
            "gait_blend": 0.0,
            "gait_reference": torch.zeros(12),
            "last_gait_update_t": None,
            "gait_reference_installed": False,
        }

        return buffer_dict

    # Define how your custom buffers should be updated at the control frequency
    def update_custom_buffers(self, main_controller, t):
        main_controller.phase = (
            2 * math.pi * main_controller.phase_frequency * t % (2 * math.pi)
        )

        if not main_controller.gait_reference_installed:
            self._install_gait_reference(main_controller)

        last_t = main_controller.last_gait_update_t
        dt = 0.0 if last_t is None else t - last_t
        main_controller.last_gait_update_t = t

        # Ramp up while moving and down while standing; start from zero each
        # time the policy takes over, as at an episode reset in training.
        if main_controller._state != State.CUSTOM_CTRL:
            main_controller.gait_ramp = 0.0
        else:
            command = main_controller.last_command
            moving = (
                command[:2].square().sum().item() > self.motion_threshold**2
                or abs(command[2].item()) > self.motion_threshold
            )
            step = dt / self.ramp_s if moving else -dt / self.ramp_s
            main_controller.gait_ramp = min(
                max(main_controller.gait_ramp + step, 0.0), 1.0
            )
        u = main_controller.gait_ramp
        main_controller.gait_blend = u * u * (3 - 2 * u)

        main_controller.gait_reference = (
            self._gait_joint_offsets
            + self._gait_joint_amplitudes
            * torch.sin(main_controller.phase + self._dof_phase_offsets)
        )

    # Add the blended gait reference to the policy offset, then clip the total
    # target to the joint limits, only while the policy is in control.
    def _install_gait_reference(self, main_controller):
        policy_offset_to_lowcmd = main_controller.action_to_lowcmd

        def action_to_lowcmd(action):
            if main_controller._state == State.CUSTOM_CTRL:
                action = self.pd_offset(
                    action, main_controller.gait_blend, main_controller.gait_reference
                )
            return policy_offset_to_lowcmd(action)

        main_controller.action_to_lowcmd = action_to_lowcmd
        main_controller.gait_reference_installed = True

    # Offset from default_dof_pos that is actually sent to the motors
    def pd_offset(self, action, gait_blend, gait_reference):
        target = self._default_dof_pos + action + gait_blend * gait_reference
        target = target.clamp(min=self._joint_limits_low, max=self._joint_limits_high)
        return target - self._default_dof_pos

    # Return a dict mapping observation names to functions that generate the observation
    # pieces
    def get_custom_obs_pieces(self):
        obs_pieces = {
            "phase_obs": self._get_obs_phase_obs,
            "phase_frequency": self._get_obs_phase_frequency,
        }
        return obs_pieces

    # Return the phase observation piece of the observation vector
    @staticmethod
    def _get_obs_phase_obs(main_controller, lowstate_msg):
        phase = torch.tensor([main_controller.phase])
        return torch.tensor([torch.sin(phase), torch.cos(phase)])

    # Return the phase frequency observation piece
    @staticmethod
    def _get_obs_phase_frequency(main_controller, lowstate_msg):
        return torch.tensor([main_controller.phase_frequency])
