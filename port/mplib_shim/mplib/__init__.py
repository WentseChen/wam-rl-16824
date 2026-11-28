"""Pure-Python stand-in for mplib 0.2.1 on aarch64, where no mplib wheel exists.

RoboTwin builds mplib planners for every robot, but policy rollouts (take_action with qpos)
only call Planner.TOPP, a pure-Python toppra routine. TOPP below is copied from mplib 0.2.1
(mplib/planner.py) with its defaults: velocity and acceleration limits of 1 per joint
(RoboTwin passes no limits). Motion planning and IK, used only to generate expert
demonstrations, raise NotImplementedError.
"""
import numpy as np
import toppra as ta
import toppra.algorithm as algo
import toppra.constraint as constraint

__version__ = "0.2.1+shim"


class Pose:
    def __init__(self, p=(0, 0, 0), q=(1, 0, 0, 0)):
        if hasattr(p, "p") and hasattr(p, "q"): p, q = p.p, p.q
        self.p, self.q = np.asarray(p, float), np.asarray(q, float)


def _no(name):
    def f(*a, **k): raise NotImplementedError(f"mplib shim: {name} needs the real mplib (motion planning is not available on aarch64)")
    return f


class Planner:
    def __init__(self, urdf=None, move_group=None, *, srdf=None, user_link_names=(), user_joint_names=(),
                 joint_vel_limits=None, joint_acc_limits=None, **kw):
        self.urdf, self.srdf, self.move_group = urdf, srdf, move_group
        self.user_link_names, self.user_joint_names = list(user_link_names), list(user_joint_names)
        self._vel, self._acc = joint_vel_limits, joint_acc_limits

    def set_base_pose(self, pose): self.base_pose = pose

    def TOPP(self, path, step=0.1, verbose=False):
        dof = path.shape[1]
        vel = np.ones(dof) if self._vel is None else np.asarray(self._vel)
        acc = np.ones(dof) if self._acc is None else np.asarray(self._acc)
        assert dof == len(vel) == len(acc)
        ss = np.linspace(0, 1, path.shape[0])
        path = ta.SplineInterpolator(ss, path)
        instance = algo.TOPPRA([constraint.JointVelocityConstraint(vel), constraint.JointAccelerationConstraint(acc)],
                               path, parametrizer="ParametrizeConstAccel")
        jnt_traj = instance.compute_trajectory()
        if jnt_traj is None:
            raise RuntimeError("Fail to parameterize path")
        ts_sample = np.linspace(0, jnt_traj.duration, int(jnt_traj.duration / step))
        return ts_sample, jnt_traj(ts_sample), jnt_traj(ts_sample, 1), jnt_traj(ts_sample, 2), jnt_traj.duration

    plan_pose = plan_qpos = plan_screw = IK = _no("planning/IK")
    update_point_cloud = remove_point_cloud = _no("point-cloud collision")


from . import pymp, planner  # noqa: E402,F401  (mplib.pymp.Pose is used as an attribute)
