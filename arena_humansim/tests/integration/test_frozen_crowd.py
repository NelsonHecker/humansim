from __future__ import annotations

from collections.abc import Callable

import pytest

pytest.importorskip("rclpy")

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import ModuleConfig, ScenarioConfig, SimulationParams
from arena_humansim_msgs.msg import AgentState as AgentStateMsg
from arena_humansim_msgs.msg import Waypoint as WaypointMsg
from arena_humansim_msgs.msg import Waypoints as WaypointsMsg
from arena_humansim_msgs.srv import SpawnAgents
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose2D as RosPose2D
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock

NS = 1_000_000_000
DT_NS = 50_000_000
EPOCH_NS = 7 * NS
HELD_S = 2.0


def _clock(mgr: AgentManager, ns: int) -> None:
    mgr._subsystem_timer_callback(Clock(clock=Time(sec=ns // NS, nanosec=ns % NS)))


def _set_frozen(mgr: AgentManager, frozen: bool) -> None:
    result = mgr.set_parameters_atomically([Parameter("frozen", Parameter.Type.BOOL, frozen)])
    assert result.successful, result.reason


def _spawn_walker(mgr: AgentManager) -> int:
    msg = AgentStateMsg()
    msg.name = "walker"
    msg.pose = RosPose2D(x=0.0, y=0.0, theta=0.0)
    msg.desired_velocity = 1.3
    msg.radius = 0.3
    msg.agent_type = "adult"
    msg.waypoints = WaypointsMsg(mode=WaypointsMsg.MODE_ONCE, points=[WaypointMsg(pose=RosPose2D(x=20.0, y=0.0, theta=0.0))])
    req = SpawnAgents.Request()
    req.agents.append(msg)
    resp = SpawnAgents.Response()
    mgr._spawn_agents_callback(req, resp)
    assert resp.success, resp.message
    return resp.spawned_ids[0]


def _x(mgr: AgentManager, aid: int) -> float:
    return float(mgr._pool.pos[mgr._pool.idx(aid), 0])


def _manager(manager_factory: Callable[..., AgentManager], name: str = "frozen_crowd") -> AgentManager:
    scenario = ScenarioConfig(name=name, simulation=SimulationParams(seed=1, dt=0.05, max_ticks=0), modules=ModuleConfig())
    return manager_factory(scenario, node_name=f"test_{name}")


def test_frozen_crowd_keeps_its_spawn_poses_while_the_clock_runs(manager_factory: Callable[..., AgentManager]) -> None:
    """A crowd spawned while frozen stays at its spawn poses however long the clock runs, as an episode reset that
    opens unpause windows for the robots needs, and thawing owes no ticks for the held time."""
    mgr = _manager(manager_factory)
    _clock(mgr, EPOCH_NS)
    ticks = mgr._tick_count
    _set_frozen(mgr, True)
    aid = _spawn_walker(mgr)

    held_until = EPOCH_NS + int(HELD_S * NS)
    for ns in range(EPOCH_NS + DT_NS, held_until + 1, DT_NS // 3):
        _clock(mgr, ns)
    assert mgr._tick_count == ticks, "a frozen engine ticked"
    assert _x(mgr, aid) == 0.0, "a frozen agent left its spawn pose"
    frame = mgr._last_frame
    assert frame is not None and aid in list(frame.agent_id), "the held crowd was not published"
    assert frame.header.stamp.sec * NS + frame.header.stamp.nanosec <= held_until, "the held frame ran ahead of the clock"

    _set_frozen(mgr, False)
    _clock(mgr, held_until + DT_NS)
    assert mgr._tick_count == ticks + 1, "thawing ran the ticks of the held time"
    assert _x(mgr, aid) > 0.0, "the thawed agent did not walk"


def test_frozen_crowd_is_independent_of_the_held_duration(manager_factory: Callable[..., AgentManager]) -> None:
    """Twin runs that hold for different wall or sim times start their crowd at identical poses and walk it identically."""
    paths = []
    for held_s in (0.3, 1.7):
        mgr = _manager(manager_factory, f"frozen_crowd_{int(held_s * 10)}")
        _clock(mgr, EPOCH_NS)
        _set_frozen(mgr, True)
        aid = _spawn_walker(mgr)
        held_until = EPOCH_NS + int(held_s * NS)
        _clock(mgr, held_until)
        _set_frozen(mgr, False)
        path = [_x(mgr, aid)]
        for i in range(1, 11):
            _clock(mgr, held_until + i * DT_NS)
            path.append(_x(mgr, aid))
        paths.append(path)
    assert paths[0][0] == paths[1][0] == 0.0
    assert paths[0] == paths[1]
