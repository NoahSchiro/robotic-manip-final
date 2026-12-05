"""Scene construction and mechanics: meshcat bootstrap, Drake
diagram assembly, and the overlays drawn onto the running scene."""

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    Box,
    ConstantVectorSource,
    Context,
    Diagram,
    DiagramBuilder,
    LogVectorOutput,
    MeshcatVisualizer,
    MultibodyPlant,
    Parser,
    PiecewisePolynomial,
    RigidBody,
    RigidTransform,
    RotationMatrix,
    StartMeshcat,
    TrajectorySource,
    VectorLogSink,
)
from pydrake.geometry import Meshcat, Rgba

from src.world.iiwa import Q_HOME, Pusher, add_iiwa_and_pusher
from src.world.object import Object, Table, add_object, add_table
from src.world.pdcontroller import ArmPdController

_STATE_LOGGER = "state_logger"
_ARM_REFERENCE = "arm_reference"
_MESHCAT_VISUALIZER = "meshcat_visualizer"

# Color of the ghost showing where the MPC predicts its push leaves the block.
PREDICTION_COLOR = (0.95, 0.80, 0.15)
PREDICTION_PATH = "prediction"


class Sim:
    meshcat: Meshcat | None
    time_step: float
    headless: bool

    def __init__(self, headless: bool, time_step: float, record: bool = False) -> None:
        """Set up the run's pacing and its Meshcat server: none when headless,
        unless `record` needs one for a replay (then no browser is awaited)."""
        self.time_step = time_step
        self.headless = headless
        self.meshcat = None
        if headless and not record:
            return
        # StartMeshcat lives in pydrake's unannotated _geometry_extra.py,
        # so strict mypy sees the call as untyped.
        self.meshcat = StartMeshcat()  # type: ignore[no-untyped-call]
        if headless:
            return
        # Wait for connect, or timeout and run anyhow.
        deadline = time.time() + 10.0
        while time.time() < deadline and self.meshcat.GetNumActiveConnections() == 0:
            time.sleep(0.1)


def build_diagram(
    time_step: float,
    obj: Object,
    table: Table,
    pusher: Pusher,
    meshcat: Meshcat | None = None,
    q_ref: PiecewisePolynomial | None = None,
    log_period: float | None = None,
) -> tuple[Diagram, MultibodyPlant]:
    """Assemble the scene (arm with stick, table, block) plus the arm controller.

    With `q_ref`, the arm follows it from a source arm_reference finds.  With
    `log_period`, the plant state is also logged at that period, in a logger
    state_logger finds."""
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=time_step)
    parser = Parser(plant)

    # The arm with its stick, bolted to the world at the origin.
    add_iiwa_and_pusher(pusher, plant, parser)
    # The table, welded down with its top surface at z = 0.
    add_table(table, plant, parser)
    # The block, a free body; its pose gets set per-run via place_object.
    add_object(obj, parser)

    plant.Finalize()

    iiwa = plant.GetBodyByName("iiwa_link_0").model_instance()
    q_start = Q_HOME if q_ref is None else q_ref.value(0.0).ravel()
    plant.SetDefaultPositions(iiwa, q_start)

    controller = builder.AddSystem(ArmPdController(plant))
    builder.Connect(plant.get_state_output_port(), controller.get_input_port(0))
    if q_ref is None:
        reference = builder.AddSystem(
            ConstantVectorSource(np.concatenate([Q_HOME, np.zeros(len(Q_HOME))]))
        )
    else:
        reference = builder.AddSystem(
            TrajectorySource(q_ref, output_derivative_order=1)
        )
        reference.set_name(_ARM_REFERENCE)
    builder.Connect(reference.get_output_port(), controller.get_input_port(1))
    builder.Connect(controller.get_output_port(), plant.get_actuation_input_port())

    if log_period is not None:
        logger = LogVectorOutput(plant.get_state_output_port(), builder, log_period)
        logger.set_name(_STATE_LOGGER)

    if meshcat is not None:
        visualizer = MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)
        visualizer.set_name(_MESHCAT_VISUALIZER)

    return builder.Build(), plant


def state_logger(diagram: Diagram) -> VectorLogSink:
    """Get the plant-state logger of a diagram built with `log_period`.

    Raises RuntimeError when `diagram` was built without one.
    """
    logger = diagram.GetSubsystemByName(_STATE_LOGGER)
    assert isinstance(logger, VectorLogSink)
    return logger


def meshcat_visualizer(diagram: Diagram) -> MeshcatVisualizer:
    """Get the Meshcat visualizer of a diagram built with `meshcat`, for
    recording.

    Raises RuntimeError when `diagram` was built without one.
    """
    visualizer = diagram.GetSubsystemByName(_MESHCAT_VISUALIZER)
    assert isinstance(visualizer, MeshcatVisualizer)
    return visualizer


def run_recorded[T](diagram: Diagram, record: bool, body: Callable[[], T]) -> T:
    """Run `body`, recording `diagram`'s Meshcat frames when `record` is set.
    Frames are keyed on simulation time, which stands still while the run
    plans and estimates between pushes, so the replay skips those pauses."""
    if not record:
        return body()
    visualizer = meshcat_visualizer(diagram)
    visualizer.StartRecording()
    result = body()
    visualizer.PublishRecording()
    return result


def write_replay(meshcat: Meshcat, path: Path) -> None:
    """Save `meshcat`'s scene and published recording as a standalone HTML
    file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(meshcat.StaticHtml())


def arm_reference(diagram: Diagram) -> TrajectorySource:
    """Get the arm's reference source of a diagram built with `q_ref`.

    Raises RuntimeError when `diagram` was built without one.
    """
    reference = diagram.GetSubsystemByName(_ARM_REFERENCE)
    assert isinstance(reference, TrajectorySource)
    return reference


def place_object(plant: MultibodyPlant, context: Context, obj: Object) -> RigidBody:
    """Rest the block on the table top at its start pose, returning the body
    for later pose queries."""
    X_WO = obj.x_wo()
    object_body = plant.GetBodyByName(
        obj.body_box, plant.GetModelInstanceByName(obj.name)
    )
    plant.SetFreeBodyPose(context, object_body, X_WO)
    return object_body


def show_ghost(
    meshcat: Meshcat,
    obj: Object,
    X_WG: RigidTransform,
    prefix: str,
    color: tuple[float, float, float],
    time_in_recording: float | None = None,
) -> None:
    """Draw a translucent ghost of the block at `X_WG` under `prefix`.  The
    parts are drawn once and the ghost is moved as a whole, so when Meshcat
    is recording, `time_in_recording` (s of sim time) records each move; a
    ghost first drawn mid-recording is hidden until then."""
    r, g, b = color
    first = not meshcat.HasPath(f"{prefix}/0")
    if first:
        for i, (part, center) in enumerate(zip(obj.parts, obj.body_part_centers())):
            sx, sy = part[:2]
            path = f"{prefix}/{i}"
            meshcat.SetObject(path, Box(sx, sy, obj.height), Rgba(r, g, b, 0.35))
            meshcat.SetTransform(path, RigidTransform(center))
        if time_in_recording is not None:
            meshcat.SetProperty(prefix, "visible", False, 0.0)
    meshcat.SetTransform(prefix, X_WG, time_in_recording)
    meshcat.SetProperty(prefix, "visible", True, time_in_recording)


def show_object_goal(meshcat: Meshcat, obj: Object) -> None:
    """Draw a translucent ghost of the block at its goal pose."""
    show_ghost(meshcat, obj, obj.x_wg(), "goal", obj.color)


def show_prediction(
    meshcat: Meshcat,
    obj: Object,
    pose: np.ndarray,
    time_in_recording: float | None = None,
) -> None:
    """Draw a translucent ghost of the block at planar `pose` (x, y, yaw),
    where the MPC predicts its chosen push leaves it; `time_in_recording`
    as in show_ghost."""
    x, y, yaw = pose
    X_WP = RigidTransform(RotationMatrix.MakeZRotation(yaw), np.array([x, y, 0.0]))
    show_ghost(meshcat, obj, X_WP, PREDICTION_PATH, PREDICTION_COLOR, time_in_recording)
