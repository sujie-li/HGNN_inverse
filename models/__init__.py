# models/__init__.py

from .hgnn_stage1 import MotionToPressureHGNN, build_stage1_incidence
from .mlp_stage2 import PressureToFlowMLP, PressureToFlowMLPPerCylinder
from .mlp_stage3 import FlowToValveMLP, FlowToValveMLPPerValve
from .hydraulic_model import HydraulicInverseModel, build_hydraulic_model
from .physics_constraints import (
    ContinuityLoss, 
    ValveFlowLoss, 
    HydraulicPhysicsLoss,
    get_cylinder_areas,
    compute_torque_arm
)

__all__ = [
    'MotionToPressureHGNN',
    'build_stage1_incidence',
    'PressureToFlowMLP',
    'PressureToFlowMLPPerCylinder',
    'FlowToValveMLP',
    'FlowToValveMLPPerValve',
    'HydraulicInverseModel',
    'build_hydraulic_model',
    'ContinuityLoss',
    'ValveFlowLoss',
    'HydraulicPhysicsLoss',
    'get_cylinder_areas',
    'compute_torque_arm',
]
