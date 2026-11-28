from . import Planner


class SapienPlanningWorld:
    def __init__(self, scene, articulations=(), *a, **k): self.scene, self.articulations = scene, list(articulations)


class SapienPlanner(Planner):
    def __init__(self, planning_world, move_group, *a, **k): super().__init__(move_group=move_group)
