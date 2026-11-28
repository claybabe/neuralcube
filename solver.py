# 2026 - copyright - all rights reserved - clayton thomas baber

from enum import Enum
from dataclasses import dataclass, field
import torch
from cube import Cube
import numpy as np


class SolveStatus(Enum):
  SOLVED = "SOLVED"
  DEAD = "DEAD"        # Boxed in: all 18 neighbors already visited on this path
  TIMEOUT = "TIMEOUT"  # Reached max_steps without reaching solved


@dataclass
class SolveResult:
  status: SolveStatus
  moves: int
  path: list[int] = field(default_factory=list)
  final_state: tuple = ()


class BaseSolver:
  """Base class for all heuristic search strategies on the Rubik's Cube."""
  def __init__(self, model, max_steps: int = 42, device: str = "cpu"):
    self.model = model
    self.max_steps = max_steps
    self.device = device

  def solve(self, cube: Cube) -> SolveResult:
    raise NotImplementedError("Subclasses must implement solve().")


class GreedySolver(BaseSolver):
  """
  Pure greedy gradient descent.
  
  At each step, ranks all 18 neighbor states by predicted distance ascending.
  Selects the lowest-predicted neighbor that has not been visited in the
  current episode. If all 18 neighbors have already been visited, the search
  is trapped in a local minimum/cycle and terminates as DEAD.
  """
  def __init__(self, model, max_steps: int = 42, device: str = "cpu"):
    super().__init__(model, max_steps, device)

  def solve(self, cube: Cube) -> SolveResult:
    curr_cube = Cube()
    curr_cube.setState(cube.state.copy())

    if curr_cube.isSolved():
      return SolveResult(status=SolveStatus.SOLVED, moves=0, path=[], final_state=tuple(curr_cube.state))

    visited = {tuple(curr_cube.state)}
    actions_taken = []

    for step in range(1, self.max_steps + 1):
      # Probe all 18 adjacent moves
      probe = torch.tensor(curr_cube.getProbe(), dtype=torch.float32, device=self.device)
      with torch.no_grad():
        predictions = self.model(probe).squeeze()

      # Sort actions by predicted distance-to-solved ascending
      sorted_actions = torch.argsort(predictions).cpu().tolist()

      # Find lowest-distance neighbor not already on the current path
      chosen_action = None
      next_state = None

      for action in sorted_actions:
        temp_cube = Cube()
        temp_cube.setState(curr_cube.state)
        temp_cube.act(action)
        candidate_state = tuple(temp_cube.state)

        if candidate_state not in visited:
          chosen_action = action
          next_state = candidate_state
          break

      # Nowhere to go: all 18 neighbor states are already in the path history
      if chosen_action is None:
        return SolveResult(
          status=SolveStatus.DEAD,
          moves=step - 1,
          path=actions_taken,
          final_state=tuple(curr_cube.state)
        )

      # Take the step
      curr_cube.setState(list(next_state))
      visited.add(next_state)
      actions_taken.append(chosen_action)

      if curr_cube.isSolved():
        return SolveResult(
          status=SolveStatus.SOLVED,
          moves=step,
          path=actions_taken,
          final_state=tuple(curr_cube.state)
        )

    # Exceeded max_steps budget
    return SolveResult(
      status=SolveStatus.TIMEOUT,
      moves=self.max_steps,
      path=actions_taken,
      final_state=tuple(curr_cube.state)
    )


class ReverseGreedySolver(BaseSolver):
  """
  Walks physically from Solved (I) toward Target Endpoint (E) while tracking
  the in-distribution inverse state L = E^-1 * S (which walks E^-1 -> I via
  right-multiplication, matching the right-BFS training manifold).
  """
  def __init__(self, model, max_steps: int = 42, device: str = "cpu"):
    super().__init__(model, max_steps, device)
    self._antiaction_map = self._build_antiaction_map()

  def _build_antiaction_map(self) -> dict[int, int]:
    actions_mat = np.array(Cube.actions, dtype=np.int32)
    identity = np.arange(actions_mat.shape[1])
    antiaction_map = {}
    for i in range(18):
      for j in range(18):
        if np.array_equal(actions_mat[j, actions_mat[i]], identity):
          antiaction_map[i] = j
          break
    return antiaction_map

  def solve(self, cube: Cube) -> SolveResult:
    target_state = np.array(cube.state, dtype=np.uint8)
    if cube.isSolved():
      return SolveResult(status=SolveStatus.SOLVED, moves=0, path=[], final_state=tuple(target_state))

    # Exact group inverse E^-1
    inv_state = np.empty_like(target_state)
    inv_state[target_state] = np.arange(len(target_state), dtype=target_state.dtype)

    curr_cube = Cube()
    curr_cube.reset()

    inv_cube = Cube()
    inv_cube.setState(inv_state)

    visited = {tuple(curr_cube.state)}
    actions_from_solved = []

    for step in range(1, self.max_steps + 1):
      # Probe all 18 right-neighbors of E^-1 * S (18/18 in-distribution!)
      probe = torch.tensor(inv_cube.getProbe(), dtype=torch.float32, device=self.device)
      with torch.no_grad():
        predictions = self.model(probe).squeeze()

      sorted_actions = torch.argsort(predictions).cpu().tolist()

      chosen_action = None
      next_curr_state = None

      for action in sorted_actions:
        temp_cube = Cube()
        temp_cube.setState(curr_cube.state)
        temp_cube.act(action)
        candidate_state = tuple(temp_cube.state)

        if candidate_state not in visited:
          chosen_action = action
          next_curr_state = candidate_state
          break

      if chosen_action is None:
        return SolveResult(
          status=SolveStatus.DEAD,
          moves=step - 1,
          path=[self._antiaction_map[m] for m in reversed(actions_from_solved)],
          final_state=tuple(curr_cube.state)
        )

      # Advance Solved -> E and E^-1 -> Solved in lockstep
      curr_cube.setState(list(next_curr_state))
      inv_cube.act(chosen_action)
      visited.add(next_curr_state)
      actions_from_solved.append(chosen_action)

      if np.array_equal(curr_cube.state, target_state):
        # Shoes-and-socks: invert AND reverse to get E -> Solved
        forward_solution = [self._antiaction_map[m] for m in reversed(actions_from_solved)]

        verifier = Cube()
        verifier.setState(target_state)
        for m in forward_solution:
          verifier.act(m)

        return SolveResult(
          status=SolveStatus.SOLVED if verifier.isSolved() else SolveStatus.DEAD,
          moves=len(forward_solution),
          path=forward_solution,
          final_state=tuple(verifier.state)
        )

    return SolveResult(
      status=SolveStatus.TIMEOUT,
      moves=self.max_steps,
      path=[self._antiaction_map[m] for m in reversed(actions_from_solved)],
      final_state=tuple(curr_cube.state)
    )


class BidirectionalGreedySolver(BaseSolver):
  """
  Meet-in-the-middle greedy search.

  Runs a forward frontier (E -> I) and a reverse frontier (I -> E, guided by
  in-distribution probes on E^-1 -> I) simultaneously in a single batched GPU
  forward pass per iteration. Stitches the first physical intersection via:
      solution = fwd_path + reversed(antiaction(rev_path))
  """
  def __init__(self, model, max_steps: int = 42, device: str = "cpu"):
    super().__init__(model, max_steps, device)
    self._antiaction_map = self._build_antiaction_map()

  def _build_antiaction_map(self) -> dict[int, int]:
    actions_mat = np.array(Cube.actions, dtype=np.int32)
    identity = np.arange(actions_mat.shape[1])
    antiaction_map = {}
    for i in range(18):
      for j in range(18):
        if np.array_equal(actions_mat[j, actions_mat[i]], identity):
          antiaction_map[i] = j
          break
    return antiaction_map

  def _find_one_step_bridge(
    self,
    curr_cube: Cube,
    curr_path: list[int],
    opposite_visited: dict[tuple, list[int]],
    is_forward: bool
  ) -> list[int] | None:
    """Checks if any 1-turn neighbor of curr_cube already exists in the opposite frontier."""
    best_solution = None
    for action in range(18):
      temp = Cube()
      temp.setState(curr_cube.state)
      temp.act(action)
      cand_state = tuple(temp.state)

      if cand_state in opposite_visited:
        if is_forward:
          rev_path = opposite_visited[cand_state]
          sol = curr_path + [action] + [self._antiaction_map[m] for m in reversed(rev_path)]
        else:
          fwd_path = opposite_visited[cand_state]
          rev_path = curr_path + [action]
          sol = fwd_path + [self._antiaction_map[m] for m in reversed(rev_path)]

        if best_solution is None or len(sol) < len(best_solution):
          best_solution = sol

    return best_solution

  def _verify_solution(self, target_state: np.ndarray, solution: list[int]) -> SolveResult:
    verifier = Cube()
    verifier.setState(target_state)
    for m in solution:
      verifier.act(m)

    return SolveResult(
      status=SolveStatus.SOLVED if verifier.isSolved() else SolveStatus.DEAD,
      moves=len(solution),
      path=solution,
      final_state=tuple(verifier.state)
    )

  def solve(self, cube: Cube) -> SolveResult:
    target_state = np.array(cube.state, dtype=np.uint8)
    if cube.isSolved():
      return SolveResult(status=SolveStatus.SOLVED, moves=0, path=[], final_state=tuple(target_state))

    # Forward frontier starts at E -> seeks Solved
    fwd_cube = Cube()
    fwd_cube.setState(target_state.copy())

    # Reverse frontier walks Solved -> E in lockstep with inv_cube (E^-1 -> Solved)
    inv_state = np.empty_like(target_state)
    inv_state[target_state] = np.arange(len(target_state), dtype=target_state.dtype)

    rev_cube = Cube()
    rev_cube.reset()

    inv_cube = Cube()
    inv_cube.setState(inv_state)

    fwd_path: list[int] = []
    rev_path: list[int] = []
    fwd_visited: dict[tuple, list[int]] = {tuple(fwd_cube.state): []}
    rev_visited: dict[tuple, list[int]] = {tuple(rev_cube.state): []}

    fwd_alive = True
    rev_alive = True

    for step in range(1, self.max_steps + 1):
      if not fwd_alive and not rev_alive:
        best_path = fwd_path + [self._antiaction_map[m] for m in reversed(rev_path)]
        return SolveResult(
          status=SolveStatus.DEAD,
          moves=step - 1,
          path=best_path,
          final_state=tuple(fwd_cube.state)
        )

      # 1. Free 1-step bridge checks before running the model (catches odd-length meets)
      if fwd_alive:
        bridge = self._find_one_step_bridge(fwd_cube, fwd_path, rev_visited, is_forward=True)
        if bridge is not None:
          return self._verify_solution(target_state, bridge)

      if rev_alive:
        bridge = self._find_one_step_bridge(rev_cube, rev_path, fwd_visited, is_forward=False)
        if bridge is not None:
          return self._verify_solution(target_state, bridge)

      # 2. Single batched GPU forward pass for all alive frontiers (18 or 36 probes)
      probes = []
      if fwd_alive:
        probes.append(torch.tensor(fwd_cube.getProbe(), dtype=torch.float32, device=self.device))
      if rev_alive:
        probes.append(torch.tensor(inv_cube.getProbe(), dtype=torch.float32, device=self.device))

      batch_probe = torch.cat(probes, dim=0)
      with torch.no_grad():
        all_preds = self.model(batch_probe).reshape(-1)

      offset = 0
      fwd_preds = None
      rev_preds = None
      if fwd_alive:
        fwd_preds = all_preds[offset:offset + 18]
        offset += 18
      if rev_alive:
        rev_preds = all_preds[offset:offset + 18]

      # 3. Advance Forward Frontier (E -> I)
      if fwd_alive and fwd_preds is not None:
        chosen_fwd = None
        next_fwd_state = None
        for action in torch.argsort(fwd_preds).cpu().tolist():
          temp = Cube()
          temp.setState(fwd_cube.state)
          temp.act(action)
          cand_state = tuple(temp.state)
          if cand_state not in fwd_visited:
            chosen_fwd = action
            next_fwd_state = cand_state
            break

        if chosen_fwd is None:
          fwd_alive = False
        else:
          fwd_cube.setState(list(next_fwd_state))
          fwd_path = fwd_path + [chosen_fwd]
          fwd_visited[next_fwd_state] = fwd_path

          if next_fwd_state in rev_visited:
            sol = fwd_path + [self._antiaction_map[m] for m in reversed(rev_visited[next_fwd_state])]
            return self._verify_solution(target_state, sol)

      # 4. Mid-step bridge check on rev_cube against the just-updated fwd_visited (catches even-length meets)
      if rev_alive:
        bridge = self._find_one_step_bridge(rev_cube, rev_path, fwd_visited, is_forward=False)
        if bridge is not None:
          return self._verify_solution(target_state, bridge)

      # 5. Advance Reverse Frontier (I -> E in lockstep with E^-1 -> I)
      if rev_alive and rev_preds is not None:
        chosen_rev = None
        next_rev_state = None
        for action in torch.argsort(rev_preds).cpu().tolist():
          temp = Cube()
          temp.setState(rev_cube.state)
          temp.act(action)
          cand_state = tuple(temp.state)
          if cand_state not in rev_visited:
            chosen_rev = action
            next_rev_state = cand_state
            break

        if chosen_rev is None:
          rev_alive = False
        else:
          rev_cube.setState(list(next_rev_state))
          inv_cube.act(chosen_rev)
          rev_path = rev_path + [chosen_rev]
          rev_visited[next_rev_state] = rev_path

          if next_rev_state in fwd_visited:
            sol = fwd_visited[next_rev_state] + [self._antiaction_map[m] for m in reversed(rev_path)]
            return self._verify_solution(target_state, sol)

    best_path = fwd_path + [self._antiaction_map[m] for m in reversed(rev_path)]
    return SolveResult(
      status=SolveStatus.TIMEOUT,
      moves=self.max_steps,
      path=best_path,
      final_state=tuple(fwd_cube.state)
    )


class BeamSearchSolver(BaseSolver):
  """
  Batched Breadth-First Beam Search with Lipschitz Continuity Filtering.

  At each depth, evaluates all 18 neighbors for every state in the active beam
  in a single batched GPU pass. Rejects any child candidate that violates the
  metric graph's 1-move Lipschitz bound:
      h(parent) - h(child) <= max_delta_h

  This prevents Out-Of-Distribution (OOD) heuristic sinks from contaminating
  the beam and pruning true geodesics.
  """
  def __init__(
    self,
    model,
    max_steps: int = 42,
    device: str = "cpu",
    beam_width: int = 16,
    max_delta_h: float = 1.05,
    eval_batch_size: int = 2048,
  ):
    super().__init__(model, max_steps, device)
    self.beam_width = max(1, int(beam_width))
    self.max_delta_h = float(max_delta_h)
    self.eval_batch_size = max(18, int(eval_batch_size))

  def _predict_batched(self, probes_np: np.ndarray) -> np.ndarray:
    num_items = probes_np.shape[0]
    if num_items <= self.eval_batch_size:
      batch = torch.from_numpy(probes_np).to(self.device)
      with torch.no_grad():
        return self.model(batch).reshape(-1).cpu().numpy()

    preds = []
    with torch.no_grad():
      for start in range(0, num_items, self.eval_batch_size):
        chunk = torch.from_numpy(probes_np[start:start + self.eval_batch_size]).to(self.device)
        preds.append(self.model(chunk).reshape(-1).cpu().numpy())
    return np.concatenate(preds, axis=0)

  def solve(self, cube: Cube) -> SolveResult:
    if cube.isSolved():
      return SolveResult(status=SolveStatus.SOLVED, moves=0, path=[], final_state=tuple(cube.state))

    start_state = tuple(cube.state)
    # Beam stores tuples of: (state_tuple, path_list, parent_heuristic_value)
    beam: list[tuple[tuple, list[int], float | None]] = [(start_state, [], None)]
    visited: set[tuple] = {start_state}

    probe_cube = Cube()
    step_cube = Cube()

    for step in range(1, self.max_steps + 1):
      # 1. Collect 18-neighbor probes across the entire active beam
      probe_list = []
      for state, _, _ in beam:
        probe_cube.setState(np.array(state, dtype=np.uint8))
        probe_list.append(np.asarray(probe_cube.getProbe(), dtype=np.float32))

      all_probes = np.concatenate(probe_list, axis=0)  # (len(beam) * 18, input_dim)
      all_preds = self._predict_batched(all_probes)

      # On step 1, infer the root node's h from its best neighbor + 1.0
      if step == 1:
        root_h = float(np.min(all_preds)) + 1.0
        beam = [(b_state, b_path, root_h) for b_state, b_path, _ in beam]

      sorted_flat_indices = np.argsort(all_preds)
      next_beam: list[tuple[tuple, list[int], float]] = []
      fallback_candidates: list[tuple[tuple, list[int], float]] = []

      # 2. Extract top candidates enforcing Lipschitz bound: h(parent) - h(child) <= max_delta_h
      for flat_idx in sorted_flat_indices:
        beam_idx = int(flat_idx // 18)
        action = int(flat_idx % 18)
        child_pred = float(all_preds[flat_idx])

        parent_state, parent_path, parent_h = beam[beam_idx]

        step_cube.setState(np.array(parent_state, dtype=np.uint8))
        step_cube.act(action)
        cand_state = tuple(step_cube.state)

        if step_cube.isSolved():
          return SolveResult(
            status=SolveStatus.SOLVED,
            moves=step,
            path=parent_path + [action],
            final_state=cand_state,
          )

        if cand_state not in visited:
          # Track valid unvisited candidates for fallback
          if len(fallback_candidates) < self.beam_width:
            fallback_candidates.append((cand_state, parent_path + [action], child_pred))

          # Lipschitz filter: reject drops steeper than 1 move (+ tolerance)
          if parent_h is not None and (parent_h - child_pred) > self.max_delta_h:
            continue

          visited.add(cand_state)
          next_beam.append((cand_state, parent_path + [action], child_pred))
          if len(next_beam) >= self.beam_width:
            break

      # Fallback: if every candidate got pruned by Lipschitz, accept the best unvisited states
      if not next_beam and fallback_candidates:
        for cand_state, path, pred in fallback_candidates:
          visited.add(cand_state)
          next_beam.append((cand_state, path, pred))

      if not next_beam:
        return SolveResult(
          status=SolveStatus.DEAD,
          moves=step - 1,
          path=beam[0][1],
          final_state=beam[0][0],
        )

      beam = next_beam

    return SolveResult(
      status=SolveStatus.TIMEOUT,
      moves=self.max_steps,
      path=beam[0][1],
      final_state=beam[0][0],
    )
