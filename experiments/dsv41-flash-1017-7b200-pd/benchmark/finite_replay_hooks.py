"""Process-local adapter for the installed AIPerf 0.14.0 AgentX scheduler."""

import asyncio
import json
from collections import deque
from pathlib import Path


def install(settings):
    from aiperf.common.enums import CreditPhase
    from aiperf.plugin.enums import TimingMode
    from aiperf.timing.config import TimingConfig
    from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
    from aiperf.timing.trajectory_source import Trajectory, TrajectorySource

    from_run = TimingConfig.from_run
    on_tree_drained = AgenticReplayStrategy._on_tree_drained

    @classmethod
    def finite_config(cls, run):
        timing = from_run(run)
        profiles = [phase for phase in timing.phase_configs if phase.phase == CreditPhase.PROFILING]
        if len(profiles) != 1 or profiles[0].timing_mode != TimingMode.AGENTIC_REPLAY:
            raise RuntimeError("Finite replay requires one agentic_replay profiling phase")
        phase = profiles[0].model_copy(update={
            "expected_duration_sec": None,
            "expected_num_sessions": None,
            "total_expected_requests": None,
            "sessions_from_dataset": False,
        })
        return timing.model_copy(update={"phase_configs": [phase]})

    def prepare_trajectories(source):
        metadata = source.dataset_metadata
        roots = list(metadata.sampleable_conversation_ids)
        if len(set(roots)) != len(roots) or not roots:
            raise RuntimeError("AgentX loader returned an empty or duplicated root roster")
        if settings["expected_root_count"] is not None and len(roots) != settings["expected_root_count"]:
            raise RuntimeError(f"Expected {settings['expected_root_count']} roots, loader provided {len(roots)}")
        selected = settings["roots"] or roots
        if len(set(selected)) != len(selected) or set(selected) - set(roots):
            raise RuntimeError("Selected root IDs must be unique members of the loaded corpus")
        if any(not source.get_metadata(root).turns for root in selected):
            raise RuntimeError("Selected corpus contains a root without any turns")

        selected_set = set(selected)
        parents = {}
        for conversation in metadata.conversations:
            for branch in conversation.branches:
                for child in branch.child_conversation_ids:
                    parent = parents.setdefault(child, conversation.conversation_id)
                    if parent != conversation.conversation_id:
                        raise RuntimeError(f"Conversation {child} has multiple parents")
        expected = []
        loader_roots = set(roots)
        for conversation in metadata.conversations:
            conversation_id = conversation.conversation_id
            root = conversation_id
            while root in parents:
                root = parents[root]
            if root not in loader_roots:
                raise RuntimeError(f"No loader root for conversation {conversation_id}")
            if root not in selected_set:
                continue
            for turn_index, turn in enumerate(conversation.turns):
                if turn.no_request:
                    continue
                if turn.source_trace_id is not None and turn.source_trace_id != root:
                    raise RuntimeError(f"Source trace differs from loader root on {conversation_id}/{turn_index}")
                expected.append([root, conversation_id, turn_index, turn.source_kind,
                                 turn.source_outer_idx, turn.source_inner_idx])
        missing = selected_set - {turn[0] for turn in expected}
        if missing:
            raise RuntimeError(f"No requests in manifest for selected roots: {sorted(missing)}")
        if len({tuple(turn[:3]) for turn in expected}) != len(expected):
            raise RuntimeError("Loaded corpus has duplicate request identities")

        path = Path(settings["plan_file"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "dataset": settings["dataset"],
            "corpus_roots": roots,
            "loaded_turn_count": metadata.total_turn_count,
            "selected_roots": selected,
            "expected_requests": expected,
        }, separators=(",", ":")) + "\n", encoding="utf-8")
        temporary.replace(path)
        source.finite_pending_roots = deque(selected)
        source.finite_root_count = len(selected)
        # AIPerf's phase setup requires a trajectory per lane. These are empty
        # histories for setup only. The same native dispatch path as a recycled
        # root starts each real tree at turn zero below.
        return [Trajectory(conversation_id=root, start_turn_index=0)
                for root in selected[:source._concurrency]]

    def next_root(source):
        return source.finite_pending_roots.popleft() if source.finite_pending_roots else None

    def no_completed_prefix(_strategy, _trajectory):
        pass

    async def start_from_turn_zero(strategy):
        if settings["plan_only"]:
            Path(settings["plan_only_marker"]).write_text("No replay credits issued\n", encoding="utf-8")
            strategy.credit_issuer.signal_sending_complete()
            return
        if not strategy._has_tree_registry:
            raise RuntimeError("AgentX tree registry is required to run finite replay")
        strategy.finite_drained_roots = set()
        await asyncio.gather(*(
            strategy._dispatch_recycled_on_lane(lane)
            for lane in range(len(strategy.conversation_source.trajectories))
        ))

    def finish_tree(strategy, root_correlation_id, phase):
        if root_correlation_id not in strategy._root_to_lane:
            raise RuntimeError(f"Tree drained without a known lane: {root_correlation_id}")
        if root_correlation_id in strategy.finite_drained_roots:
            raise RuntimeError(f"Tree drained twice: {root_correlation_id}")
        strategy.finite_drained_roots.add(root_correlation_id)
        on_tree_drained(strategy, root_correlation_id, phase)
        if len(strategy.finite_drained_roots) == strategy.conversation_source.finite_root_count:
            strategy.credit_issuer.signal_sending_complete()

    TimingConfig.from_run = finite_config
    TrajectorySource._build_trajectories = prepare_trajectories
    TrajectorySource.next_recycle_conversation_id = next_root
    AgenticReplayStrategy._seed_trajectory_replay_prefix = no_completed_prefix
    AgenticReplayStrategy._execute_profiling = start_from_turn_zero
    AgenticReplayStrategy._on_tree_drained = finish_tree
