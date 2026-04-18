"""Pipeline orchestrator — manages step execution, state, and progress reporting."""
import json
import time
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    STOPPING = "stopping"
    AWAITING_REVIEW = "awaiting_review"
    APPROVED = "approved"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepState:
    name: str
    status: StepStatus = StepStatus.PENDING
    progress: float = 0.0       # 0-100
    message: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    output_summary: str = ""    # Short description of what was produced


PIPELINE_STEPS = [
    "download",
    "split",
    "face_recog",
    "analyze",
    "merge_scenes",
    "enhance",
    "bible",
    "guide",
    "narrate",
    "advise",
    "edit",
    "final_merge",
]


class Pipeline:
    """Manages a single project's pipeline execution."""

    def __init__(self, project_dir: str, on_update: Optional[Callable] = None):
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.project_dir / "state.json"
        self.on_update = on_update or (lambda: None)

        # Sub-directories
        self.video_dir = self.project_dir / "video"
        self.chunks_dir = self.project_dir / "chunks"
        self.scenes_dir = self.project_dir / "scenes"
        self.narration_dir = self.project_dir / "narration"
        self.output_dir = self.project_dir / "output"
        for d in [self.video_dir, self.chunks_dir, self.scenes_dir,
                  self.narration_dir, self.output_dir]:
            d.mkdir(exist_ok=True)

        # Load or init state
        self.steps: dict[str, StepState] = {}
        self.settings: dict = {}
        self._load_state()

    def _load_state(self):
        if self.state_file.exists():
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.settings = data.get("settings", {})
            for name in PIPELINE_STEPS:
                s = data.get("steps", {}).get(name, {})
                self.steps[name] = StepState(
                    name=name,
                    status=StepStatus(s.get("status", "pending")),
                    progress=s.get("progress", 0),
                    message=s.get("message", ""),
                    started_at=s.get("started_at", 0),
                    finished_at=s.get("finished_at", 0),
                    error=s.get("error", ""),
                    output_summary=s.get("output_summary", ""),
                )
        else:
            for name in PIPELINE_STEPS:
                self.steps[name] = StepState(name=name)

    def save_state(self):
        data = {
            "settings": self.settings,
            "steps": {name: asdict(s) for name, s in self.steps.items()},
        }
        self.state_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def update_step(self, name: str, _transient: bool = False, **kwargs):
        """Update a step's state and notify the UI.

        For progress-only updates (_transient=True), debounce disk writes to
        once per 0.5s — a face_recog run can fire hundreds of progress ticks
        and each one was forcing a state.json rewrite through Windows AV. WS
        broadcasts still fire every tick so the UI stays live.
        """
        s = self.steps[name]
        for k, v in kwargs.items():
            setattr(s, k, v)

        if _transient:
            now = time.time()
            last = getattr(self, "_last_transient_save", 0.0)
            if now - last >= 0.5:
                self.save_state()
                self._last_transient_save = now
        else:
            self.save_state()
            self._last_transient_save = time.time()

        self.on_update()

    def start_step(self, name: str, message: str = ""):
        self.update_step(
            name,
            status=StepStatus.RUNNING,
            progress=0,
            message=message,
            started_at=time.time(),
            error="",
        )

    def progress_step(self, name: str, progress: float, message: str = ""):
        # Progress updates are high-frequency — debounce the disk write.
        self.update_step(name, _transient=True, progress=progress, message=message)

    def complete_step(self, name: str, summary: str = ""):
        self.update_step(
            name,
            status=StepStatus.AWAITING_REVIEW,
            progress=100,
            message="",
            finished_at=time.time(),
            output_summary=summary,
        )

    def approve_step(self, name: str):
        self.update_step(name, status=StepStatus.APPROVED, message="")

    def fail_step(self, name: str, error: str):
        self.update_step(
            name,
            status=StepStatus.FAILED,
            message=f"Failed: {error[:200]}",
            finished_at=time.time(),
            error=error,
        )

    def reset_step(self, name: str):
        self.update_step(
            name,
            status=StepStatus.PENDING,
            progress=0,
            message="",
            started_at=0,
            finished_at=0,
            error="",
            output_summary="",
        )

    def get_state_dict(self):
        """Return full state as a JSON-serializable dict for the UI."""
        return {
            "project_dir": str(self.project_dir),
            "settings": self.settings,
            "steps": {
                name: {
                    **asdict(s),
                    "duration": (
                        (s.finished_at or time.time()) - s.started_at
                        if s.started_at > 0
                        else 0
                    ),
                }
                for name, s in self.steps.items()
            },
        }
