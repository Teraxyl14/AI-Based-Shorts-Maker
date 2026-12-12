# Shared schemas and constants for Project Aether V1
from .schemas import (
    WordTimestamp,
    SpeakerTurn,
    AudioTranscriptionResult,
    SpatialEvent,
    SceneChange,
    VisualHook,
    FusedTimelineEntry,
    FusedTimeline,
    ClipManifest,
    CuttingManifest,
    ShortCandidate,
    RenderJob,
    PipelineState,
    VideoSegment,
    GenerativeShotSpec,
    GenerativeStoryRequest,
    GenerativeStoryStatus,
)
from . import nats_subjects
from . import paths
from .paths import (
    REPO_ROOT,
    DATA_DIR,
    MODELS_DIR,
    MODEL_CACHE_DIR,
    INPUT_VIDEOS_DIR,
    OUTPUT_SHORTS_DIR,
    NARRATIVE_RENDERS_DIR,
    TMP_DIR,
    PUBLICATION_HISTORY_PATH,
    configure_m_drive_isolation,
)
