"""Scene cut detection using PySceneDetect."""

from scenedetect import detect, ContentDetector


def detect_scene_cuts(video_path, threshold=27.0):
    """Run PySceneDetect ContentDetector on a video.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    threshold : float
        Content detection threshold (lower = more sensitive).

    Returns
    -------
    list of float
        Scene cut timestamps in seconds.
    """
    scenes = detect(video_path, ContentDetector(threshold=threshold))
    return [scene[0].get_seconds() for scene in scenes]


def map_cuts_to_segments(cut_times, seg_duration, num_segments):
    """Map global scene cut timestamps to per-segment counts.

    Parameters
    ----------
    cut_times : list of float
        Scene cut timestamps in seconds (from detect_scene_cuts).
    seg_duration : float
        Duration of each segment in seconds.
    num_segments : int
        Total number of segments.

    Returns
    -------
    list of int
        Number of scene cuts per segment.
    """
    counts = [0] * num_segments
    for t in cut_times:
        idx = int(t // seg_duration)
        if 0 <= idx < num_segments:
            counts[idx] += 1
    return counts
