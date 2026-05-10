"""Audio handling and syncing."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile

from .config import AUDIO_VIDEO_OFFSET_MS, ENABLE_AUDIO_TRANSCODE_FALLBACK

try:
    from PyQt5 import QtCore, QtMultimedia
    QT_AUDIO_AVAILABLE = True
except ImportError:
    QtCore = None
    QtMultimedia = None
    QT_AUDIO_AVAILABLE = False


def get_audio_tracks(video_path: str) -> list:
    """
    Get list of audio tracks from a video file.
    
    Returns list of dicts with track info:
    [{'index': 0, 'language': 'eng', 'title': 'English', 'codec': 'aac'}, ...]
    """
    try:
        import imageio_ffmpeg
        ffprobe_bin = os.path.join(
            os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe()),
            'ffprobe.exe' if sys.platform == 'win32' else 'ffprobe'
        )
    except Exception:
        return []

    if not os.path.exists(ffprobe_bin):
        # Fallback: try ffprobe in PATH
        ffprobe_bin = 'ffprobe.exe' if sys.platform == 'win32' else 'ffprobe'

    try:
        result = subprocess.run(
            [ffprobe_bin, '-v', 'error', '-select_streams', 'a', '-show_entries',
             'stream=index,codec_type,codec_name,tags=language,tags=title',
             '-of', 'json', video_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        
        if result.returncode != 0:
            return []
        
        data = json.loads(result.stdout)
        tracks = []
        
        for stream in data.get('streams', []):
            if stream.get('codec_type') == 'audio':
                idx = stream.get('index', 0)
                lang = stream.get('tags', {}).get('language', 'und')
                title = stream.get('tags', {}).get('title', '')
                codec = stream.get('codec_name', 'unknown')
                
                track_name = title if title else f"Track {idx} ({lang})"
                tracks.append({
                    'index': idx,
                    'language': lang,
                    'title': title,
                    'codec': codec,
                    'display_name': track_name,
                })
        
        return tracks
    except Exception:
        return []


def prepare_audio_source(video_path: str, audio_track: int = 0) -> str:
    """Return an audio source path compatible with Qt (transcode fallback).
    
    Parameters
    ----------
    video_path : str
        Path to the video file
    audio_track : int
        Index of the audio track to extract (default 0 = first track)
    """
    try:
        import imageio_ffmpeg
    except Exception:
        return video_path

    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        mtime = os.path.getmtime(video_path)
    except OSError:
        return video_path

    sig = f"{video_path}|{mtime}|track{audio_track}".encode("utf-8")
    name = hashlib.sha1(sig).hexdigest()[:12]
    wav_path = os.path.join(tempfile.gettempdir(), f"spectraflow_audio_{name}.wav")
    if os.path.exists(wav_path):
        return wav_path

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        video_path,
        "-map",
        f"0:a:{audio_track}",  # Select specific audio track
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        wav_path,
    ]

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0 and os.path.exists(wav_path):
            print(f"[INFO] Audio track {audio_track} extracted: {wav_path}")
            return wav_path
    except Exception:
        return video_path

    return video_path


def configure_audio_player(audio_player, video_path: str, audio_volume: int, audio_track: int = 0):
    """Configure QMediaPlayer for a video file.
    
    Parameters
    ----------
    audio_player : QMediaPlayer
        The Qt media player instance
    video_path : str
        Path to the video file
    audio_volume : int
        Volume level (0-100)
    audio_track : int
        Index of the audio track to use (default 0)
    """
    if audio_player is None:
        return

    try:
        audio_player.stop()
        audio_source_path = os.path.abspath(video_path)
        if ENABLE_AUDIO_TRANSCODE_FALLBACK:
            audio_source_path = prepare_audio_source(audio_source_path, audio_track)
        media_url = QtCore.QUrl.fromLocalFile(audio_source_path)
        audio_player.setMedia(QtMultimedia.QMediaContent(media_url))
        audio_player.setPosition(0)
        audio_player.setVolume(int(max(0, min(100, audio_volume))))
        try:
            audio_player.setPlaybackRate(1.0)
        except Exception:
            pass
        return audio_source_path
    except Exception as exc:
        print(f"[WARN] Audio media load failed: {exc}", file=sys.stderr)
        return None


def start_audio_playback(audio_player, frame_idx: int, vid_fps: float):
    """Start playback at the given frame index."""
    if audio_player is None:
        return False

    try:
        target_ms = int((frame_idx * 1000.0) / vid_fps) + int(AUDIO_VIDEO_OFFSET_MS)
        audio_player.setPosition(max(0, target_ms))
        try:
            audio_player.setPlaybackRate(1.0)
        except Exception:
            pass
        audio_player.play()
        return True
    except Exception:
        return False
