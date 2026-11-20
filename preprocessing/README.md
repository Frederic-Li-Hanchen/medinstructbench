# Preprocessing

The videos are not redistributed. These scripts download them from YouTube and prepare them as
the training and inference code expect: `data/videos/<video_id>.mp4` and frames extracted at
0.2 fps in `data/frames/`.

```bash
pip install yt-dlp
python preprocessing/download_videos.py --output_dir data/videos      # 4,285 videos
python preprocessing/extract_frames.py                                # all clips, 0.2 fps
python preprocessing/check_audio_tracks.py --video-dirs data/videos \
    --gt-dir data/medinstruct10k/train --output-prefix audio_check     # optional report
```

| Script | Step |
| --- | --- |
| `download_videos.py` | Downloads the 737 test and 3,548 training videos with yt-dlp; lists the failures. |
| `extract_frames.py` | Extracts the frames of every clip with ffmpeg; training and inference read these frames instead of the video files. |
| `check_audio_tracks.py` | Checks the audio tracks, and reports which clips the training data loader skips for the inputs with audio and why. |
| `reencode_videos.py` | Writes H.264 copies of the videos in AV1 or VP9 (libx264, preset fast, CRF 23) to a separate folder, for baselines whose video reader cannot decode them. Not needed for Qwen2.5-Omni. |
| `check_videos_decord.py` | Checks that every test video can be decoded with decord. |
| `describe_videos.py` | Lists the videos with the duration, codecs, resolution, size and SHA-256 of the local files. |
| `check_availability.py` | Checks which videos are still public on YouTube (one light request per video, about 10 minutes for all). |

## Files used for the paper

[`data/videos.csv`](../data/videos.csv) describes the 4,285 video files read by the Qwen2.5-Omni
runs (training and test) and used for the WhisperX transcripts: duration, codecs, resolution,
frame rate, size and SHA-256. These are the files as downloaded: 344 videos are AV1 and one is VP9,
which ffmpeg decodes for the frame extraction.

The baselines whose video readers cannot decode AV1 or VP9 (TRACE, ChronusOmni, MedGRPO,
TimeChat-Captioner) read H.264 copies of the 165 test videos in these formats, made with
`reencode_videos.py`'s settings (same duration and resolution; AAC audio copied, the Opus audio
of the VP9 video converted to AAC); the codec,
height, size and SHA-256 of these copies are in the `baseline_copy_*` columns. All other files
are those of `data/videos.csv`. The WhisperX transcripts of the cascades were made from the same
audio streams.

Running `describe_videos.py` on newly downloaded files and comparing the durations and checksums
with `data/videos.csv` shows which videos differ from the files of the paper. YouTube videos can be
edited or re-encoded after the annotation; a video whose duration differs can have shifted content,
which changes the meaning of the ground truth for its clips. Already in the files of the paper, 9
test videos (28 clips) are shorter than the duration recorded at annotation time (`video_length`),
by 3 to 97 s; no clip extends past the end of its file.

## Availability

[`data/availability.csv`](../data/availability.csv) records which videos were public on YouTube
on 2026-11-20: 13 of the 737 test videos (27 of the 1,974 clips) and 68 of the 3,548 training
videos (180 of the 10,441 clips) were no longer available. Rerun `check_availability.py` for the
current state. Results on a reduced test set should state which clips were left out.
