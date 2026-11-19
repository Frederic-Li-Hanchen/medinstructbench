# Preprocessing

The videos are not redistributed. These scripts download them from YouTube and prepare them as
the training and inference code expect: `data/videos/<video_id>.mp4` and frames extracted at
0.2 fps in `data/frames/`.

```bash
pip install yt-dlp
python preprocessing/download_videos.py --output_dir data/videos      # 4,285 videos
python preprocessing/reencode_videos.py --video_dir data/videos       # AV1/VP9 -> H.264
python preprocessing/check_videos_decord.py --gt-dir data/medinstructbench/test \
    --video-base-dir data/videos --output videos_check.tsv
python preprocessing/extract_frames.py                                # all clips, 0.2 fps
```

| Script | Step |
| --- | --- |
| `download_videos.py` | Downloads the 737 test and 3,548 training videos with yt-dlp; lists the failures. |
| `reencode_videos.py` | Re-encodes the videos whose video stream is not H.264 (YouTube serves some only in AV1 or VP9) with libx264, preset fast, CRF 23, as for the paper. |
| `check_videos_decord.py` | Checks that every test video can be decoded. |
| `check_audio_tracks.py` | Checks the audio tracks, and reports which clips the training data loader skips for the inputs with audio and why. |
| `extract_frames.py` | Extracts the frames of every clip with ffmpeg; training and inference read these frames instead of the video files. |
| `describe_videos.py` | Lists the videos with the duration, codecs, resolution, size and SHA-256 of the local files. |

## Differences with the files of the paper

YouTube videos can be edited, re-encoded or removed after the annotation. `data/videos.csv` lists
the files used for the paper *(coming)*; running `describe_videos.py` on downloaded files and
comparing the durations and checksums shows which videos differ. A video whose duration differs
can have shifted content, which changes the ground truth's meaning for its clips.

In our copies of the test videos, 9 videos (28 clips) are already shorter than the duration
recorded at annotation time (`video_length`), by 3 to 97 s; no clip extends past the end of its
file.
