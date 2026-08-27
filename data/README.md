# Dataset Setup

The raw dataset is **not** included in this repository for the privacy of the subject.

## Structure expected

After downloading / recording your own data, place files as follows:

```
data/
├── sentence_list.csv
└── videos/
    └── raw/
        ├── S01-01.mp4
        ├── S01-02.mp4
        └── ...
```

## sentence_list.csv format

| Column | Description |
|---|---|
| `video_path` | Relative path **without extension** (e.g. `videos/raw/S01-01`) |
| `sentence`   | Indonesian sentence (e.g. `Aku bangun jam sepuluh.`) |

## BISINDO dataset used in this project

This project was developed using a custom BISINDO dataset of **900 videos**
across **30 Indonesian sentences**, recorded at 30 fps with one signer per
video. Each sentence has 30 recordings.  Sentences range from 2 to 6 words in length.
