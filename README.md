# Footage Finder: AI Video Content Search Engine

Describe a moment in plain English, such as "a dog next to a horse", "kites on the beach" or
"a rocket launch", and jump straight to it in your videos.

Every video you add is cut into shots and scenes. Each moment is checked for animals (with the
species), people, objects and places, and is indexed with a vision-language model, so you can
search by description, by detected label, by spoken words, or with an example picture.

Built as a Neural Networks lab project in Python and PyTorch, with two front ends: a Streamlit app
(`streamlit_app.py`, used for the hosted version) and the original Flask app (`app.py`). It includes our own CNN + GRU
model trained from scratch, and eight lab experiments.

## What it does

| Feature | How |
|---|---|
| Scene-cut detection | HSV colour-histogram distance with a fixed and an adaptive threshold for hard cuts; a one-second look-back catches fades and dissolves and puts the cut in the middle of the transition |
| Scene grouping | Consecutive shots whose average CLIP embeddings are similar (cosine ≥ 0.80) form one scene |
| Animal detection | YOLO11 detector (COCO, 10 animal classes) with counts and bounding boxes |
| Species naming | YOLO11 ImageNet classifier run on each animal crop (398 species, e.g. "German shepherd", "bald eagle") |
| Other animals | The classifier, double-checked by CLIP, also reports animals outside the detector's classes, such as monkeys, butterflies and fish |
| People and objects | YOLO11 detector, 80 COCO classes, with counts |
| Places | CLIP zero-shot recognition over 49 place types (beach, forest, city street, kitchen, outer space, …), plus indoors/outdoors and day/night |
| Search by description | CLIP ViT-B/32 text–image similarity, combined with the detected labels and subtitles |
| Search by picture | Upload an image; moments that look like it are found with CLIP image–image similarity |
| Spoken words | Upload .srt or .vtt subtitles; they are searched with TF-IDF |
| Lab model | Our own CNN + GRU dual encoder (synthetic coloured shapes moving left, right, up or down) |
| Reports | Per-video CSV and JSON of every moment, its tags, counts and boxes |

The search engine understands synonyms and plurals ("puppies" finds dogs, "primate" finds the
baboon), counts ("two horses" ranks moments with exactly two horses higher) and categories
("animal" finds every animal). A query for something the detectors know but that is not in the
footage, such as "an elephant", correctly returns nothing.

## Set up (Python 3.10 or newer)

    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt
    python -m engine.weights       # downloads the AI models once (about 300 MB)

The models are YOLO11n (5.4 MB), YOLO11n-cls (5.5 MB) and CLIP ViT-B/32 DataComp (289 MB),
from the Ultralytics GitHub release assets. If you skip the last step, they download automatically
the first time they are needed. Everything then runs offline on a normal laptop CPU; an NVIDIA GPU
is used automatically if PyTorch can see one.

## Run the web app

    streamlit run streamlit_app.py # Streamlit version, opens http://localhost:8501
    python app.py                  # or the Flask version: http://127.0.0.1:5000

Both use the same engine and the same `data/` library, so a video added in one appears in the other.

The library already contains a 51-second sample video made from 16 real photos (animals, places,
objects), plus three synthetic shape videos for the lab model. Try these searches:
`a dog`, `two animals`, `kites on the beach`, `a bird`, `a monkey`, `a rocket launch`,
`people outdoors`, and with the lab model selected, `red circle moving left`.

If port 5000 is busy (common on macOS), run `PORT=8000 python app.py`
(Windows PowerShell: `$env:PORT=8000; python app.py`).

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository, with this folder as the repository root (so
   `streamlit_app.py`, `requirements.txt`, `packages.txt` and `.streamlit/` are at the top level).
   The four demo videos and their analysis are committed; your own videos and the model weights
   are git-ignored.
2. On [share.streamlit.io](https://share.streamlit.io) choose **Create app**, pick the repository and
   branch, and set **Main file path** to `streamlit_app.py`.
3. Under **Advanced settings** choose any Python from 3.10 to 3.14 (3.12 is the safest). Optionally paste the
   contents of `.streamlit/secrets.toml.example` into **Secrets**, for example `VS_READ_ONLY = "1"`
   for a public demo where visitors cannot add or remove videos.
4. Deploy. The first build takes a few minutes (CPU-only PyTorch is installed from the PyTorch
   index; `packages.txt` adds the system libraries OpenCV needs). The first search then downloads
   the AI models (about 300 MB) once.

Things to know about the hosted version:

- **Storage is temporary.** Community Cloud gives the app a fresh disk whenever it restarts or
  goes to sleep, so videos added through the web page disappear then. Only what is committed to the
  repository (the demo library) is permanent. To keep a video in the hosted library, index it
  locally and commit its `data/videos/<id>.*` file and `data/library/<id>/` folder (add `!` lines
  for them to `.gitignore`, as for the demo videos).
- **Resources are small** (about 2.7 GB of memory and a shared CPU). Uploads are capped at 200 MB
  (`server.maxUploadSize` in `.streamlit/config.toml`) and indexing takes roughly a minute per
  minute of HD video.
- **The library is shared.** Everyone who opens the app sees and can change the same library,
  unless `VS_READ_ONLY` is set.

### Pages

- **Search**: search box, model choice, filters (one video, only moments with animals or
  people) and search by picture. Results are listed beside the player; clicking one plays exactly
  that moment with the detection boxes drawn over the video (in the Streamlit app, over the
  moment's keyframe below the player).
- **Library**: drag and drop videos (MP4, WebM, MOV, MKV, AVI, M4V; several at once) with optional
  subtitles. Indexing runs in the background with a live progress bar. Formats a browser cannot
  play (for example MOV or HEVC) are converted to H.264 MP4 automatically.
- **Video page**: the scene timeline (one tile per moment, white edges at camera cuts, coloured
  lines grouping shots into scenes), every moment with its tags, a summary of every animal,
  person, place and object with clickable time ranges, subtitles, CSV and JSON reports, "Analyse
  again" and "Remove".
- **What's inside**: every label found across the library with an example picture.

## Command line

    python -m engine.cli add my_video.mp4 --subtitles my_video.srt
    python -m engine.cli search "a cat on a sofa"
    python -m engine.cli show my-video
    python -m engine.cli list
    python -m engine.cli remove my-video

## Results

    python evaluate.py ai      # real-photo sample video
    python evaluate.py lab     # lab model on the shape videos
    pip install -r requirements-dev.txt
    python -m pytest -q        # 17 tests, no model weights needed

Measured on the sample video (16 shots, 15 hard cuts and one 1-second dissolve, a 7-second shot,
slow zoom and pan in every shot), searching within that video:

| Measure | Result |
|---|---|
| Scene-cut detection (±0.5 s) | precision 100%, recall 100% |
| Animal detection (dog, horse, bird, cat, giraffe, zebra, monkey, butterfly) | precision 100%, recall 100% |
| Object and person recall | 100% |
| Place label accuracy | 6 / 6 |
| Text search, 16 queries | Recall@1 94%, Recall@5 100%, MRR 0.97 |
| Held-out text search, 16 paraphrased queries | Recall@1 94%, Recall@5 100% |
| Queries for things not in the video | 8 / 8 return no result |
| Lab model, 24 queries | Recall@1 100%, Recall@5 100% |
| Indexing speed | 51 s of 960×540 video in about 20 s on a 2-core CPU |

The two misses: "an old temple" ranks the palace with birds first and the temple second (both
are historic buildings), and "someone riding" ranks the dog-and-bicycle shot above the woman with
her horse. The thresholds were tuned on the first set of queries; the held-out queries and the
absent-thing queries were written afterwards and not used for tuning.

## How it works

1. **Read** the video once, sampling about 8 frames per second.
2. **Cut** the video into shots where the colour histogram changes sharply (see the table above).
   Shots longer than 5 seconds are split into searchable moments of up to 5 seconds.
3. **Analyse** three keyframes of each moment:
   - CLIP encodes them into a 512-d vector (average of the three).
   - CLIP compares that vector with text prompts for 49 places (prompt ensembling over three
     templates, softmax at CLIP's temperature of 100).
   - YOLO11 detects people, animals and objects; the classifier names each animal's species.
4. **Group** consecutive shots that look alike into scenes, and save everything to
   `data/library/<video>/` (metadata, vectors, thumbnails).
5. **Search**: each moment's score is

       0.55 × CLIP relevance + 0.45 × label match × gate + 0.30 × subtitle match

   where CLIP relevance rescales the cosine similarity from 0.12–0.30 to 0–1, the label match
   checks the animals, species, places and objects named in the query (with synonyms and counts),
   and the gate (0.5 to 1, from CLIP relevance) stops a label alone from ranking an unrelated
   moment highly, so "a car accident" does not match a parked car. Neighbouring moments of the
   same shot are merged, and results below 0.30 are hidden.

## Lab experiments

    cd experiments
    python exp1_nn_from_scratch.py      # then the other exp*.py files

| File | Syllabus item | What it shows | Result |
|---|---|---|---|
| exp1_nn_from_scratch | 1: NN without libraries | Backpropagation on XOR | All 4 cases correct |
| exp2_learning_rules | 2: Learning mechanisms | Hebbian, perceptron, delta, competitive, SGD/Momentum/Adam | AND gate learnt by all three supervised/Hebbian rules |
| exp3_4_perceptrons | 3, 4: SLP and MLP | Binary and multiclass digits | Binary 91.6% vs 96.7%; 10-class 96.4% vs 97.3% |
| exp5_dnn | 5: DNN | Depth, batch-norm, dropout | 96.4% to 97.6% |
| exp6_cnn | 6: CNN | CNN from scratch; transfer learning with frozen pre-trained networks | Scratch 98.7%; frozen CLIP ViT-B/32 + linear layer 100% on circle/square/triangle; ResNet18, MobileNetV3 and VGG11 print their own scores (weights download from PyTorch on first run) |
| exp7_rnn | 7: RNN | Motion direction: frame average vs RNN, GRU, LSTM | Frame average 51.8%, all RNNs 100% |
| exp8_compare | Outcome 5 | DNN vs CNN vs RNN | 96.7% / 98.7% / 97.6% |

The lab search model (`engine/models.py`) is a dual encoder: a CNN with x,y coordinate channels
reads each frame, a GRU reads the frame sequence, and a second GRU reads the query. Contrastive
(CLIP-style) training puts matching clips and captions close together in a 64-d space.
Retrain it with `python -m engine.train` (a trained copy is in `models/`).

## Project layout

    streamlit_app.py        web app (Streamlit), used for deployment
    app.py                  web app (Flask)
    .streamlit/             Streamlit settings (upload limit, theme) and an example secrets file
    packages.txt            system libraries for Streamlit Community Cloud
    evaluate.py             accuracy measurements
    engine/
      config.py             paths, model files, thresholds (VS_* environment overrides)
      shots.py              scene-cut detection
      analyzer.py           CLIP + YOLO analysis of one moment
      clip_model.py         CLIP image/text encoders; clip_tokenizer.py its tokenizer
      indexer.py            one-pass indexing pipeline, scene grouping, summaries
      search.py             hybrid search, query understanding, label browsing
      vocab.py              places, animal groups, synonyms
      library.py            on-disk storage
      jobs.py               background indexing queue
      media.py              FFmpeg conversion, subtitle parsing
      reports.py            CSV and JSON reports
      cli.py                command line
      weights.py            model downloads
      models.py, synth.py, train.py, lab_backend.py    the lab model
    experiments/            lab experiments 1–8
    templates/, static/     web pages
    tools/                  builders for the sample and shape videos (photos in tools/sample_media)
    tests/                  pytest suite
    data/                   videos, library and samples

## Limitations

- Places come from zero-shot CLIP, so close-ups get approximate labels (the cat close-up is
  labelled "studio portrait") and some labels overlap (a palace counts as "temple or church").
- Species names come from ImageNet's 1,000 classes: common pets, farm and zoo animals are well
  covered, but some animals get only a group name or none.
- Counts are the largest number detected in any of the three keyframes, so crowds and heavily
  overlapping animals are under-counted.
- The histogram cut detector can miss a cut between two shots with very similar colours, and
  very fast camera motion can add an extra cut. Extra cuts only make moments shorter; search
  still works.
- Search is a full comparison against every moment: fast for hundreds of videos, but a very large
  library would need an approximate nearest-neighbour index such as FAISS.
- The sample video is built from still photos with camera motion, not real filmed footage.
- The lab model only understands its synthetic training domain (6 colours, 3 shapes,
  4 directions); it is offered only for videos indexed with "Also index with the lab model".

## Credits

YOLO11 by Ultralytics (AGPL-3.0). CLIP ViT-B/32 trained on DataComp-1B, TorchScript export from
the Ultralytics assets; CLIP tokenizer and vocabulary from OpenAI CLIP (MIT). Sample photos:
Darknet sample images (kites, dog, horses, eagle, giraffe, person), OpenCV samples (baboon,
butterfly, palace with birds), scikit-image data (cat, coffee, rocket, Hubble deep field) and
scikit-learn sample images (temple, flower).
