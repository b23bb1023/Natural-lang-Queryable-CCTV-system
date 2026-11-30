# Sources and licences

The benchmark adds questions on top of existing, publicly downloadable videos and their human annotations. It does not
re-host any video. `tools/fetch_videos.py` downloads the openly licensed sources from their original hosts. The
others have to be obtained from the original authors' pages listed below.

Questions are split into two release tiers according to the source's terms:

| Tier | Sources | Questions and answers | Videos |
|---|---|---|---|
| **Open** | MEVA, GMDCSA-24, Wikimedia Commons clips | CC BY 4.0 (attribution to this benchmark and to the source) | from the original hosts, under their licences (below) |
| **Research** | UrbanTracker, CAVIAR, PIROPO, Mall; GMDCSA-24 questions that use OmniFall's timed labels | research / non-commercial use only | from the original authors' pages |

Each question carries its tier in the `tier` field.

> **Before a public release:** the Research tier is built from annotations whose authors state "research use" or
> state no licence. Ask those authors for permission to redistribute the derived questions, or release the
> Research tier as a script that regenerates the questions from the user's own copy of the annotations
> (`tools/build_benchmark.py` already does this).

## Open tier

| Source | What is used | Licence | Citation |
|---|---|---|---|
| **MEVA** (Multiview Extended Video with Activities), KF1 ground cameras: 11 five-minute clips, school / bus station / hospital campus, indoor and outdoor | activity annotations (who did what, when): 37 activity types, frame spans | **CC BY 4.0**, videos and annotations (https://mevadata.org/) | K. Corona et al., "MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection", WACV 2021 |
| **GMDCSA-24**: falls and daily activities in three homes, 720p, 30 fps | per-clip fall / no-fall label, description and lighting (day / night) | **CC BY 4.0** (Zenodo record 12921216); the GitHub repository states MIT | E. Alam et al., "GMDCSA-24: A dataset for human fall detection in videos", Data in Brief (2024) |
| **Wikimedia Commons** animal camera clips | species from the file title (clip-level labels written by the benchmark authors) | per file: public domain (USFWS: wolf, weasel, geese, lynx; cat), CC BY-SA 2.0 (black bear: K. Perensovich; fox den: Huw), CC BY 4.0 (jaguarundi: Miguelrangeljr), CC BY 2.5 (small mammals: Glen, Cockburn, Nichols, Ekanayake, Warburton) | the Commons file pages |

## Research tier

| Source | What is used | Terms | Citation |
|---|---|---|---|
| **UrbanTracker**: 3 street intersections and a university atrium | every road user's track (pedestrian, car, bicycle, motorcycle, bus, truck) inside the labelled frame range | no licence stated; citation requested | J.-P. Jodoin, G.-A. Bilodeau, N. Saunier, "Urban Tracker: Multiple object tracking in urban mixed traffic", WACV 2014 |
| **CAVIAR** (EC IST 2001 37540), set 2: shopping-centre corridor, corridor and frontal views | per-person tracks and behaviour contexts (stopping, standing still) | "publicly downloadable benchmark datasets"; no licence stated | CAVIAR project, https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2/ |
| **PIROPO**: ceiling fisheye in an office room | per-frame people positions (counts) | "free for research purposes" | C. R. del Blanco et al., Signal Processing: Image Communication 93 (2021) |
| **OmniFall labels for GMDCSA-24** (labels/GMDCSA24.csv, 20 KB): frame-wise segments with start / end times | fall timestamps on GMDCSA-24 clips | **CC BY-NC 4.0** (https://huggingface.co/datasets/simplexsigil2/omnifall) | "OmniFall: From Staged Through Synthetic to Wild, A Unified Multi-Domain Dataset for Robust Fall Detection", arXiv 2505.19889 (2025) |
| **Mall** (CUHK): crowded shopping-mall camera | per-frame head annotations (counts) | "research purposes only … cannot be used commercially" | K. Chen, C. C. Loy, S. Gong, T. Xiang, "Feature Mining for Localised Crowd Counting", BMVC 2012 |
