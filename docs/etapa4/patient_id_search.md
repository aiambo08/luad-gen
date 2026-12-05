# ANORAK training set: is there a crop -> WSI/patient mapping?

Date: 2026-11-27. I changed no project files. Everything I produced is in this scratchpad folder:
`sizes.json`, `mat_times.txt`, `table.json`, `feats.npy`, `inferred_wsi_groups.csv` (one row per crop, with columns `run47` and `group43`), plus the scripts `table.py`, `tclust.py`, `color.py`, `eval.py`, `eval2.py`.

## TL;DR
- **No official mapping exists.** The Zenodo record, the paper and the GitHub repo give no slide or patient ID for the 731 crops. The paper says why: the TRACERx images carry an embedded study-number label and cannot be shared.
- **A partial mapping can be inferred with good confidence.** The `trainNNN` order is not random with respect to `DaNNN`. It is a concatenation of **47 strictly increasing runs of Da** (a random order would give about 365). `Da` is the row-major tile index of the cws tiler, so a run means "the tiles of one slide, listed in ascending order". Two independent signals confirm that runs are real groups:
  - the stain colour of the image content;
  - the MATLAB creation timestamps inside the `.mat` masks.
- **The current DaNNN split leaks across WSIs.** All 47 inferred WSI groups appear in more than one split, and 120/120 test crops share an inferred WSI with train crops.

## 1. Local data

Location: `...\Proyecto LUAD\LUAD\anorakGradingData\`
- `10016027/` holds the Zenodo record: `trainset/image` (731 files: 589 `.png` and 142 `.jpg`), `trainset/mask` (731 `.mat`, variable `mask`), and `fig5b_{lattice,tx}_individual_pix.txt`. The two txt files are pixel counts per pattern for Fig. 5b and carry no IDs.
- `24599796/` holds the figshare record: AI output images for Fig. 2a and Extended Data Figs. 2, 3a and 7f. Not relevant here.
- `LUAD\MetaData_Release_1.0.csv` is the **DHMC** slide metadata (143 rows, `DHMC_0001.tif`, ..., class, mpp). It belongs to the DHMC cohort, not to ANORAK.

Naming:
- Every crop follows `train{NNN}_Da{K}.{png|jpg}`. NNN runs from 001 to 731 with no gaps. No other token appears.
- There are 486 distinct Da values (range 35–1030). How often each value occurs: 302 occur once, 134 twice, 43 three times, 5 four times, 1 five times, 1 seven times (Da173).
- Image headers hold no metadata. PNGs have no text chunks, and JPEGs have only JFIF fields and one shared quantisation table.
- `.mat` headers do have a timestamp, for example `MATLAB 5.0 MAT-file, Platform: MACI64, Created on: Mon Oct 4 23:59:27 2021`. The timestamps fall on about 10 dates (2021-01-11 ... 2023-03-15).

Sanity check: I applied the repo's `img2patch.py` rule (768 px non-overlapping patches, edge patches shifted inward) to the 731 crop sizes. It gives exactly **3,662 patches**, the number the paper reports. So the local folder is the complete training set.

Project code: `luad-gen/src/luadgen/data/build_dataset.py:47` parses `CASE_RE = r"_(Da\d+)$"` and uses `case_id = DaNNN`. The docs state that this is a tile index and not a patient ID (`docs/research_notes.md` §0.4, `README.md:87`, `paper.tex:87,417`). `splits.json` records `patient_disjoint_guaranteed: false`.

## 2. External sources

| Source | What it says about slide/patient IDs |
|---|---|
| Zenodo 10.5281/zenodo.10016027 (https://zenodo.org/records/10016027) | The description reads only "training data, H&E tiles and associated annotations, used for the model developed in the paper ...". The files are `trainset.zip` (1.8 GB) and the two fig5b txt files. There is **no metadata table**. |
| Paper, Pan et al., *Nature Cancer* 5, 347–363 (2024), doi:10.1038/s43018-023-00694-w (OA PDF: https://discovery.ucl.ac.uk/id/eprint/10185748/1/s43018-023-00694-w.pdf) | Methods: "The training set of the AI method consisted of 49 WSIs from 49 patients in the TRACERx 100 cohort. The WSIs were sparsely annotated by three independent thoracic subspeciality pathologists, yielding 3,662 patches (768×768 pixels at ×20, approximately 0.45 µm per pixel) of annotations for six typical growth patterns ... and non-tumor areas". Tiling: "Each WSI was divided into tiles of 2,000×2,000 pixels with the magnification downsampled to ×20". Data availability: "The training dataset consisting of annotations on small image tiles have been deposited in Zenodo ... For the TRACERx study, all of the scanned diagnostic histological images have a study number label embedded in the file that prevents complete anonymization. Therefore, these images cannot be shared, in line with the ethical approval for the study." The Supplementary Tables (1–6) cover agreement, correlation and survival, not training IDs. |
| GitHub https://github.com/xi11/AIgrading | No mapping file. The README tiling output is `result_cws_tiling/<slide>.svs/Da0.jpg, Da1.jpg, ...`, so tiles are stored **in one folder per slide**. In `generating_tile/cws_generator.py`, `write_tile(i)` uses `h = i//xTiles; w = i%xTiles` and saves `'Da'+str(i)+'.jpg'`, which makes **Da a row-major grid index within one slide**. `training_patch/img2patch.py` globs `train*` only. Patient IDs were evidently removed when the per-slide folders were flattened to `trainNNN_DaK`. |
| Perez-Herrera, Garcia-Gonzalez, Lopez-Linares (Vicomtech), "Attention-based MIL for predominant growth pattern prediction in LUAD WSI using foundation models", arXiv:2604.21530 (IEEE 2026) | "This dataset comprises 731 regions of interest (ROIs) from 49 ... WSIs ... To prevent data leakage, dataset splitting was performed at patient level, resulting in 3,226 training and 859 validation patches". The paper does **not** say how patient identity was obtained. It may have come from the ANORAK authors privately. I could not verify this, and their split is not published. |

## 3. Can WSI identity be recovered from the files cheaply? Partly, yes.

### 3.1 File order (main signal)
I sorted the files by `trainNNN` and started a new group whenever Da fails to increase. This gives **47 runs** with sizes 3–44 and a median of about 13.
- Under a random order, 731 values would form about 365 runs, so the structure is far from chance.
- 42 of the 46 breaks are large drops in Da (−131 to −877), for example a run ending at Da823 followed by one starting at Da83. That is what a new slide starting again at the top-left of its grid looks like.
- 4 breaks are small and therefore ambiguous: −19 (train714→715), −28 (015→016), −39 (325→326) and −95 (269→270).
- 47 runs is close to the 49 WSIs in the paper. At least 2 slide boundaries must be hidden, which happens when the next slide's first Da exceeds the previous slide's last Da.
- The Da values with many repeats (for example the 7 crops of Da173) each fall in **different** runs. This matches the reading "same grid cell, different slides".

### 3.2 Image content (independent check)
For each crop I computed stain-colour features: optical-density percentiles and standard deviation over tissue pixels, at 1/4 resolution, which took 1 minute in total.
- The nearest neighbour of a crop falls in the **same run 45.6 %** of the time. With the run labels shuffled it is 2.9 ± 0.7 %. The effect holds within PNGs only (48 % vs 3 %) and within JPGs only (47 % vs 7.5 %), so the file format does not explain it.
- The nearest neighbour has the same Da only 0.3 % of the time. Crops that share a Da are not similar to each other: median distance 10.4, against 6.0 within a run and 12.8 between runs.
- So runs behave like slides (each slide has its own staining), and Da does not.

### 3.3 `.mat` creation timestamps (second independent check)
- 433 masks were saved on 2021-07-26/27/28, apparently one slide session after another.
- I grouped these masks by save time, starting a new group after any gap longer than 30 s. **91.8 % of the masks in each time group belong to a single run.** With shuffled run labels the figure is 40 %.
- Many runs fall in a tight time window that no other run overlaps, for example run29 at 11:38–11:40 and run30 at 11:41–11:52 on 07-28.
- The save order differs from the `trainNNN` order, so this signal does not depend on the file order.
- The re-saves on 2023-03-15 at 16:45 (62 files in one minute) and on other dates are bulk revisions and carry no information.

### 3.4 Limits of the inference
- A run can contain 2 slides, because some boundaries are hidden (47 runs against 49 slides). This does not cause leakage.
- The 4 small-drop breaks could fall inside one slide. Merging those pairs gives **43 groups**, which is the conservative option for splitting.
- I cannot rule out that one slide's crops appear in two non-adjacent blocks, for example if the training list were concatenated per annotation round.
- I could not verify pixel continuity between neighbouring tiles. Only 119 crops are full 2000×2000 tiles, and the rest are sub-crops at unknown offsets.
- The result is **"inferred WSI groups"**, not ground truth. Because the paper states 49 WSIs from 49 patients, one WSI equals one patient, so a slide-level grouping is also a patient-level grouping.

### 3.5 Effect on the current split
I mapped `luad_work/cache/patches/splits.json` (334/85/67 Da groups) onto the inferred groups:
- **all 47 runs (and all 43 merged groups) appear in more than one split**;
- **all 120/120 test crops and 123/123 val crops share an inferred WSI with train crops**.

So the current test set is WSI-disjoint from train in effect nowhere. Real-vs-real floors and DCR(test→train) are therefore within-slide comparisons.

## 4. Answers

**(a) Does a mapping exist?** No official one. The only route to ground truth is to ask the ANORAK authors (corresponding author group of Yinyin Yuan) or the TRACERx data access committee (ctc.tracerx@ucl.ac.uk). Vicomtech (arXiv:2604.21530) claims a patient-level split, which suggests they obtained a mapping somewhere. A partial, inferred mapping can be built from file order and is validated by colour and by mask timestamps. It is in `inferred_wsi_groups.csv`.

**(b) How to derive the groups:** sort the files by the integer NNN in `trainNNN`. Start a new group whenever `Da[i] <= Da[i-1]` (47 groups). For a conservative split, start a new group only when `Da[i] - Da[i-1] < -100` (43 groups). Then run StratifiedGroupKFold or an iterative stratified group split on these groups. Micropapillary (56 crops) will be the hard class to stratify with only about 43 groups.

```python
groups, g = [], 0
for i, (n, da) in enumerate(sorted(items)):          # items = [(NNN, Da), ...]
    if i and da - prev < -100: g += 1                 # use `da <= prev` for the 47-run version
    groups.append(g); prev = da
```

**(c) Wording you can cite:**
- Pan et al. 2024 (Methods): "The training set of the AI method consisted of 49 WSIs from 49 patients in the TRACERx 100 cohort."
- Data availability: "For the TRACERx study, all of the scanned diagnostic histological images have a study number label embedded in the file that prevents complete anonymization. Therefore, these images cannot be shared".
- The Zenodo record (10.5281/zenodo.10016027) provides only `trainset.zip` (`trainNNN_DaK` crops and masks) with no slide- or patient-level metadata. `DaK` is the row-major tile index inside a slide (`cws_generator.py`, `write_tile`), so it does not identify the slide.

Suggested sentence for the report: "Slide/patient identifiers are not distributed with the ANORAK training set (Pan et al., 2024; Zenodo 10016027). We therefore approximate WSI groups by segmenting the released file order into monotone runs of the tile index (43–47 groups, against 49 WSIs/patients). Image colour statistics and mask creation timestamps independently corroborate these groups, but they remain an inference, not ground truth."
