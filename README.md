# AUC: counting Steller sea lions and northern fur seals in Agisoft Metashape (GPU / CPU)

**English** | [Русский](README.ru.md) (installation and use)

A plugin for Metashape Professional that counts four classes on the project orthomosaic: Steller sea lion
adults, Steller sea lion pups, northern fur seal adults and northern fur seal pups. Every animal found becomes
a point in the layer of its class; the counts and coordinates are saved as CSV and KML next to the project.
Counting runs on the GPU (NVIDIA CUDA, or any DirectX 12 GPU through DirectML) or on the CPU.

| Class | Model (`models`) | Network window | State |
| --- | --- | --- | --- |
| Steller sea lion adult (`ssl_adult`) | `ssl_adult_seg.onnx` | 1280 | ready, mask mAP50 0.989 |
| Steller sea lion pup (`ssl_pup`) | `ssl_pup_seg.onnx` | 1280 | ready, mask mAP50 0.974 |
| Northern fur seal adult (`nfs_adult`) | `nfs_adult_seg.onnx` | 1600 | ready, mask mAP50 0.983 |
| Northern fur seal pup (`nfs_pup`) | `nfs_pup_seg.onnx` | 2048 | ready, mask mAP50 0.659 (outlines drawn by SAM; tiles at 5 mm/px, counted at 4 mm/px, see below) |

A class without a model is disabled in the dialog and is not counted.

> **Sea lion age groups need the pups.** The sea lion adults are split into the groups `TF`, `TN`, `F`, `AN`,
> `SA`, `J` around the pups found next to them. So to get the groups, tick both **Steller sea lion adult** and
> **Steller sea lion pup**. With the adults alone they are counted as one class, `SSL adult`: the dialog warns
> under the list of classes, and the results say why.

**Contents**

- [Installation (once)](#installation-once)
  - [Which GPUs it was tested on](#which-gpus-it-was-tested-on)
- [Running](#running)
- [Results](#results)
- [Check against the manual count](#check-against-the-manual-count)
- [Survey conditions](#survey-conditions): shadows and fog, and what else lowers the count
  - [The 2026 study](#the-2026-study)
  - [What else lowers the count](#what-else-lowers-the-count)
- [Model hexagons and count layers](#model-hexagons-and-count-layers): random model hexagons and the layers of a
  manual count
- [How the error is estimated](#how-the-error-is-estimated): the error of the models and of a count
- [Speed (RTX 5080 Laptop, Core Ultra 9 275HX)](#speed-rtx-5080-laptop-core-ultra-9-275hx)
- [Check on validation tiles (CPU, `--tile`)](#check-on-validation-tiles-cpu---tile)
- [Models and training](#models-and-training): how each model was trained, its accuracy and its limits
  - [Data](#data)
  - [Training](#training)
  - [Export and retraining](#export-and-retraining)
  - [Limits of each model](#limits-of-each-model)
- [Fur seal age groups](#fur-seal-age-groups): bulls, females, bachelors and juveniles, and what that needs
  - [Mask mAP50 of each fur seal group](#mask-map50-of-each-fur-seal-group)
- [Sea lion age groups](#sea-lion-age-groups): harem bulls, females, non-harem bulls and juveniles, by the pups
  - [Where each group lies: the 2026 season study](#where-each-group-lies-the-2026-season-study)
- [Fur seal harem spots](#fur-seal-harem-spots)
- [Checking without Metashape](#checking-without-metashape)
- [Layout](#layout)
- [How it works](#how-it-works)

## Installation (once)

Needs Agisoft Metashape **Professional** (Standard has no Python) on 64-bit Windows 10 or 11. Tested with
Metashape 2.3 (Python 3.12), and on a computer with an older Metashape on Python 3.9 (see
[Which GPUs it was tested on](#which-gpus-it-was-tested-on)). The code is kept to the Python 3.8 syntax.

1. Put the plugin folder (cloned with git, or the unpacked ZIP from GitHub) where it will stay: Metashape loads
   the plugin from it by its full path. Any folder will do, also one with spaces or non-Latin letters in its name.
   A ZIP downloaded from the internet: before unpacking it, open its Properties and tick **Unblock**. Otherwise
   Windows may warn before running `install_metashape.bat` ("Windows protected your PC": **More info → Run
   anyway**).
2. Close Metashape.
3. Double-click `install_metashape.bat`. "Run as administrator" is not needed: when the packages go into
   Metashape's folder in Program Files, Windows asks for administrator rights for that step only. The installer:
   - finds Metashape Professional from the registry or Program Files. If Metashape is installed elsewhere, it asks
     for its folder;
   - registers the plugin for this Windows user: the loader `auc_loader.py` in
     `%LOCALAPPDATA%\Agisoft\Metashape Pro\scripts\`;
   - shows the GPUs it found and asks which `onnxruntime` build to install, with the one recommended for this
     computer:
     - **1 — NVIDIA (CUDA)**: `onnxruntime-gpu` with CUDA and cuDNN from pip (about 1.5 GB; no CUDA Toolkit
       needed, only a recent NVIDIA driver). The fastest option. With a Metashape on Python 3.8 or 3.9
       (Metashape 2.0–2.2) pip finds `onnxruntime-gpu` 1.19 at most, which comes without the CUDA libraries;
       the installer then installs the CUDA 12 and cuDNN 9 packages by name.
     - **2 — DirectML**: any DirectX 12 GPU (NVIDIA, AMD, Intel), small download.
     - **3 — CPU only**.
     - **0 — keep the installed build**: only register the plugin and check it.
   - installs numpy and opencv-python-headless only if they are missing. An opencv that is already there is kept:
     two opencv packages clash;
   - checks every model on the GPU and on the CPU (`tools\selfcheck.py`). If CUDA does not run on this computer
     (an old driver or GPU), it offers the DirectML build instead.
4. Start Metashape: the menu bar gets **AUC → Count sea lions and fur seals...** and **AUC → Create hexagons and
   count layers...**. The device (GPU or CPU) is chosen in the options window, field **Device**.

```
install_metashape.bat              asks
install_metashape.bat 1            without the question (also 2, 3, 0)
install_metashape.bat 1 --yes      no questions at all (DirectML if CUDA fails)
install_metashape.bat 1 --reinstall
install_metashape.bat check        only checks, changes nothing
```

Other things to know:

- **Several Windows users** on one computer: each runs `install_metashape.bat` once (choice 0 if the packages are
  installed already). If the installer is run as administrator, the loader goes to the profile of the account
  that runs it.
- **Without the internet**, for example in the field: on a computer with the internet and the same Metashape
  version, download the packages into a folder `wheels` next to `install_metashape.bat`, then copy the whole
  plugin folder. The installer then takes the packages from `wheels`:

  ```
  "C:\Program Files\Agisoft\Metashape Pro\python\python.exe" -m pip download "onnxruntime-gpu[cuda,cudnn]" numpy opencv-python-headless -d wheels
  ```

  For DirectML download `onnxruntime-directml` instead of `onnxruntime-gpu[cuda,cudnn]`, and for the CPU only,
  `onnxruntime`. For CUDA with a Metashape on Python 3.8 or 3.9, add the CUDA packages to the line:
  `nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cudnn-cu12`.
- **One build at a time.** Only one `onnxruntime` build can be installed in Metashape's Python. The GPU build also
  runs on the CPU, so other plugins that use `onnxruntime` keep working.
- **The user folder** `%APPDATA%\Python\Python3xx\site-packages`. Metashape loads packages from it before its own.
  The installer itself ignores it. `selfcheck.py` warns if onnxruntime, numpy or opencv lie there: old copies
  there can break the plugin, so delete them.
- **When the GPU fails while counting**, the model goes on on the CPU, and the result window says why. Usually the
  GPU memory is too small for a 2048 px window, or the driver is too old.
- **Results folder.** If the project folder cannot be written (a read-only disk or network folder), the results go
  to `%USERPROFILE%\AUC_results\<project>\<time>`.

### Which GPUs it was tested on

Tested (December 2026) on the main computer: Windows 11 Pro, Metashape Professional 2.3.0 (Python 3.12), CPU Intel
Core Ultra 9 275HX, GPU **NVIDIA GeForce RTX 5080 Laptop GPU** (16 GB, driver 616.87). And on a second computer:
Metashape on **Python 3.9**, GPU **NVIDIA GeForce RTX 2070** (driver 572.60) next to an Intel UHD Graphics.

| Device | Status |
| --- | --- |
| NVIDIA RTX 5080 Laptop, CUDA (`onnxruntime-gpu` 1.32, CUDA 13) — build 1 | tested: all five models, full counts in Metashape |
| CPU Intel Core Ultra 9 275HX — build 3, or the CPU of any build | tested: all five models |
| DirectML (`onnxruntime-directml` 1.24) — build 2 | tested on the same NVIDIA GPU only: the same results as on the CPU |
| NVIDIA RTX 2070, DirectML (`onnxruntime-directml` 1.19, Python 3.9) — build 2 | tested: counts in Metashape |
| NVIDIA RTX 2070, CUDA (`onnxruntime-gpu` 1.19, CUDA 12, Python 3.9) — build 1 | **not tested** |
| AMD GPUs (Radeon, discrete or integrated) | **not tested**. They should run through DirectML (build 2) |
| Intel GPUs (integrated Iris Xe / UHD / Arc graphics, discrete Arc) | **not tested**. They should run through DirectML (build 2) |
| Other NVIDIA GPUs, older NVIDIA drivers, GPUs with little memory | **not tested** |
| OpenVINO (`onnxruntime-openvino`, Intel) | the plugin can use it, but `install_metashape.bat` does not offer it yet. Tried only outside Metashape, on the Intel CPU and NPU: on the NPU the harem model failed |

On a GPU that was not tested, run `install_metashape.bat check`: it runs every model on that GPU and on the CPU
and tells if the GPU does not work. If a model fails on the GPU, the plugin counts with that model on the CPU
and the result window says so.

## Running

Open a project with an orthomosaic (active chunk) and choose **AUC → Count sea lions and fur seals...**. The
window has two tabs:

- **Count**: what to count and where — classes, rookery polygon (fur seal adults only), device, other projects of
  the working folder.
- **Settings**: every threshold and factor, by species. **Northern fur seal**: confidence thresholds, the harem
  spots of the model (confidence threshold, growth, the last day of the harems), bull and bachelor factors. **Steller sea lion**: confidence thresholds, the age groups switch with the survey date found,
  harem pups and distance, bull, juvenile, outside bull and subadult factors, the distance from a bull to the
  harem females, a juvenile touching a pup, the territorial bull rule, and the season dates. **All classes**:
  training tiles GSD, same animal in two classes, prediction window, CPU threads. **Restore defaults** puts them all back. The values are kept between
  runs.

Tab **Count**:

- **Classes**: a check box for each class (confidence thresholds, default 0.35: tab Settings). On the right: the
  model accuracy and the scale it works at (mm/px, and how much the orthomosaic is shrunk for it).
- **Fur seal adults: rookery → Rookery** (shown only when **Northern fur seal adult** is ticked; sea lions
  need no rookery polygon): where the harems are. The drop-down list holds:
  - **Find the harem spots with the model (nfs_harem_seg)**: the model outlines the harems on the orthomosaic at
    10 cm/px (see [Fur seal harem spots](#fur-seal-harem-spots)) and the count saves them as the polygon layer
    `AUC NFS harem spots <date time> (n=…)`. The spots can be corrected by hand in Metashape: move vertices,
    delete a spot, draw a new polygon in that layer. On surveys from **Fur seal harems until** (1 August, tab
    Settings) the model does not look for spots and fur seal adults are not split; if the project has no date,
    the spots are searched, with a warning.
  - **Harem spots layer: AUC NFS harem spots … - N polygons, as edited**: a spots layer that an earlier count
    saved, with the hand corrections; the model does not run again.
  - all polygons of the chunk (and, for a layer with several polygons, "All N polygons of layer …"), e.g. the
    operator's `Rookery`;
  - **None** to not split.

  Chosen by default: the newest harem spots layer of the chunk, else the polygon whose name, or whose layer name,
  contains `Rookery` (also `harem`, `breeding`, `лежбище`, `гарем`), else the model. By default (tab Settings, fur seal **Groups by: Body outline morphometry and
  placement**) the groups come from the body outline and the polygon: **TF** bulls (in the rookery, and the lone
  bull-sized ones by its edge - the observer's `TN`), **F** females, **AN**, **Bch**; see
  [Fur seal age groups](#fur-seal-age-groups). With **Body area thresholds** instead: fur seal adults whose centre
  is inside the chosen polygon are split by body size into
  **bulls** and **females**; outside it, also by size, into **bachelors** and **juveniles** (**Outside - bachelor
  if body area from**, default 2.0 × the median in the rookery; outside there are usually a female-sized group,
  ~1–1.4 ×, and a bull-sized one, ~3 ×). The size
  is the body area seen from above, from the model mask, compared with the median area of the fur seals inside the
  polygon, which are mostly females (**Bull if body area from**, default 2.0 × median). Bulls are 2.5–4 times
  larger than females, and a relative threshold does not depend on how exactly the masks match the real size: on
  one real rookery the females were 0.10–0.25 m² and the bulls 0.35–0.80 m², on the validation tiles the
  females were up to 0.63 m² and the bulls 1.1–2.6 m²; 2 × median fell into the gap in both cases. The threshold
  in m² is shown in the results. With **None** (or no polygons in the
  chunk) fur seal adults are counted as one class, as before. What the split needs and its limits:
  [Fur seal age groups](#fur-seal-age-groups).
  The factors are in tab Settings.

Tab **Settings**, Steller sea lion:

- **Split adults into age groups** (on by default): the adults are split into the observer's groups `TF`, `TN`,
  `F`, `AN`, `SA`, `J`. **It works only when the sea lion pups are counted too**: both **Steller sea lion adult**
  and **Steller sea lion pup** ticked in tab Count. The groups are made around the found pups, so without the pups
  the sea lion adults are not split but counted as one class, `SSL adult`; the dialog warns under the list of
  classes. **Groups by**:
  - **Body outline morphometry and placement** (default): a model fitted on the observer's counts
    (`models/ssl_groups_morph.json`) takes the shape of the body outline (length, widths, length / width,
    convexity, area, all relative to the adults next to the pups) and where the animal lies around the pups and the
    other adults. Before **Harems break up from** the harems are outlined (the pups and the females and juveniles
    around them, and the seals touching them, layer `AUC SSL harems`): inside them only `TF`, `F` and `J`, outside
    them no `F`, but an `SA` in the buffer around a harem is `F` (layer `AUC SSL harem buffer`). Then the two rules
    below: TF next to the harem females, a J touching a pup is F. The window shows only these rules, the two harem
    distances and the season dates, and hides the area thresholds:
    - **Harem period - a seal touching a harem joins it - outlines closer than** (0.1 m; 0 = off);
    - **Harem period - SA closer than this to a harem is F (buffer)** (2 m; 0 = off).
  - **Body area thresholds**: the rule below; its rows appear at the end of the group, after the season dates.

  The fur seal group works the same way: with morphometry it shows only the two distances of the territorial
  bulls, with area thresholds only the two size factors.

  By body area thresholds (*M* = the median body area of the adults next to pups):
  - an adult with at least 2 found pups closer than 5 m is in a harem: **TF** (harem bull) from 1.6 × *M*, **J**
    (juvenile) below 0.7 ×, otherwise **F** (female);
  - a bull outside the harems (from 1.7 × *M*) closer than 4.5 m to a harem female is also **TF**;
  - a large adult (from 2.3 × *M*) with no other sea lion (pups aside) within 5.5 m is **TN** (territorial bull
    without females);
  - the other adults: **AN** (non-harem bull) from 1.7 × *M*, **SA** (subadult male) from 0.75 ×, else **J**;
  - a **J** whose mask outline touches the outline of a pup (gap up to 0.05 m, **Juvenile touching a pup is F**)
    is **F**.

  Both were fitted on the observer's full counts of 15 surveys and checked on 7 others (morphometry: macro-F1
  0.715, count error 0.151; area thresholds 0.666 and 0.170): [Sea lion age groups](#sea-lion-age-groups).

  **Survey date**: taken from the project itself, from its photos (EXIF), else from a `YYYYMMDD` in the project's
  file or folder name; there is nothing to choose. The date found is shown under the box. If neither has a date,
  the window and the results say so and ask to rename the project (or its folder) so that its name starts with
  the date, like `20260620_121126.psx`; until then the season is not checked. The season decides:
  - before 1 July the harems are in place and the groups are made;
  - from 1 July the harems break up and the pups scatter: the groups are made, with a warning that they are not
    exact;
  - from 1 August sea lion adults are counted as one class, and the results say that the model cannot tell the
    age groups then.

  Both dates are below it in the same group. Other projects of the working folder use their own dates. Untick
  the box to count sea lion adults as one class. How well the groups agree with the observer:
  [Sea lion age groups](#sea-lion-age-groups).

Tab **Settings**, all classes:

- **Training tiles GSD, mm/px**: pixel size of the AUC training tiles (1024 × 1024), default 12. The orthomosaic
  is resampled so that the animals have the same size in pixels as in training. A `tile_gsd_mm` key in a model
  `.json` overrides this field for that model.
- **Same animal in two classes, IoU**: every class has its own model, so one animal is sometimes found by two of
  them (e.g. a sea lion pup and a fur seal look alike). If the boxes overlap more than the threshold (default
  0.6), the more confident class is kept. A pup next to its mother overlaps much less. 0 = off. A fur seal pup
  and a sea lion pup are not decided by this rule but by the next one.
- **Fur seal pup next to a sea lion is a sea lion pup, within** (default 1 m; 0 = off). The user's rule: a pup
  next to sea lions is a sea lion pup. With both pup classes ticked:
  - a fur seal pup whose mask outline overlaps a found sea lion pup by more than **Fur seal pup on a sea lion pup
    is dropped, outlines overlapping more than** (default 30 % of the smaller one; 0 = off) is the same animal
    with two points: the fur seal pup is dropped. Almost no pair overlapped by 5–30 %. Turned off, such a pup is
    counted twice: on the squares of 25 June the next rule then made 133 of them sea lion pups, 596 sea lion pups
    instead of 481. On the observer's 2026 counts (study squares
    of three sea lion surveys and of the fur seal pup count of 24 July) 389 of 399 such pups were the observer's
    sea lion pups, and none of 126 on the fur seal pup count was a fur seal pup;
  - a fur seal pup whose nearest adult is a sea lion closer than this distance (centres) is a sea lion pup. At
    1 m it took 63 of the 158 sea lion pups found only by the fur seal pup model, and 20 of the 4 396 fur seal
    pups (0.5 %). At 1.5 m: 78 of 158 and 59 (1.3 %).
  The results say how many pups each part moved.
- **One animal - one point: two points are one animal, outlines overlapping more than** (default 50 % of the
  smaller outline; 0 = off). The user's rule: one animal has one point. After all the rules above, two points of
  any classes whose mask outlines overlap more than this are one animal:
  - a pup and an adult: if the pup covers no more than this share of the adult outline and the adult point is at
    least half as confident as the pup point, the pup lies on an adult and both points stay. Otherwise it is one
    animal: a pup-sized pup outline (up to 1.8 × the median pup outline of the count) keeps the pup point; a larger
    one is a young seal that the pup model took too, and the adult point stays;
  - any other two points (one fur seal found twice by the adult model, a fur seal point on a sea lion): the more
    confident point stays.

  On the fur seal pup count of 24 July (all four classes, fur seal adults from confidence 0.05) the rule dropped
  1 588 of 48 339 points: 1 050 pup points on young fur seals in the surf and on the beach (their pup outlines are
  0.12–0.33 m², the pups the observer marked 0.04–0.11 m²), 330 second points of one fur seal and 169 adult points
  on fur seal pups. Only 4 of the dropped pup points lay on an observer's pup: the pup precision rose from 0.889 to
  0.919 at the same recall (0.900). 42 pairs stayed as pups lying on adults. On the observer's adult counts in the
  hexagons of 25 and 20 June (same confidence) the fur seal adult F1 rose from 0.935 to 0.945 and stayed
  0.965–0.966. At the default fur seal confidence (0.35) there are few such pairs (7 and 4 points on those
  surveys). The results say how many points were dropped and of what kind.
- **Prediction window** (slider, 25–100 %): the part of the model input filled with the orthomosaic, the rest is
  padded grey. A model returns at most 1000 (fur seals) / 500 (sea lions) animals per window; in a very dense
  colony a full window (24.6 m) can hold more and the extra animals are lost. The results say how many windows hit
  that limit; then move the slider lower. The scale stays the same, counting is about (100 / %)² times slower.
- **CPU threads**: 0 = all cores.

Tab **Count**, continued:

- **Device**: Auto (GPU if available), CUDA, DirectML or CPU (and OpenVINO, if that build was installed by
  hand). If the build for a device is not installed, the item is marked `not installed` and counting runs on the
  CPU. **GPU**: the GPUs of that device by name; **Auto** takes CUDA GPU 0, or for DirectML the GPU with the most
  memory of its own (on a laptop the discrete GPU, not the integrated one). CUDA numbers only NVIDIA GPUs, so on a
  laptop the NVIDIA GPU is 0 here, although the Windows Task Manager shows it as GPU 1. If a GPU was chosen but a
  model could not start on it, the plugin asks before counting on the CPU.
- **only inside selected polygons**: count only inside the selected polygon shapes.
- **check the survey conditions: shadows, fog / haze** (on by default): after the count, the plugin looks for
  shadows and fog / haze where the animals lie, warns when they are large and outlines them in layers (see
  [Survey conditions](#survey-conditions)). It costs one more export of the orthomosaic at 20 cm/px, a few
  seconds.
- **Also count in other projects of the working folder**: when ticked, a list of the project folders of the
  working folder appears. The default working folder is the one above the open project's folder, e.g.
  `H:\NFS_DB\2026_138_OPP`; it can be changed with **…**. Each folder holds one survey, and its project is
  `<folder>\<folder>.psx`; otherwise the folder's only (or first) `.psx`. Tick projects one by one, or use
  **Select all** / **Select none**; the open project is marked `open now`. **Count in N projects** counts every
  ticked project with the same settings (classes, thresholds, rookery, factors, window, device):
  - each project is opened in the background, counted in its active chunk (or the first chunk with an
    orthomosaic) and **saved** with the new layers; its files go to its own `<project>_auc` folder;
  - the rookery polygon is found by the same name as the one chosen here (else the polygon or layer named like
    Rookery); with the model, the model finds the spots in every project; with a harem spots layer, every project
    takes its own newest one (else the model finds the spots there);
  - **only inside selected polygons** applies to the open project only;
  - the open project, if ticked, is counted but not saved, as in a normal run.

  At the end a table of all projects is shown and written as `AUC_projects_<date_time>.csv` into the working
  folder: the counts, the survey conditions (`shadow_pct`, `animals_in_shadow`, `fog_haze_pct`,
  `animals_in_fog_haze`) and, where there is a manual count, its check (see below). **Stop** finishes the current
  project without saving it; the projects counted before it stay saved.

## Results

- Point layers `AUC <code> <date time> (n=…)`, one per class, each in its own colour. The code is the species
  (`SSL`, `NFS`) and the observer's category, and every point is labelled with it, e.g. `SSL F`:

  | Class | Code |
  | --- | --- |
  | sea lion adult (not split) / pup | `SSL adult` / `SSL P` |
  | sea lion groups: harem bull, territorial bull without females, female, non-harem bull, subadult male, juvenile | `SSL TF`, `SSL TN`, `SSL F`, `SSL AN`, `SSL SA`, `SSL J` |
  | fur seal adult (not split) / pup | `NFS adult` / `NFS P` |
  | fur seal groups: bull and female in the rookery, large and small outside it | `NFS TF`, `NFS F`, `NFS AN`, `NFS Bch` |

  Every point has the attributes `class` and `conf`, and `body_len_m` and `area_m2` (from the mask).
- Polygon layer `AUC SSL harems <date time> (n=…)` (sea lions by morphometry, in the harem period): the outlines
  of the harems, labelled `harem 1`, `harem 2`… (see the sea lion groups below); layer
  `AUC SSL harem buffer <date time> (n=…)`: the harems with the buffer around them (`buffer 1`, …), where an `SA`
  is counted as `F`.
- Polygon layer `AUC NFS harem spots <date time> (n=…)` (fur seals, when the model finds the harem spots): the
  spots, labelled `spot 1`, `spot 2`…; they can be edited by hand and chosen as the rookery of the next count.
- Polygon layers `AUC shadows <date time> (n=…)` and `AUC fog - haze <date time> (n=…)`: only when the
  [survey conditions](#survey-conditions) check warns. They outline the places to look through by eye.
- Folder `<project>_auc\<date_time>\` (if the project is not saved: `C:\Users\<user>\AUC_results`; if its folder
  cannot be written: `C:\Users\<user>\AUC_results\<project>`):
  - `counts.csv`: number of animals per class (with its code), its mask mAP50 (see below) and the total;
  - `animals.csv`: every animal (id, class, code, x, y in the orthomosaic coordinate system, lon/lat WGS 84,
    confidence, box length, body length and area, and `conditions`: `shadow` or `fog / haze` when it lies in
    such a cell);
  - `animals.kml`: points for Google Earth or a GIS, named by the code;
  - `outlines.json`: the mask outline of every animal (its id and class, the vertices in the orthomosaic
    coordinate system); the rules that need contact (a juvenile touching a pup) use them; `ssl_harems`: the
    harem outlines; `ssl_harem_buffers`: the outlines of their buffer; `nfs_harem_spots`: the fur seal harem
    spots the model found;
  - `run.json`: parameters, models, device and run time (`nfs_harem_spots`: how many spots, their area, the
    threshold and the time; `conditions`: the areas of shadows and fog / haze, the animals in them, the rules);
    `summary.txt`: the final message;
  - `manual_check_<object>.csv` (`nfs_adult`, `nfs_pup`, `ssl_adult`, `ssl_pup`): if the chunk has a manual
    count of that object (below), one row per hexagon (or one for the whole count) with the manual count by
    category, the automatic count by class, and the matched, missed and extra animals; then a table per class.

## Check against the manual count

If the chunk holds the observer's points in point layers named by category, the automatic count is checked
against them. There are two kinds of manual count:

- **in model hexagons** (a polygon layer whose name contains `Hexagon`): only the animals inside the hexagons
  are used, because the manual count covers only them;
- **whole count** (no hexagons of that species, as in the sea lion projects of `H:\SSL_DB`): all the manual
  points are used, inside the counted area (with **only inside selected polygons**, inside those polygons).

Each count object is checked on its own, if its model was run:

| Count object | Hexagon layer | Point layers | Automatic classes |
| --- | --- | --- | --- |
| fur seal adults | `Hexagons` | `TF`, `TN`, `AN`, `F`, `Bch` | fur seal adult, or its four groups |
| fur seal pups | `Hexagons` (or whole count) | `P` | fur seal pup |
| sea lion adults and juveniles | `Hexagons SSL` | `TF`, `TN`, `AN`, `SA`, `F`, `J` | sea lion adult, or its six groups |
| sea lion pups | `Hexagons SSL` | `P` | sea lion pup |

The fur seal and sea lion counts are never mixed. Whose a manual point is:

- in a hexagon: the species of the hexagon. A hexagon layer is a sea lion one if its name also has `SSL`,
  `sea lion` or `сивуч`; otherwise it is a fur seal one. So one layer `TF` can hold the points of both species;
- a layer that names its species, e.g. `SSL TF` or `NFS P`: that species;
- other points (a whole count): by the codes that only one species has: `SA` or `J` - sea lion, `Bch` - fur
  seal; if there are none of them (e.g. only `P`, which both species have), by the species in the project path
  (`SSL_DB` or `NFS_DB`). If it is still not clear, the whole count is not checked, and the results say how to
  name the layers.

The hexagons and the point layers can be made by the plugin:
[Model hexagons and count layers](#model-hexagons-and-count-layers).

The observer's categories:

| Layer | Fur seal | Sea lion |
| --- | --- | --- |
| `TF` | harem male: territorial, with females | territorial male with females |
| `TN` | territorial male without females | territorial male without females |
| `AN` | adult male with neither a territory nor females; in effect a bachelor | adult male outside the harems |
| `SA` | — | subadult male |
| `F` | female | female |
| `J` | — | juvenile |
| `Bch` | bachelor | — |
| `P` | pup | pup |

The fur seal meanings are the observer's own. The sea lion ones are assumed from the same codes and from where
these animals lie in the sea lion counts (see [Sea lion age groups](#sea-lion-age-groups)); they have not been
confirmed yet.

The results window and `summary.txt` show:

- the manual and automatic numbers in all hexagons (or the whole count) and their difference in %; for
  hexagons, the mean error per hexagon, in animals and in % of the manual count;
- **the same animals**: an automatic point and a manual point closer than the match radius are one animal. Each
  point is used once, the closest pairs first. The radius is the median body length of the automatic animals
  of that object, 0.5–1.2 m. The check reports:
  - *found*: the share of the manual animals that have an automatic point (recall);
  - *correct*: the share of the automatic points that are manual animals (precision);
  - F1, and the numbers of *missed* manual animals and *extra* automatic points;
- **per class** (when the adults are split into groups): for each code (`TF`, `TN`, `F`, `AN`, `SA`, `J` of the
  sea lion; `TF`, `F`, `AN`, `Bch` of the fur seal) the manual and automatic numbers and the error, in animals
  and in %; and of the same animals, the share of the manual ones the plugin put in the same group, the share of
  the automatic ones that the observer put there, and F1. For fur seals the observer's `TN` count as `TF`;
- for the matched animals, a table of the observer's category (rows) against the automatic group (columns,
  by the same codes). It shows how the split into age groups relates to the observer's categories.

On 20260620_121126 (sea lions, a 40 × 40 m square among the females, whole count; run of 2026-12-10): adults
244 manual, 241 automatic (−1.2 %), F1 0.986; per class TF 4 / 4, F 203 / 220 (+8.4 %), SA 5 / 1, J 31 / 16;
pups 127 / 111 (−12.6 %).

On 20260620_085126 (run of 2026-12-08, fur seal adults not split, 30 hexagons) the manual count was 411 and the
automatic one 398 (−3.2 %). Found 93.9 %, correct 97.0 %, F1 0.954. The number of matches is the same for any
radius from 0.6 to 1.0 m.

## Survey conditions

Shadows and fog lower the count: the models miss animals there. With **check the survey conditions** on, the
plugin finds such places after the count (`auc_core/conditions.py`):

- **How.** It exports an overview of the orthomosaic at 20 cm/px (coarser for very large orthomosaics) and
  measures it in 4 × 4 m cells near the animals found: the cells with animals and 2 cells (8 m) around them,
  because an animal lost in a shadow leaves its cell empty.
  - **Shadow**: a cell darker than 0.8 of the median brightness of the cells with animals and bluer than their
    median blue share by 0.015 (shade is lit by the blue sky only). Sea-green water is left out.
  - **Fog / haze**: a cell with animals whose brightness contrast (standard deviation / mean) is below 0.08: fog,
    haze or dim light wash out the animals against the ground.
- **When it warns.** Shadows: 5 % of the animals found (at least 20) lie in shadow cells, or shadows cover 10 %
  of the area near the animals; only when sea lions are counted, as shadows do not lower the fur seal count.
  Fog / haze: 20 % of the cells with animals (less did not lower the count of a survey, below). The warning
  gives the share of the area, the number of animals there and what that costs. The layers `AUC shadows` and
  `AUC fog - haze` outline the places; every animal in `animals.csv` gets its `conditions`. Without a warning the
  result says the conditions are fine.
- **What it means.** Look through the outlined places by eye and count the sea lions there by hand. For the next
  flight: overcast light or a higher sun gives no deep shadows; fog and haze cannot be fixed afterwards.

### The 2026 study

All 104 orthomosaics of the 2026 season were measured. In 22 sea lion surveys with the observer's whole counts
(93 000 adults, 71 000 pups) and 9 fur seal surveys with hexagon counts (7 800 adults), every observer point was
matched to the AUC points of its class (within 1.2 m, pups 0.65 m) and placed in its cell:

| Where the observer's animal lies | Sea lion pups found | Sea lion adults found | Fur seal adults found |
| --- | --- | --- | --- |
| shadow cells | 21 % (576) | 73 % (827) | 91 % (245) |
| fog / haze cells | 60 % (3 791) | 96 % (5 040) | 78 % (574) |
| the other cells | 71 % | 97 % | 91 % |

- Within the same surveys the fog / haze cells lose 10 points of pups, 9 of fur seal adults and 3 of sea lion
  adults; so it is the light, not the survey.
- The AUC points there are still right: 96 % in fog / haze (98 % elsewhere); pups in shadows 85 %.
- Fur seal adults showed no loss in shadows: the dark fur seals keep their contrast there. Few hexagons lay in
  shadows, but the comparison with other days (below) agrees.
- **Against the nearest days.** Every survey was also compared with the surveys of its series within 3 days, on
  their common area (96 surveys; no observer needed). On the 16 surveys with a shadow warning AUC found 0.60 of
  the sea lion pups and 0.88 of the adults of the nearest days, on the surveys without a warning 1.05 and 1.00.
  In the shadow cells themselves it found about half of the pups of the days when they were sunlit; fur seal
  adults there not fewer. Between days the sea lion pup count follows the share of the animals in shadow
  (rank r = −0.71 on the morning fur seal surveys). Fog / haze in 10–20 % of the cells did not lower the count of
  a survey (0.95 of the nearest days); in 20 % and more, 4 of the 5 surveys with an observer's count lost 8–17
  points (sea lion pups on 18 June, 7 and 12 July, fur seal adults on 25 July; not 11 July).
- Whole surveys:
  - fog on 18 June 2026 (77 % of the cells with animals): sea lion pups found 71 %, two days later in clear light
    86 %;
  - dim haze on 7 July 2026 (28 %): 48 % of the pups, against 65 % that the season trend (below) gives for that
    day;
  - fog on 25 July 2026 (fur seals, 21 %): 84 % of the fur seal adults, against 88–96 % in June;
  - morning shadows on 17 July 2026: 10 % of the animals found lie in them, along the cliff on the west beach.
    There is no observer count for that day, but AUC found 0.27 of the sea lion pups and 0.53 of the adults of
    15 and 18 July; fur seal adults 0.92.
- The warnings of the 104 surveys of 2026 (31):
  - shadows (18): the morning fur seal surveys in sun on 24, 26 June, 17, 18, 22, 28, 29 July, 3, 4, 9, 13,
    15 August and two afternoon partial surveys (27, 30 July); the noon sea lion surveys on 3, 5, 8, 9 August;
  - fog / haze (13): the sea lion surveys on 18 June, 7, 11, 12, 13, 29, 30, 31 July, 12, 13 August; the fur
    seal surveys on 27 June, 25, 31 July.

### What else lowers the count

- **Season, for sea lion pups.** The share of pups found falls by about 0.9 points a day: 80 % on 20 June, 54 %
  on 20 July (22 surveys). The image is not to blame: in July the pups swim (on 9–22 July the observer counted
  6–11 % of the pups in the water, AUC found almost none of them: it was trained on pups on land), lie under and
  between the adults, and gather in wet, black pods.
- **Not RTK.** The surveys were flown without RTK (camera FC6310 / FC6310S, RTK flag 0) and without ground
  control points. The orthomosaics of different days are shifted by 2 m (median), up to 5 m; the afternoon
  partial surveys by 10–30 m. The count is not affected, but a polygon (rookery, hexagons) copied from another
  survey's project may lie a few metres off: check it.
- **Sharpness, ISO, time of day.** Once the season trend is taken out, the ISO, the sun height, the sharpness of
  native-resolution crops and the orthomosaic pixel show no link with the share of pups or adults found
  (|Spearman| at most 0.2, 22 surveys). Between days of a series the sun height does not follow the sea lion
  count either (|r| at most 0.21), the shadows do. They matter through the shadows and the contrast, which the
  check measures directly.

## Model hexagons and count layers

**AUC → Create hexagons and count layers...** (also the button **Hexagons and count layers...** in the count
window) makes random model hexagons and the empty point layers of the observer's manual count in the active chunk.

- **Count object**: Northern fur seal or Steller sea lion. It decides the layers:
  - fur seal: hexagons `Hexagons`, points `TF`, `F`, `AN`, `Bch`;
  - sea lion: hexagons `Hexagons SSL`, points `TF`, `F`, `AN`, `SA`, `P`, `J`.

  A point layer that is already there is kept as it is; the window lists them.
- **Number of hexagons** (default 30) and **Hexagon area** (default 160 m², like the hexagons of the 2026
  projects; the window shows the side and the width).
- **Minimum gap between hexagons**: 0 lets them touch.
- **Place inside**: the survey area, any polygon or layer of polygons of the chunk; by default the one named
  `Predict`. **Keep out of**: by default the one named `Exclude`, or None.
- If the hexagon layer already has hexagons, a box offers to delete them. Otherwise the new ones are added,
  numbered after the old ones, and do not touch them.

How they are placed: a regular hexagon grid in metres (a vertex points north) is laid at a random offset. Of its
cells, those wholly inside the survey area are kept, except those that touch the excluded area or any hexagon
already in the chunk, of either species. Then the wanted number is drawn at random from them. They are
numbered 1… from north to south, west to east. If fewer fit than wanted, the message says so.

Then put every animal inside a hexagon as a point in the layer of its category, and save the project. The next
count checks the automatic count against these points.

## How the error is estimated

The error is measured at three levels, and each answers its own question.

**1. The model alone, on the validation tiles of its training set.** About 15 % of the tiles of each set were
kept aside and not used for training.
- **Mask mAP50** (the table at the top, `val_mask_mAP50` in a model `.json`):
  - A found animal is correct if its outline overlaps an annotated outline with IoU ≥ 0.5. IoU is the area of
    the overlap divided by the area of the union.
  - mAP50 is the area under the precision–recall curve over all confidence thresholds, from 0 to 1.
  - 1 means that at some threshold every animal is found with no false finds.
- **Mask mAP50-95**: the same, averaged over IoU from 0.50 to 0.95. It shows how closely the outlines follow
  the body, which is what body size and the fur seal groups depend on.
- **Precision and recall at the plugin's threshold**: `tools/predict.py --tile --labels`, table *Check on
  validation tiles* below.
  - Precision is the share of the points that are correct.
  - Recall is the share of the annotated animals that were found.
  - A point is correct if it falls into an annotated animal that no other point took.
- **Limit of this level:** a real animal that is not annotated counts as a false find. Each set is annotated
  for its own class only, and the NFS pup set only in part (see [`nfs_pup`](#limits-of-each-model)). The NFS
  pup model is also checked against the click points: a find counts if it is within 40 px of a click.

**2. The fur seal groups:** mask mAP50 of each size group, see
[Mask mAP50 of each fur seal group](#mask-map50-of-each-fur-seal-group).

**3. A count on a project, against the observer's manual count.** This is the real error of a count. It
needs hexagons and the observer's points, see [Check against the manual count](#check-against-the-manual-count).
Only the animals inside the hexagons are compared. *M* is the manual count, *A* the automatic count, and
*M*ₕ and *A*ₕ the counts in hexagon *h*.
- **Difference**: *A* − *M*, and in % (*A* − *M*) / *M* × 100. Missed animals and false finds cancel out here,
  so the difference can be near 0 while both are large.
- **Mean error per hexagon**: the mean of |*A*ₕ − *M*ₕ| over the hexagons, in animals. In %, it is the mean of
  |*A*ₕ − *M*ₕ| / *M*ₕ over the hexagons that have manual points. It shows how far the count of one small area
  can be off.
- **Matched animals**: an automatic point and a manual point in the same hexagon, closer than the match radius,
  are one animal. Each point is used once, the closest pairs first. The radius is the median body length of the
  automatic animals of that object, limited to 0.5–1.2 m.
- **Found (recall)**: matched / *M*. **Correct (precision)**: matched / *A*. **F1**: 2 × precision × recall /
  (precision + recall).
- **Missed**: *M* − matched. **Extra**: *A* − matched. An extra point is either a false find or an animal the
  observer did not mark.
- **Categories**: for the matched animals, the observer's category against the automatic class (see
  [Fur seal age groups](#fur-seal-age-groups) and [Sea lion age groups](#sea-lion-age-groups)).

This check covers fur seal adults, sea lion adults and juveniles, and sea lion pups. Fur seal pups are not
checked yet.

## Speed (RTX 5080 Laptop, Core Ultra 9 275HX)

One network window: sea lion 1280 px — CUDA 0.022 s, CPU 0.07 s; fur seal 1600 px — CUDA 0.035 s, CPU 0.12 s;
fur seal pup 2048 px — CPU about 0.25 s (measured in WSL). A pup window covers 8.2 m at 4 mm/px, against
24.6 m for the other models, so the pup model needs about 9 times as many windows for the same area.
On a 4096 × 4096 mosaic with three models inference took 0.6 s on CUDA, 0.7 s on DirectML and 2.3 s on the CPU,
with identical counts. On a real project a noticeable part of the time is reading the orthomosaic from
Metashape (block export), which does not depend on the GPU.

## Check on validation tiles (CPU, `--tile`)

| Set | Found / annotated | Precision | Recall |
| --- | --- | --- | --- |
| SSL_Adult, 8 tiles | 273 / 279 | 0.993 | 0.971 |
| SSL_Pup, 8 tiles | 224 / 238 | 0.987 | 0.929 |
| NFS_Ault, 8 tiles (up to 200 animals per tile) | 830 / 865 | 0.984 | 0.945 |

(a point is correct if it falls into an annotated animal that no other point took)

Each set is annotated for its own class only. So on sea lion tiles the fur seal and pup models find real fur
seals and pups that simply were not annotated in that set.

## Models and training

All four models are YOLO26n-seg, the nano size, with about 2.7 million parameters. Each one does instance
segmentation for one class. They were trained on the GPU in WSL (RTX 5080 Laptop) and exported to ONNX
(float32, opset 17), which runs in Metashape on the CPU or the GPU.

### Data

Every set is made of 1024 × 1024 px tiles with an outline for every animal (YOLO-seg). About 15 % of the tiles
are kept for validation. Each set is annotated for its own class only.

| Model | Set | Surveys | Tiles train / val | Animals | Median length in a tile |
| --- | --- | --- | --- | --- | --- |
| `ssl_adult` | SSL_Adult | 168, 2016–2021 | 11 291 / 1 992 | 114 666 | 194 px (2.3 m at 12 mm/px) |
| `ssl_pup` | SSL_Pup | 145, 2018–2021 | 14 059 / 2 494 | 93 951 | 87 px (1.0 m) |
| `nfs_adult` | NFS_Ault | 145, 2017–2021 | 20 070 / 3 578 | 579 581 | 89 px (1.1 m) |
| `nfs_pup` | NFS_Pup_SAM | 14, 2018–2022 (23–31 July) | 74 616 / 13 204 | 1 424 054 | 127 px (0.64 m at 5 mm/px) |

All surveys are from June to August. The pixel size (GSD) of the tiles is not recorded in the data. 12 mm/px
is an estimate from the animals' lengths. The NFS pup tiles are finer, about 5 mm/px (see
[Limits of each model](#limits-of-each-model)). If the real GSD is known, set it in the dialog, or as
`tile_gsd_mm` in the model's `.json`.

### Training

The training script is `train_seals.py` (Ultralytics 8.4). It is started from the R scripts
`train_<model>_gpu.r`. The training scripts are not part of this repository. The tile is shrunk to the network input
(`train_imgsz`). The plugin reads the orthomosaic at the same scale, with a window twice as large: four times
the area.

| Model | Input, px | Model scale | Window in the plugin | Epochs: limit / run / best | Time | Mask mAP50 / mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| `ssl_adult` | 640 | 19.2 mm/px | 1280 px = 24.6 m | 100 / 100 / 100 | 4.6 h | 0.989 / 0.685 |
| `ssl_pup` | 640 | 19.2 mm/px | 1280 px = 24.6 m | 100 / 100 / 100 | 5.4 h | 0.974 / 0.527 |
| `nfs_adult` | 800 | 15.4 mm/px | 1600 px = 24.6 m | 80 / 66 (stopped itself) / 45 | — | 0.983 / 0.603 |
| `nfs_pup` | 1024 | 5.0 mm/px | 2048 px = 10.2 m | 40 / 28 (stopped by hand) / 27 | 17.5 h, plus 2.5 h of SAM | 0.659 / 0.498 |

Augmentations. They are the same for all four models; the per-model numbers are in the table below.
- Any rotation (0–180°) and flips: the images look straight down.
- Scale changed by up to ± `scale` (±0.5 means from ×0.5 to ×1.5); shift by up to 10 %.
- Mosaics of four tiles, switched off for the last 10 epochs.
- Colour and light: saturation ±0.5, brightness ±0.4.
- Flight height (`aug_altitude.py`): with probability `alt_p` a tile loses detail by a random factor of up to
  `alt_fmax` (it is shrunk and enlarged back). Sometimes motion blur, JPEG re-compression and sensor noise are
  added. This imitates images taken from 20–60 m and brought to one scale.

| Model | scale | alt_p | alt_fmax | Batch | Patience, epochs | max_det per window |
| --- | --- | --- | --- | --- | --- | --- |
| `ssl_adult` | ±0.5 | 0.5 | 3.0 | 16 | 20 | 500 |
| `ssl_pup` | ±0.4 | 0.4 | 2.5 | 16 | 20 | 500 |
| `nfs_adult` | ±0.4 | 0.4 | 2.5 | 16 | 15 | 1000 |
| `nfs_pup` | ±0.3 | 0.3 | 2.0 | 8 | 10 | 1000 |

Training stops when the validation score has not improved for *patience* epochs. The weights that are kept
(`best.pt`) are those of the best epoch by the Ultralytics score: 0.1 × mAP50 + 0.9 × mAP50-95, for boxes and
masks.

### Export and retraining

After training, `train_seals.py` does the following:
1. checks `best.pt` on the validation tiles;
2. exports it to ONNX with the plugin's window (2 × the input) and an end-to-end head that returns at most
   `max_det` animals;
3. writes the `.json`: input and window size, animal length in the tiles, `max_det` and the validation mAP.

Both files go to `RESULTS_GPU/models` of the training folder. Copy `<model>_seg.onnx` and `<model>_seg.json`
into `models` here. To train in WSL:

```
Rscript train_nfs_adult_gpu.r      # one model
Rscript train_auc_all_gpu.r        # all four in turn
```

- An interrupted training resumes from `last.pt` when the script is run again.
- A model whose `.onnx` is already in `RESULTS_GPU/models` is skipped. To retrain it, delete that file.
- To export the best weights without training, run `train_seals.py` with the R script's arguments plus
  `--export-only`.
- After retraining `nfs_adult`, run `tools/eval_groups.py --write` again: it writes the group table into the
  model's `.json`.
- After retraining `nfs_pup`, add `"tile_gsd_mm": 5.0` and `"infer_zoom": 1.25` to its `.json` again: the
  export does not write them.
- The NFS pup outlines are built once, by `run_pup_sam.sh` (SAM first, then training).
  A rerun skips SAM when `NFS_Pup_SAM/sam_report.json` exists.

### Limits of each model

Common to all four:
- **One class per model.** The models do not tell sex or age. Fur seal adults are split by body size (see
  [Fur seal age groups](#fur-seal-age-groups)); sea lion adults by the pups and body size (see
  [Sea lion age groups](#sea-lion-age-groups)).
- **Scale.** A model expects the animals at the size they had in training, give or take its `scale`. The tile
  GSD is only an estimate. A wrong GSD makes every animal too large or too small for the model, and it misses
  them.
- **Coarse orthomosaics.** An orthomosaic coarser than the model scale is enlarged for it. The height
  augmentation covers images up to about `alt_fmax` times less detailed than the training tiles. Beyond that,
  small animals are lost, pups first.
- **One animal, two models.** Each set is annotated for its own class only, so on a mixed haul-out one animal
  can be found by two models (a sea lion pup and a fur seal look alike). The **Same animal in two classes,
  IoU** rule keeps the more confident class; a fur seal pup on a sea lion pup is dropped, and a fur seal pup
  next to sea lions becomes a sea lion pup (**Fur seal pup next to a sea lion is a sea lion pup**). Points left on
  one animal after that are merged by **One animal - one point**; a pup lying on an adult keeps both points, so
  a few pairs where the adult model's outline is wider than the pup can stay.
- **Dense colonies.** A window returns at most `max_det` animals: 500 sea lions or 1000 fur seals. In a denser
  colony, use a smaller **Prediction window**.
- **Season.** Only summer surveys (June–August) were used for training.

**`ssl_adult`**
- Mask mAP50 0.989. On the validation tiles it found 97 % of the animals, and 99 % of its points were correct.
- Bulls, females and juveniles are one class; the plugin splits them after counting.
- Against the observer's full counts of three surveys (see [Sea lion age groups](#sea-lion-age-groups)): found
  95–98 % of the adults, and 99–99.6 % of its points were correct.

**`ssl_pup`**
- Mask mAP50 0.974, but mAP50-95 only 0.53: pup outlines are less exact than those of adults.
- On the validation tiles it found 93 % of the pups, and 99 % of its points were correct.
- Against the observer's full counts (see [Sea lion age groups](#sea-lion-age-groups)) it found 85 % of the
  pups on 20 June, 76 % on 26 June and only 52 % on 9 July; 94–97 % of its points were correct. Why it misses
  more later in the season: see [Survey conditions](#survey-conditions) - in July the pups swim, lie under the
  adults and in wet black pods.

**`nfs_adult`**
- Mask mAP50 0.983. The data have up to 210 animals in a tile.
- On 20260620_085126 the count was 3.2 % below the manual count, with F1 0.954.

**`nfs_pup`**, trained 2026-12-10:
- **Labels:**
  - The NFS_Pup set marks every pup as a fixed square at a clicked point, not as an outline. A model trained
    on those squares (2026-12-09, mask mAP50 0.07) found nothing.
  - This model learnt instead from outlines that SAM 2.1 drew from the clicks
    (`sam_pup_masks.py`, set `NFS_Pup_SAM`). SAM outlined 94 % of the 1.42 million
    clicked pups; the rest got a disc of the survey's typical pup size.
  - 2382 tiles whose label covers the whole tile were left out.
- **Training:** stopped by hand at epoch 28 of 40, because mask mAP50 had not changed since epoch 10. The model
  is epoch 27.
- **Check against the clicks** on 800 validation tiles (a find counts if it is within 40 px of a click):

  | Confidence threshold | Clicked pups found | Finds per click |
  | --- | --- | --- |
  | 0.40 | 71 % | 1.08 |
  | 0.30 | 83 % | 1.31 |

  The dialog default is 0.35.
- **Unannotated tiles:** 23 380 NFS_Pup tiles (26 %) have no annotation at all.
  - On 80 % of them the model finds 5 pups or more. The ones looked at are real pods of pups.
  - So many "finds without a click" are real pups, and the validation precision is understated.
  - Training also used these tiles as tiles with no pups, which holds the model back.
- **Dense pods:** in very dense pods (2018) it misses pups lying on top of each other.
- **Scale:** the NFS_Pup tiles are finer than the other AUC tiles: a pup is about 127 px long in them. So
  `nfs_pup_seg.json` sets `"tile_gsd_mm": 5.0`; the other models use 12 mm/px.
  - 5.0 is an estimate from pup size. If the real GSD of the 2018–2022 pup surveys is known, change that
    number.
  - `"infer_zoom": 1.25` makes the pups 25 % larger on the window than in training: the model reads the
    orthomosaic at 4.0 mm/px (a window of 2048 px = 8.2 m). Misses were in the dense pup pods. On
    20260724_141038_01 (the observer's whole pup count; the 3 densest 40 × 40 m squares, 8406 pups):

    | Scale | Pup on the window | Found | Found where 25+ pups lie within 2 m | Extra |
    | --- | --- | --- | --- | --- |
    | 5.0 mm/px | × 1.00 | 80.2 % | 78.3 % | 176 |
    | 4.5 mm/px | × 1.11 | 82.5 % | 80.9 % | 163 |
    | 4.0 mm/px (default) | × 1.25 | 83.7 % | 82.5 % | 198 |
    | 3.5 mm/px | × 1.43 | 84.1 % | 82.7 % | 200 |

    Beyond × 1.25 there is little more to gain. 1 in 6 pups in the pods is still missed: the model itself
    (mask mAP50 0.66, the unannotated tiles - see above).
  - At 4 mm/px the pup model reads 9 times as many pixels as at 12 mm/px, so it is the slowest model.
  - An orthomosaic coarser than 4 mm/px is enlarged for it.

## Fur seal age groups

The fur seal annotation has one class, `nfs_adult`: no bulls, females, bachelors or juveniles were marked. The
plugin makes these groups after counting, from where an animal lies and how large its outline is.

**What is needed**
- The class **Northern fur seal adult** ticked.
- **A polygon around the harems**, in any shape layer of the chunk.
  - The plugin picks it by name: `Rookery`, `harem`, `breeding`, `лежбище` or `гарем` in the polygon's or
    the layer's name. It can also be chosen in **Rookery polygon**.
  - Everything inside the polygon is taken as the breeding rookery, everything outside as non-breeding
    ground. So draw it along the edge of the harems.
- **Enough females inside the polygon.** Their median body area is the yardstick. With only a few animals
  inside, or mostly bulls, the thresholds are wrong.
- **One quality of image over the whole area.** The areas are compared with each other, so the absolute GSD
  does not matter. But in a blurred part, or a part at another scale, the animals' areas shift.

**How the groups are made: body outline morphometry** (default; tab Settings, fur seal **Groups by**)
1. Every fur seal outline is turned along the body and measured (length, largest width). Both are divided by
   their medians over the fur seals inside the polygon (mostly females).
2. Size = length^0.8 × largest width^1.2 (the width tells bulls best; a lying animal is often bent, so the
   length is weaker).
3. Inside the polygon: size ≥ 2.10 is a bull `TF`, the rest are females `F`.
4. Outside: a bull-sized one (size ≥ 2.50) is a territorial bull `TF` (the observer's `TN`) if the polygon edge is
   closer than **Morphometry: bull outside is TF if the rookery edge is closer than** (7.5 m) and no other fur
   seal adult is closer than **… and no fur seal closer than** (2.0 m); otherwise `AN`. The smaller ones are `Bch`.
5. The values of steps 2–4 are in `models/nfs_groups_morph.json`, fitted on the observer's counts (below). The
   results say how many bulls were found outside the polygon.

**How the groups are made: body area thresholds**
1. Every fur seal outline gives the body size seen from above: area in m² (`area_m2`) and length along the
   body (`body_len_m`, the long side of the smallest rotated rectangle around the outline).
2. *M* is the median area of the fur seals whose centre is inside the polygon. Females are the vast majority
   there, so *M* is a typical female.
3. Inside the polygon: an animal of area ≥ **Bull if body area from** × *M* (default 2.0) is a **bull**;
   otherwise a **female**.
4. Outside: an animal of area ≥ **Outside - bachelor if body area from** × *M* (default 2.0) is a
   **bachelor**; otherwise a **juvenile**. If no animal inside the polygon could be measured, all animals
   outside are bachelors.
5. The thresholds in m² are shown in the results.

Why a threshold relative to the females: bulls are 2.5–4 times larger than females, so 2 × *M* falls between
them, whatever the exact scale. On one real rookery the females were 0.10–0.25 m² and the bulls
0.35–0.80 m². On the validation tiles the females were up to 0.63 m² and the bulls 1.1–2.6 m². Outside the
rookery there are usually two groups: female-sized animals (1–1.4 × *M*) and bull-sized ones (about 3 × *M*).

**What the groups mean.** They are size groups, not sex or age:
- *bull*: an animal inside the rookery at least the factor × *M*. Mostly territorial males, but also two
  touching animals outlined as one.
- *female*: a smaller animal inside the rookery, mostly females.
- *bachelor*: a large animal outside the rookery, mostly adult and subadult males.
- *juvenile*: a smaller animal outside the rookery: young animals, and also females resting outside it.

Where the errors come from:
- An animal partly hidden by another, or curled up, looks smaller.
- Two touching animals outlined as one look twice as large.
- An animal on the edge of the polygon is placed by its centre.

Pups are not part of the split: they have their own model.

**Choosing the factors with a manual count.**
- If the chunk has a manual count in hexagons (see [Check against the manual count](#check-against-the-manual-count)),
  the results show the observer's categories (TF, TN, AN, F, Bch) against the automatic classes for the
  matched animals.
- Ideally the categories fall into the classes like this:

  | Category | Expected class |
  | --- | --- |
  | `TF`, `TN` (territorial males) | *bull*: large, inside the rookery |
  | `F` | *female* |
  | `AN`, `Bch` | *bachelor*; a small bachelor becomes *juvenile* |

  These are size groups, so two cases always differ from the table:
  - an `AN` male lying inside the rookery polygon is counted as a *bull*;
  - a female outside the polygon is counted as a *juvenile*.
- Change the factors until each category falls mostly into its class.
- Then use those factors for the other projects of that survey.

**The morphometry rule, fitted on the observer's counts (11 December 2026).** The user asked to tell the fur seal
bulls by the body outline, with the rule fitted on the fur seal counts.
- Data: `H:\NFS_DB\2026_138_OPP`, the observer's codes `TF`, `TN`, `F`, `AN`, `Bch` inside the hexagons (26–30
  hexagons of about 11 × 19 m per survey) of 9 surveys, 20 June – 25 July 2026 (20260718 holds only some `F` and
  `TF`: used for the groups, not for the counts). Polygons of layer `Rookery`.
- The model was run on each whole orthomosaic, so that the neighbours are complete. An observer's point inside
  a model outline gives that animal its code: 7 052 animals (`TF` 171, `TN` 179, `F` 2349, `AN` 872, `Bch` 3481).
- Each survey was predicted by a rule fitted on the other 8; the counts are compared inside the hexagons.

Where the observer's groups lie and how large they are (median; sizes against the median in the rookery):

| | `TF` | `TN` | `F` | `AN` | `Bch` |
| --- | --- | --- | --- | --- | --- |
| Inside the rookery polygon | 97 % | 2 % | 100 % | 0 % | 0 % |
| To the polygon edge, outside | — | 4.1 m | — | 21 m | 31 m |
| Nearest fur seal adult | 1.1 m | 3.1 m | 0.5 m | 1.2 m | 0.7 m |
| Area, × median | 3.0 | 3.5 | 0.99 | 3.4 | 1.4 |
| Largest width, × median | 1.72 | 1.72 | 1.00 | 1.66 | 1.07 |
| Length / width | 2.5 | 2.7 | 2.3 | 2.9 | 2.9 |

`TN` are bulls of the same body as `TF` and `AN`; they hold a territory by the rookery edge, alone, before or
without females. By size alone they fall into `AN`, which is why the earlier rule found only 4 of 179 of them.

| Groups by (each survey by a rule fitted on the others) | Macro-F1 | Count error | `TF` auto / observer | `TF` F1 | `AN` F1 | `Bch` F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Body area, the plugin defaults (2.0 / 2.0) | 0.796 | 0.431 | 174 / 352 | 0.63 | 0.66 | 0.89 |
| Body area, refitted (2.00 / 2.80) | 0.816 | 0.289 | 202 / 352 | 0.62 | 0.70 | 0.94 |
| Body area + territorial bulls by place | 0.858 | 0.192 | 365 / 352 | 0.77 | 0.72 | 0.94 |
| **Length^0.8 × width^1.2 + territorial bulls by place (default)** | **0.863** | **0.185** | **348 / 352** | **0.79** | **0.73** | **0.94** |
| Softmax over 22 outline and placement features | 0.835 | 0.185 | 332 / 352 | 0.72 | 0.72 | 0.94 |

`TF` here includes `TN`; `F` F1 is 1.00 in every row. The values were the same (2.10 / 2.50 / 7.5 m / 2.0 m) in 7
of the 9 fits. The observer's `TN` made `TF`: 104 of 179; 53 stay `AN` (a neighbour closer than 2 m, or farther
than 7.5 m from the polygon). 51 `AN` became `TF`. The `F` count is low (2336 / 2716) because the model misses
females in the dense harems, not because of the groups: 2342 of 2349 matched females are `F`.

What the rule needs: a rookery polygon drawn along the edge of the harems (the territorial bulls are measured
from it), and the counted area larger than the harems, so that the neighbours are seen. A run on a few hexagons
cuts the neighbours at their edges.

### Mask mAP50 of each fur seal group

The fur seal annotation has one class, `nfs_adult`. To score bulls, females, bachelors and juveniles separately,
`tools/eval_groups.py` gives every annotated polygon of the validation set a group by the plugin's own rule:
large if its area is at least *factor* × the median area, otherwise small. Each predicted mask gets a group in
the same way. A prediction counts as correct only if its mask overlaps an annotated animal of the **same**
group with IoU ≥ 0.5. That is how a model with these classes would be scored. Bull and bachelor are the large
group, female and juvenile the small one, each at its own factor. The table for factors 1.0–5.0 is stored in
`models/nfs_adult_seg.json`. The dialog shows mask mAP50 for the chosen factors, and the results window and
`counts.csv` show it next to each class.

NFS_Ault validation set: 3578 tiles, 93 996 animals. Mask mAP50 as one class is 0.981; the model reports 0.983.

| Factor | Annotated small / large | Small (female, juvenile) | Large (bull, bachelor) |
| --- | --- | --- | --- |
| 1.5 | 73 225 / 20 771 | 0.918 | 0.900 |
| 2.0 | 80 292 / 13 704 | 0.954 | 0.938 |
| 2.5 | 83 584 / 10 412 | 0.957 | 0.926 |
| 3.0 | 86 163 / 7 833 | 0.958 | 0.897 |
| 4.0 | 90 101 / 3 895 | 0.962 | 0.781 |

The groups come from size only, so these numbers measure how well the model finds an animal and draws its
outline the size of the annotated one. They do not check sex or age. Near the threshold an animal can fall
into the other group, which is why the scores drop at both ends of the table. The best balance is around
2.0–2.5. After the model is retrained, run it again:

```
"C:\Program Files\Agisoft\Metashape Pro\python\python.exe" tools\eval_groups.py <YOLO-seg NFS_Ault folder> --device cuda --write
```

## Sea lion age groups

The sea lion annotation has one adult class, `ssl_adult`. The plugin splits it after counting, from where an
animal lies against the pups and how large its outline is. Harems are where the pups are: females and
territorial bulls lie by the pups; non-harem bulls and subadult males lie apart.

**What is needed**
- Both sea lion classes ticked in tab Count, adult **and pup**, and **Split adults into age groups** ticked in tab
  Settings, group Steller sea lion. The groups are made around the pups, so **without counting the pups the sea
  lion age groups cannot be counted**: the adults are then counted as one class, `SSL adult`.
- A survey before the harems break up (see *Season* below).
- Pups found by the model. With no pup found nothing is split, and the results say so.
- One quality of image over the whole area, as for the fur seals: the areas are compared with each other.

**How the groups are made: body outline morphometry** (default; **Groups by** in tab Settings, group Steller sea
lion)
1. Every sea lion outline is turned along the body and measured: length, largest, mean and middle width, length /
   width, the widths of its halves and ends, convexity, compactness, area. The sizes are divided by the medians of
   the adults with a found pup closer than 5 m.
2. Where it lies: found pups within 5 and 10 m, the nearest pup and adult, adults within 3, 6 and 10 m, its area
   against its neighbours within 8 m, the gap between its outline and the nearest pup outline, the nearest adult in
   a harem (at least 2 pups closer than 5 m).
3. The softmax of `models/ssl_groups_morph.json` (25 features, fitted on the observer's points inside the model
   outlines of 15 surveys) gives the group.
4. The harem period (before **Harems break up from**; also when the survey date is unknown). The user: a harem is
   the females with their pups; in the harem period there are no `SA` in the harems and no females outside them.
   - The harems are outlined: the found pups and the adults that step 3 calls `F` or `J`, linked when closer than
     4 m (centres), make clusters; a cluster with a pup is a harem.
   - The harem grows by the seals touching it (the user): an adult whose mask outline is closer than **Harem
     period - a seal touching a harem joins it** (0.1 m, one step) to the outline of a harem animal joins it.
   - The harem outline is the union of the mask outlines of its animals, with the gaps up to 2 m between them
     closed and the holes filled.
   - An adult whose centre is inside an outline is `TF`, `F` or `J`; outside, anything but `F`. Each takes the
     group of step 3 that is allowed there (the class biases of the harem period are in `harem_outline` of the
     model file).
   - The buffer (the user): an `SA` whose centre is closer than **Harem period - SA closer than this to a harem is
     F (buffer)** (2 m) to a harem outline is a female `F`. The results say how many.
   - The outlines go to the layer `AUC SSL harems`, the harems with their buffer to `AUC SSL harem buffer`, both
     also to `outlines.json`.
5. A `TN` or `AN` closer than **Bull outside harems is TF if a harem female is closer than** (4.5 m) to a harem
   `F` is `TF`; a `J` whose outline is closer than **Juvenile touching a pup is F** (0.05 m) to a pup outline is
   `F` (in the harem period only inside a harem). The results say how many each rule moved. Harem bulls lie at the
   edge of the females, mostly just outside the outline: the 4.5 m rule finds them there.

Without that file in the models folder the area thresholds are used, and the results say so.

**How the groups are made: body area thresholds** (all values in tab Settings, group Steller sea lion)
1. Every sea lion outline gives its body area seen from above (`area_m2`) and its length (`body_len_m`).
2. *M* is the median area of the adults with a found pup closer than 5 m; females are most of them.
3. An adult with at least 2 found pups closer than 5 m (**Harem - at least N pups closer than**) is in a harem:
   area ≥ 1.6 × *M* (**In harems - bull if body area from**) is a harem bull `TF`; area below 0.7 × *M* (**In
   harems - juvenile if body area below**, 0 = off) is a juvenile `J`; the rest are females `F`.
4. A bull outside the harems (area ≥ 1.7 × *M*, the `AN` size of step 6) closer than 4.5 m to a harem female of
   step 3 (**Bull outside harems is TF if a harem female is closer than**, 0 = off) is also a harem bull `TF`.
5. Otherwise a large adult (area ≥ 2.3 × *M*, **Territorial bull - body area from**) with no other sea lion,
   pups aside, closer than **Territorial bull - nobody (but pups) closer than** (default 5.5 m: its territory)
   is a territorial bull without females `TN`. **Territorial bull - a pup closer than** can also require a pup
   nearby (default 0 = anywhere).
6. The other adults, outside the harems: area ≥ 1.7 × *M* (**Outside harems - bull (AN) if body area from**) is
   a non-harem bull `AN`; area ≥ 0.75 × *M* (**Outside harems - subadult male (SA) if body area from**, 0 = off)
   is a subadult male `SA`; the rest are juveniles `J`.
7. A juvenile `J` whose mask outline is closer to the outline of a pup than **Juvenile touching a pup is F**
   (0 = off) is its mother, a female `F`.
8. The thresholds in m², and how many animals steps 4 and 7 moved, are shown in the results.

Two pups and not one: the pup model finds some false pups among the bachelors (the observer's `AN` lie 18 m from
the nearest observer's pup in June, but 10 m from the nearest pup found by the model), and a single false pup
pulled a bachelor into a harem.

**Season.** From early July the sea lion harems break up and the pups scatter, so the age composition cannot be
told exactly. The survey date is read from the photos (EXIF), else from the project name (all 53 orthomosaics of
2026 had it in the photos), and shown in tab Settings. With no date the season is not checked, and the plugin asks
to rename the project so that its name starts with the date:
- before **Harems break up from** (default 1 July): the groups are made;
- from that day: the groups are made, and the window and the results warn that they are not exact;
- from **No age groups from** (default 1 August): sea lion adults are counted as one class, and the results say
  that the model cannot tell the age groups then.

The observer's counts of 2026 end on 22 July. Up to that day the plugin agreed with the observer in July as well
as in June (below). Whether the observer's July groups are themselves right is beyond these data.

### Where each group lies: the 2026 season study

**Data.** `H:\SSL_DB\2026_138_OPP` holds 53 orthomosaics of one rookery, 16 June – 14 August 2026. The observer
marked every animal of the rookery (codes `TF`, `TN`, `AN`, `SA`, `F`, `J`, `P`) on 22 of them, from 16 June to
22 July; the other surveys have no manual count, so August could not be checked. Both sea lion models were run
on each of the 22 whole orthomosaics. An automatic point and an observer's point closer than 1.2 m (pups 0.8 m)
are one animal. The models found 91–99 % of the observer's adults, and 63–87 % of the pups in June, 42–84 % in
July.

**Training and validation.** The surveys were sorted by date, and every third one went to validation:
20260618, 20260622, 20260625, 20260629, 20260702, 20260709, 20260714 (7 surveys, 30 448 adults). The other 15
surveys (60 179 adults) were used to choose the values.

Where the observer's groups lie (matched adults, median; *M* = median area of the adults within 5 m of an
observer's pup):

| Group | To the nearest pup, Jun / Jul | To the nearest other adult | Adults within 4 m | Body area, × *M* |
| --- | --- | --- | --- | --- |
| `F` female | 0.9 / 0.8 m | 1.2 / 1.0 m | 14 / 17 | 1.02 (0.76–1.26) |
| `J` juvenile | 1.5 / 1.2 m | 0.8 / 0.8 m | 19 / 18 | 0.66–0.69 (0.50–0.86) |
| `TF` harem bull | 2.1 / 1.9 m | 1.9 / 1.7 m | 8 / 10 | 2.2–2.3 (1.6–3.0) |
| `TN` territorial bull, no females | 6.5 / 4.1 m | 5.9 / 5.7 m | 0.3 / 0.3 | 2.3–2.45 (1.5–3.0) |
| `AN` non-harem bull | 18 / 10 m | 3.0 / 3.2 m | 4 / 3 | 2.2–2.3 (1.3–2.8) |
| `SA` subadult male | 17 / 9 m | 1.2 / 1.3 m | 9 / 8 | 1.1–1.2 (0.8–1.7) |

(10–90 % in brackets.) What tells the groups apart:
- **pups nearby** separate the harems (`F`, `J`, `TF`) from the bachelors (`AN`, `SA`);
- **body area** separates bulls (2.2–2.45 × *M*) from females (1.0 ×), juveniles (0.7 ×) and subadult males
  (1.1 ×);
- **the nearest other adult** separates `TN`: nobody within 4 m around nearly all of them (0.3 adults on
  average), while every other group has neighbours.

How the rookery changes over the season (the observer's counts):
- females on land: 3100–3650 in June, 2070–2680 in July;
- pups: 2200 on 16 June, 3400–3500 from the end of June, so pups per female rise from 0.6 to 1.4–1.7 in July;
- harem bulls `TF`: 150–200 in June, 87–102 on 21–22 July;
- territorial bulls `TN`: 1–38 per survey, with no trend;
- in July `AN`, `SA` and `TN` lie twice as close to the pups as in June. The bachelors come into the harem area,
  which is what makes the groups harder to tell.

The size ratios between the groups do not change over the season. *M* itself falls from 0.54–0.65 m² in June to
0.48–0.52 m² on 21–22 July.

**The fitted values.** The rule above was fitted on the training surveys for both goals at once: the F1 of the
five groups, and their counts. The values below are the result. The table compares them with the earlier
defaults (harem = one pup within 5 m, territorial bull from 1.6 × within 4 m and a pup within 10 m, juvenile below
0.75 ×, outside bull from 1.7 ×), on the validation surveys.

| On the 7 validation surveys | Earlier defaults | Fitted defaults |
| --- | --- | --- |
| Agreement with the observer | 84.5 % | 86.1 % |
| Macro-F1 of the 5 groups | 0.677 | 0.684 |
| Count error (mean of the groups) | 0.32 | 0.17 |
| Harem bulls / `TF` | 1129 / 1189 | 1014 / 1189 |
| Territorial bulls / `TN` | 331 / 162 | 118 / 162 |
| Females / `F` | 21 449 / 22 202 | 21 919 / 22 202 |
| Non-harem bulls / `AN` | 602 / 874 | 749 / 874 |
| Juveniles / `J` + `SA` | 7231 / 6848 | 6942 / 6848 |
| F1: harem bull, territorial, female, non-harem bull, juvenile | 0.79, 0.45, 0.91, 0.55, 0.69 | 0.82, 0.36, 0.92, 0.62, 0.71 |

The count error of a group is the sum over the surveys of |auto − observer|, divided by the observer's total. On
the training surveys the fitted values give nearly the same numbers (macro-F1 0.681, count error 0.21), so they
are not tuned to those surveys alone. June and July of the validation surveys:
- June: macro-F1 0.676 and count error 0.14 (earlier 0.658 and 0.41);
- July: 0.679 and 0.20 (earlier 0.688 and 0.27).

Validation, the fitted defaults (rows: observer, columns: plugin):

| | Harem bull | Territorial | Female | Non-harem bull | Juvenile |
| --- | --- | --- | --- | --- | --- |
| `TF` | 897 | 10 | 114 | 94 | 67 |
| `TN` | 28 | 49 | 2 | 47 | 31 |
| `F` | 13 | 0 | 20 169 | 0 | 1797 |
| `AN` | 41 | 58 | 14 | 481 | 222 |
| `J` + `SA` | 32 | 1 | 1535 | 125 | 4621 |

What was tried and not kept:
- separate values for June and for July: the July values were no better on the July validation surveys;
- a decision tree on ten placement features (pups within 5 and 10 m, adults within 3, 6 and 10 m, the nearest pup
  and adult, area against *M* and against the neighbours, the date). It reached macro-F1 0.70, about as much as
  the rule, so these features give little more.

**Six groups: `SA` apart from `J`.** The table above counts `SA` with `J`. With **SA** split off by size outside
the harems (0.75 × *M*; fitted on the training surveys, other values as above), on the validation surveys `SA`
3108 / 3019 and `J` 3834 / 3829, F1 0.69 and 0.61. The distance to the pups added nothing. In the harems `SA` are
the size of females and cannot be told from them (385 `SA` counted as females).

**`TF` next to the harem females.** The observer's `TF` lie 1.9 m from the nearest observer's `F` (median, 94 %
closer than 4.5 m), `TN` 7.0 m and `AN` 16 m (94 % farther than 4.5 m). 4.5 m separates them best on the
training surveys (validation: 91.8 % and 94.7 %). With this step (step 4 of the rule) and the outside bull size
from 1.8 to 1.7 × *M*, on the validation surveys:

| | Without step 4 | With step 4 |
| --- | --- | --- |
| Count error (mean of the 6 groups) | 0.178 | 0.171 |
| Macro-F1 of the 6 groups | 0.669 | 0.666 |
| Harem bulls / `TF` | 1014 / 1189, F1 0.82 | 1138 / 1189, F1 0.83 |
| Non-harem bulls / `AN` | 749 / 874 | 758 / 874 |
| Subadult males / `SA` | 3108 / 3019 | 2975 / 3019 |

**A juvenile touching a pup is a female** (step 7, the user's rule). Measured on the mask outlines (the 22
surveys were counted again with the outlines kept): the gap between the outline of an adult and that of the nearest
pup. The observer's animals with a gap of at most 0.05 / 0.1 m: `F` 6.3 % / 24.8 %, `J` 2.1 % / 6.8 %, `SA`
0.1 % / 0.4 %. Of the model juveniles the rule turns into females, the observer marked:

| Gap at most | Turned into F | The observer's `F` | The observer's `J` | Count error, validation |
| --- | --- | --- | --- | --- |
| off | 0 | — | — | 0.171 |
| 0.05 m (default) | 182 | 68 | 103 | 0.170 |
| 0.1 m | 607 | 236 | 349 | 0.171 |
| 0.2 m | 1165 | 490 | 631 | 0.175 |

The observer often puts a juvenile right against a pup, so the rule is kept to a real touch, where it changes
nothing on the counts. By the centres of the animals instead of the outlines it was the same: of the juveniles
with a pup within 0.5 m, 100 `J` and 77 `F`.

**Groups by the body outline morphometry (the default since 11 December 2026).** The user asked to take the
groups from the shape of the body outlines, with the rule fitted on the observer's points put onto the model's
outlines. An observer's point inside a model outline gives that animal the observer's code (90 504 of the 93 404
adult points of the 22 surveys lay inside an outline, 259 more within 0.15 m; 90 373 outlines got one point, 195
got two and are left out). The same animals had the same codes by the centre distance in 99.9 %.

Every outline is turned along its body and drawn at 1 cm; from it come the length, the largest, mean and middle
width, length / width, the widths of the two halves and of the two ends, convexity (area / convex hull area) and
compactness (4π area / perimeter²). Sizes are relative to the medians of the adults next to a pup in the same survey.
The observer's groups (median):

| | `TF` | `TN` | `F` | `AN` | `SA` | `J` |
| --- | --- | --- | --- | --- | --- | --- |
| Area, × median | 2.23 | 2.37 | 1.02 | 2.23 | 1.13 | 0.67 |
| Length, × median | 1.43 | 1.48 | 1.01 | 1.48 | 1.05 | 0.80 |
| Largest width, × median | 1.66 | 1.67 | 1.00 | 1.57 | 1.10 | 0.82 |
| Length / width | 2.52 | 2.59 | 2.98 | 2.74 | 2.90 | 2.88 |
| Compactness | 0.65 | 0.65 | 0.60 | 0.63 | 0.60 | 0.61 |

The width tells bulls from females best (AUC 0.99 for `TF` / `F`, as the area); bulls are stockier (length /
width 2.5 against 3.0). The length is weaker (0.88): a lying animal is often bent. Bulls in and out of the harems
(`TF`, `TN`, `AN`) have the same body: they differ only by where they lie.

Fitted on the 15 training surveys, on the 7 validation surveys:

| Groups by | Macro-F1 | Count error | `TF` | `TN` | `F` | `AN` | `SA` | `J` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Body area thresholds (the rule above) | 0.666 | 0.170 | 0.83 | 0.36 | 0.92 | 0.60 | 0.68 | 0.61 |
| The same rule, size = length × width^1.5 | 0.680 | 0.157 | 0.84 | 0.39 | 0.92 | 0.60 | 0.70 | 0.63 |
| Softmax, outline only | 0.488 | 0.169 | 0.65 | 0.02 | 0.87 | 0.44 | 0.29 | 0.66 |
| Softmax, placement only | 0.679 | 0.166 | 0.87 | 0.31 | 0.93 | 0.59 | 0.72 | 0.65 |
| Softmax, outline and placement | 0.719 | 0.138 | 0.89 | 0.34 | 0.93 | 0.70 | 0.77 | 0.67 |
| **The same, then the two rules (default)** | **0.715** | **0.151** | **0.89** | **0.33** | **0.93** | **0.70** | **0.77** | **0.67** |

(F1 per group.) The softmax takes 25 features of every adult: 12 of the outline (above, with the area and the
squares of the area and the width), and where it lies: pups within 5 and 10 m, the nearest pup and the nearest
adult, adults within 3, 6 and 10 m, its area against the median of its neighbours within 8 m, the gap between its
outline and the nearest pup outline, the nearest adult in a harem, whether it is in a harem, and the area and width
in a harem. Its weights are in `models/ssl_groups_morph.json`; the class biases were set so that the counts of the
training surveys match the observer's. The shape alone is not enough: a bull is a bull in a harem or outside it,
and the outline cannot say where it lies. The two rules of the user on top (`TN` / `AN` next to the harem females is
`TF`; a `J` touching a pup is `F`) move 77 and 56 animals on the validation surveys and change the scores little.
Validation counts, automatic / observer: `TF` 1150 / 1189, `TN` 130 / 162, `F` 21 714 / 22 202, `AN` 859 / 874,
`SA` 2890 / 3019, `J` 3999 / 3829.

To refit after new counts: the study scripts (`ssl_morph.py`, `ssl_morph_fit2.py`) take the features from
`auc_core.pipeline.ssl_group_features`, the plugin's own code, so the weights fit the plugin exactly.

**Harem outlines in the harem period (11 December 2026).** The user: in the harem period there are no `SA` in
the harems and no females outside them; a harem is the females with pups - find the pups and outline the harem by
the females. Checked on the 12 surveys before 1 July: 8 training, 4 validation (18, 22, 25, 29 June).
- Without the rule the model already almost keeps it (the chosen outline below, 55 742 adults): of its 5505 `SA`
  111 lay inside a harem outline (the observer called them `F` 67, `SA` 30, `J` 7), of its 39 305 `F` 146 outside
  (the observer: `F` 67, `SA` 38, `J` 13). The observer breaks it more often: 659 of 5182 `SA` inside (13 %, most
  of them near the edge: 229 deeper than 1 m), 820 of 40 340 `F` outside (2 %).
- The outline was chosen on the training surveys among: female candidates `F` or `F` + `J`; link 1.5–5 m;
  closing 0.5–3 m; 1–3 pups. With `F` + `J`, 4 m, 1 pup the outline holds 98 % of the observer's `F` and 95 % of
  the `J`, 20 % of `TF` (they lie at the edge) and 0 % of `TN` and `AN`. Outlines by `F` alone at 2 m, or with 2–3
  pups, left more females outside and were worse (macro-F1 0.59–0.69).
- Allowing `SA` up to some depth inside and `F` up to some distance outside did not help on the training
  surveys: the strict rule stays.

| Before 1 July, 4 validation surveys | Macro-F1 | Count error | `TF` | `TN` | `F` | `AN` | `SA` | `J` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No outline, the class biases of the whole season | 0.708 | 0.173 | 0.90 | 0.21 | 0.93 | 0.74 | 0.78 | 0.68 |
| No outline, the class biases of the harem period | 0.718 | 0.164 | 0.90 | 0.26 | 0.94 | 0.74 | 0.79 | 0.68 |
| Harem outline, strict, the class biases of the harem period | 0.717 | 0.159 | 0.90 | 0.26 | 0.94 | 0.74 | 0.79 | 0.68 |

The class biases of the harem period are set on the 8 training surveys before 1 July; from 1 July the biases of
the whole season stay. The strict rule moved 813 of the 55 742 adults in the 12 surveys; after it no `SA` lies
inside an outline and no `F` outside. Validation counts, automatic / observer: `TF` 755 / 758, `TN` 69 / 73, `F`
13 574 / 13 809, `AN` 536 / 567, `SA` 1859 / 1862, `J` 2387 / 2464. The plugin's code gave the same group to every
adult of the 12 surveys as the study script.

**The harem grows by touching seals; the buffer (11 December 2026).** Then the user set two more rules: a seal
touching a harem by its body outline belongs to it, and an `SA` within 2 m of a harem is a female; both distances
are settings. The class biases were kept from the strict rule, so that the settings change only these steps (with
both at 0 the strict rule above is back). The same 12 surveys before 1 July:

| Rule (biases of the strict rule) | Training macro-F1 | Training count error | Validation macro-F1 | Validation count error |
| --- | --- | --- | --- | --- |
| Strict: no touch, no buffer | 0.722 | 0.173 | 0.717 | 0.159 |
| Touch 0.1 m, one step (joins 665 adults) | 0.718 | 0.175 | 0.716 | 0.154 |
| Touch 0.1 m as a chain (joins 791 adults) | 0.716 | 0.177 | 0.715 | 0.154 |
| No touch, buffer 1 m | 0.715 | 0.176 | 0.714 | 0.152 |
| Touch 0.1 m, one step, buffer 1 m | 0.714 | 0.178 | 0.714 | 0.151 |
| No touch, buffer 2 m | 0.708 | 0.184 | 0.706 | 0.168 |
| **Touch 0.1 m, one step, buffer 2 m (default, the user's values)** | **0.707** | **0.186** | **0.705** | **0.171** |

- The touch changes little. A wider touch (0.2–0.3 m) or a chain was a little worse on the training surveys.
- The 2 m buffer lowers the agreement with the observer. Within 2 m outside the outlines the observer has `TF`
  1068, `F` 356, `SA` 441, `AN` 80, `J` 44 (12 surveys): there are more subadult males than females. Of the 613
  `SA` the buffer made females the observer called 336 `SA` and 239 `F`. Validation counts, automatic / observer:
  `TF` 802 / 758, `TN` 69 / 73, `F` 13 902 / 13 809, `AN` 491 / 567, `SA` 1526 / 1862 (−18 %), `J` 2390 / 2464.
- Recalibrating the class biases with the touch and the 2 m buffer gave validation macro-F1 0.702, count error
  0.155, but `AN` F1 fell from 0.74 to 0.69; the biases of the strict rule stay.
- Set either distance to 0 in the settings to turn its rule off.

The plugin's code gave the same group to every adult of the 12 surveys as the study script (touch 0.1 m, buffer
2 m).

**`TN` from placement.** A territorial bull without females is told by its size and empty surroundings. The class
holds about as many animals as there are `TN` (118 / 162), but only a third of them are `TN`: lone `AN` look the
same from above. The earlier rule caught more `TN` (F1 0.45), but its class was twice too large.

**The observer's own review.** Six surveys also have the first version of the count, before review
(`Observer_count\<survey>_<observer>.kml` against `..._SDA.kml`, which is the one in the project). The review
changed the group of 4.8 % of the adults, mostly females into juveniles (967) and back (243). The line between
`F` and `J` is not sharp for people either.

**Where the errors come from**
- `SA` subadult males are the size of large females: in a harem they are counted as females.
- Small females and large juveniles overlap in size (1797 `F` counted as juveniles, 1535 `J` / `SA` as females).
- Lone non-harem bulls (`AN`) look like territorial bulls; `TN` with a neighbour closer than 5.5 m look like harem
  bulls or non-harem bulls.
- A pup the model misses can leave its mother and her neighbours outside the harem. In July the pup model found
  only 42–84 % of the pups.
- Two touching animals outlined as one look twice as large.

The study scripts are not part of the plugin.

## Fur seal harem spots

A model that outlines the harem spots of fur seals on the orthomosaic, so that the rookery polygons need not be
drawn by hand. It is a YOLO26n-seg with one class, `nfs_harem`, at 10 cm/px: eight times coarser than the
counting models. The spots range from a few metres to hundreds of metres across.

In the plugin: **Rookery → Find the harem spots with the model** (see [Running](#running)); the code is
`auc_core/harems.py`, the model `models/nfs_harem_seg.onnx`. The orthomosaic is read in blocks at 5 cm/px and
averaged to 10 cm/px, as the training tiles were; the model runs in 1024 px windows (102 m) that overlap by 1/8
on each side. Pieces under 0.25 m² are dropped. The spots are saved as the layer `AUC NFS harem spots`; holes
inside a spot are not kept. On the 2026 surveys this took about 8 s per survey on the GPU, besides the count.

The user's rules on the spots of the model, applied before they are saved and used:
- **No fur seal harem inside a sea lion harem, though the two may overlap.** A spot with more than **Harem spots
  (model) - dropped if inside sea lion harems more than** (default 50 % of its area; 0 = off) inside the sea lion
  harem outlines (layer `AUC SSL harems`, made when the sea lion adults are split in the harem period) is
  dropped; a spot that overlaps them less is kept whole. So the sea lions are split first, then the fur seals.
- **A fur seal harem is not one animal.** A spot with fewer than **Harem spots (model) - at least this many fur
  seal adults** (2 by default; 0 turns it off) fur seal adults inside it, by their centres, is dropped.
- **Fur seal harems, unlike sea lion harems, can be without pups.** Only the fur seal adults count here; the pups
  are never needed for the spots or the fur seal groups.

The results say how many spots each rule dropped. A layer of spots edited by hand and chosen
as the rookery is used as it is.

The layer can be corrected by hand and chosen as the rookery of the next count. Only the outer outline of a
polygon is used, as for any rookery polygon: a hole cut into a spot is ignored, so reshape or delete the spot
instead.

**The fur seal groups with the spots instead of the Rookery polygons**: same counts, the same rule
`nfs_groups_morph.json`, the spots at the default settings (confidence from 0.05, not grown).

| | Spots of the model | Rookery polygons |
| --- | --- | --- |
| The observer's hexagons, 9 surveys: macro-F1 / count error | 0.848 / 0.174 | 0.866 / 0.157 |
| F1 of TF / F / AN / Bch | 0.74 / 0.98 / 0.73 / 0.93 | 0.78 / 1.00 / 0.74 / 0.94 |

On the whole orthomosaics of the 21 surveys before August with complete Rookery polygons, the spots against the
polygons:

| Group | Total | Per survey, mean difference | Largest |
| --- | --- | --- | --- |
| TF | +3.2 % | 4.6 % | +9 % (3 July) |
| F | −0.4 % | 0.8 % | −3 % (15 July) |
| AN | −2.9 % | 3.4 % | −14 % (15 July) |
| Bch | +1.1 % | 1.7 % | +13 % (15 July) |

Where the polygons are incomplete, the spots keep the groups. On 17 July, with one Rookery polygon, the polygons
gave TF 27 and F 608 and the spots TF 739 and F 12 169. On 27 July, with the northern half only, the polygons
gave TF 162 and F 3 699 and the spots TF 511 and F 9 749.

Settings tried, none better than the default (scratch study `harem_split_eval.py`, `harem_split_eval2.py`):
- confidence 0.03, or 0.10 with the spots grown by 1 m: against the observer within 0.01 of the default
  (macro-F1 0.849–0.850, count error 0.167–0.170). But at 0.03 TF is +6 % against the polygons. At 0.10 some
  large low-confidence July spots are lost: on 3 July F fell by 21 %. At 0.20: 0.835 / 0.199;
- the spots grown by 0.5 or 1 m: TF +6 % and +9 % against the polygons. Grown by 2–5 m: macro-F1 0.79–0.83;
- gaps between spots closed (2 or 5 m): no better;
- the rule refitted on the spots (each survey by the others): macro-F1 0.845, count error 0.183, worse than the
  rule as it is;
- the territorial bull edge 3–15 m instead of 7.5 m: 7.5 m stays the best.

The Rookery polygons stay a little better against the observer, so a chunk with a Rookery polygon keeps it as
the default.

**Training set** (`NFS_Harem`, 11 December 2026). The user's rules:
- fur seal harems last until 1 August, so only surveys before 1 August are used;
- a spot is made of the females and bulls inside the rookery polygons, not of the polygons themselves;
- the spots are grown by 100 %.

How it is built:
1. `tools/nfs_harem_export.py` runs in Metashape and opens the projects read-only. For each survey it writes the
   orthomosaic at 5 cm/px, the Rookery, Predict and Exclude polygons, and the observer's points. For each survey
   with Rookery polygons it also writes the plugin's adult count, split with Rookery as the rookery.
2. `tools/nfs_harem_build.py` builds the spots and the tiles:
   - the adults that the plugin calls female or bull and whose centre lies in a Rookery polygon;
   - their outlines joined by a 1 m closing, holes filled;
   - at least 2 animals and 1 female in a spot;
   - every spot grown outwards to twice its area;
   - tiles of 1024 px = 102 m; validation is every third survey by date.

The Rookery polygons are drawn loosely: the bodies alone cover about 30 % of them. The grown spots cover 46–95 %
of them.

Surveys: 21 of `H:\NFS_DB\2026_138_OPP`, 20 June – 25 July (14 training, 7 validation). Left out:
- 4 August: after the harem period;
- 17 July: one Rookery polygon;
- 27 July: the northern half only.

The set has 649 / 86 tiles and 4806 / 646 spot outlines. The labels cannot come from the pup model: on 20 June
only 16 % of its pups were inside the Rookery polygons, most of the others probably sea lion pups.

**Training.** `train_nfs_harem_gpu.r` and `run_nfs_harem.sh` in WSL:
- input 1024 px, 150 epochs, batch 8, scale ±0.3, `alt_p` 0.1;
- 40 minutes on the RTX 5080 Laptop;
- validation mask mAP50 0.50 and mAP50-95 0.27.

For spots this score is strict: one spot found as two pieces counts as an error. The check below measures area
instead.

**Check on whole orthomosaics:** `tools/nfs_harem_check.py`.
- Window: the model must be exported with a 1024 px window, the same as the training tiles. Before exporting
  again, keep a copy of `runs/nfs_harem_gpu/weights/best.onnx`: the export overwrites it. Then run
  `train_seals.py` with the arguments of `train_nfs_harem_gpu.r` and `--infer-imgsz 1024 --export-only`. With a
  2048 px window, spots larger than a training tile were lost along the window edges.
- Confidence threshold 0.05, not 0.3. Large July spots get low confidence: at 0.3 the model found only 40–60 % of
  their area. 0.05 was chosen on the training surveys.

Scores against the labels:

| Surveys | IoU | Precision | Recall | Lowest IoU |
| --- | --- | --- | --- | --- |
| Training, 14 | 0.86 | 0.90 | 0.95 | 0.74 |
| Validation, 7 (June / July) | 0.80 (0.78 / 0.83) | 0.86 | 0.93 | 0.72 |

The observer's points, mostly on training surveys:

| Category | Inside the predicted spots | Within 1 m |
| --- | --- | --- |
| F, 2897 points | 97 % | 98 % |
| TF | 83 % | 86 % |
| TN | 13 % | 17 % |
| AN | 2 % | 3 % |
| Bch | 1 % | 2 % |
| P, the whole-rookery pup count of 24 July (not in the set), 31 616 points | 65 % | 78 % |

On the 10 surveys before August with no Rookery polygons, the spots lie along the same shores as on the
labelled ones. On 17 and 27 July the model also outlines the harems that the operator left without a polygon.
Many small false spots remain: about 0.1–0.2 of the predicted area on the June surveys.

## Checking without Metashape

```
"C:\Program Files\Agisoft\Metashape Pro\python\python.exe" tools\predict.py tile.jpg --tile --labels
"C:\Program Files\Agisoft\Metashape Pro\python\python.exe" tools\predict.py ortho_crop.tif --res-mm 10 --device cuda
"C:\Program Files\Agisoft\Metashape Pro\python\python.exe" tools\selfcheck.py
```

`selfcheck.py` is what `install_metashape.bat check` runs: the onnxruntime build and its devices, every model on
the GPU and the CPU, the group rules and the plugin loader of this Windows user.

`predict.py` puts a dot at the centre of every animal (red — sea lion, orange — its pup, blue — fur seal,
cyan — fur seal pup) into `<name>_auc.jpg` and writes `auc_detections.csv`. With `--labels` it compares the
count with the YOLO annotation (`<name>.txt` next to the image).

## Layout

| Path | What it is |
| --- | --- |
| `auc_core/` | counting without Metashape: ONNX models (CPU/CUDA/DirectML/OpenVINO), windows, blocks, duplicates, age groups (`pipeline.py`); the GPUs of this computer by name (`devices.py`); fur seal harem spots (`harems.py`); check against the manual count (`manual_check.py`); random hexagons (`hexagons.py`) |
| `auc_metashape/` | the plugin: dialog and run (`plugin.py`), hexagons and count layers (`hexagons_tool.py`), orthomosaic reading (`ortho.py`), loader |
| `models/` | models `.onnx` + `.json` (`nfs_harem_seg`: the fur seal harem spots); the group rules fitted on the observer's counts: `ssl_groups_morph.json`, `nfs_groups_morph.json` |
| `tools/` | `install.py` — the installer that `install_metashape.bat` runs, `selfcheck.py` — installation check, `predict.py` — counting on an image, `eval_groups.py` — mask mAP50 of each fur seal group; `nfs_harem_export.py`, `nfs_harem_build.py`, `nfs_harem_check.py` — the fur seal harem spot set and its check |
| `install_metashape.bat` | finds Metashape's Python and runs `tools/install.py`: the libraries and the plugin |

## How it works

Every model is a YOLO26n-seg with an end-to-end head, so no NMS is needed inside a window. The model scale is
`tile_gsd × 1024 / train_imgsz`. The orthomosaic is read in blocks at the finest of the needed scales and
shrunk to each model's scale. Windows overlap by more than the largest animal. Animals cut by a window edge are
taken from the neighbouring window; matches between windows are merged by box IoU. Within one class a box that
lies mostly inside a more confident one (a part of an animal, or one box over two animals) is dropped
(`nest_iom` 0.8), which halved the false points on the fur seal tiles (25 → 13) with one true animal lost.
An animal is counted in the block whose core contains its centre; near block seams duplicates are checked again.
