# Reproduction guide

Start at the repository root. Use a clean virtual environment and Python 3.10 or newer. The original environment is recorded in [env.json](imagenet/6.3/evaluation/runs/env.json). Commands use the active environment's Python executable.

## 1. Check the published results without a GPU

~~~sh
python -m pip install -r requirements.txt
python verify.py
python build.py
~~~

The verifier checks file digests, matches all 60,000 image records and the original baseline outputs, recomputes the two baseline tables, rescans the development and held-out results for 19 variants, and compares the direct and accelerated prediction logs. It writes rescored files to a temporary directory. The builder generates a standalone English HTML report. Open index.html locally to read it. Neither command needs the original photos, a GitHub token or a neural model.

## 2. Recover the full intermediate scores and replay the fusion

The [scores-v1 release](https://github.com/shentonyan/heuristic-learning-imagenet/releases/tag/scores-v1) holds 56 original NumPy files in 75 gzip-compressed parts. Their payload is 4,992,261,168 bytes uncompressed and 3,262,419,998 bytes compressed. Each part holds a segment of the concatenated files, so a single part is generally not a complete array. Allow about 10 GB of free space. Sign in to GitHub CLI with a repository reader account.

~~~sh
python restore_scores.py
python replay.py
~~~

The downloader stores parts in `runtime/parts` and arrays in `imagenet/extension/evaluation`. Use `--parts PATH` for a different cache or `--dest PATH` for a different array directory. For the latter, run `python replay.py PATH`.

To resume after an interruption, run the same restore command again. It checks existing arrays against [the archive manifest](results/score-archive.json) and fetches only the parts that overlap missing files. It verifies the SHA-256 of every part it uses and every array. A mismatched array stops the restore before any downloads. Inspect it and move it aside before retrying.

With `--offline`, only the required parts must be present. If all 56 arrays are intact, `python restore_scores.py --offline` verifies them without a part cache or GitHub CLI. To test the restore logic on a small synthetic archive, run `python -m unittest test_restore_scores`.

The CPU replay links the restored arrays into a temporary directory on the same filesystem. It uses the raw auxiliary responses, the packed 6.3 view components, both frequency vectors, development selection code and archived comparator ranks. It rebuilds and checks all 19 variants for every image. It does not run inference again. Linear algebra and floating-point rounding may vary between systems. Full-precision decisions are recorded in the per-image tables.

## 3. Classify a new photo

The GPU path requires Git, Git LFS, NumPy, Pillow, PyTorch with CUDA support and Triton. The tested system used an RTX 5070, Python 3.10.21, PyTorch 2.9.1+cu128, TorchVision 0.24.1+cu128, NumPy 2.2.6, Pillow 12.1.1 and triton-windows 3.5.1.post24. Choose wheels suitable for your GPU and platform. The GPU must support FP16 matrix inputs with FP32 output. The first compilation may take several minutes.

~~~sh
python imagenet/run.py prepare_hl
python imagenet/run.py classify photo.jpg
python imagenet/run.py classify --dense photo.jpg
~~~

The first invocation obtains the pinned upstream code and its required statistical parameters under runtime. The default classifier uses the fixed rank rule. The dense option uses the continuous alternative. Either prints the five selected class IDs and English labels. Neither requires the evaluation images. The original model weights remain external to this repository.

For the tested Windows Triton distribution, the following process-local PowerShell settings can help if the C compiler is unavailable.

~~~powershell
$triton = python -c "from importlib.util import find_spec; print(next(iter(find_spec('triton').submodule_search_locations)))"
$env:CC = Join-Path $triton 'runtime\tcc\tcc.exe'
$env:CUDA_PATH = Join-Path $triton 'backends\nvidia'
$env:CUDA_HOME = $env:CUDA_PATH
$env:PATH = "$env:CUDA_PATH\bin;" + $env:PATH
~~~

## 4. Recreate the initial baseline run from pixels

Use a fresh checkout with an empty runtime directory. Obtain the [ImageNet 2012 validation tar](https://www.image-net.org/challenges/LSVRC/2012/) and [ImageNetV2 Matched Frequency tarball](https://huggingface.co/datasets/vaishaal/ImageNetV2/blob/main/imagenetv2-matched-frequency.tar.gz) through authorized access. Archive hashes, devkit and checkpoint fingerprints are listed in [inputs.json](results/inputs.json). The validation tar MD5 is 29b22e2961454d5413ddabcf34fc5622. Checkpoints and the pinned TensorFlow label file are fetched by the preparation script. The original study used [this validation source](https://huggingface.co/datasets/satabios/imagenet_val/tree/main) and [this devkit source](https://huggingface.co/datasets/Salmonnn/ImageNet-1K-web/tree/main). No ImageNet JPEGs are in this repository.

~~~sh
python imagenet/6.3/preparation/prepare_repeat.py --val ILSVRC2012_img_val.tar --v2 imagenetv2-matched-frequency.tar.gz --dest runtime
python imagenet/6.3/preparation/manifest_audit.py --root runtime
python imagenet/6.3/preparation/check_images.py runtime
python imagenet/6.3/preparation/labels/recount.py runtime/bnn runtime/labels/tf-val.txt
python imagenet/6.3/model/run_images.py --root runtime
python imagenet/6.3/model/single.py --root runtime
python imagenet/6.3/evaluation/score.py --root runtime --output runtime/summary.json
~~~

The last three commands include the two neural comparators. The extension itself uses no neural inference. The driver skips already recorded rows to resume the same configuration. Do not reuse the same output directory after changing weights or preprocessing. For the optional official devkit comparison, install SciPy and run the following command.

~~~sh
python imagenet/6.3/preparation/labels/check_devkit.py ILSVRC2012_devkit_t12.tar.gz runtime/labels/tf-val.txt
~~~

The original non-ImageNet checks used the upstream verify.py and four-cv-tasks/verify.py with the relevant upstream LFS files. See the [captured logs](results/upstream-checks/). Preserve LF in the upstream checkout to match source hashes.

## 5. Repeat the extensions from pixels

Use a clean checkout for new runs, or set HL_CACHE to a new directory before starting. Use the same HL_CACHE for all stages. HL_ROOT optionally points to the directory containing bnn, v2 and val.tar. The default is runtime. The fixed pairing records, reference outputs and label mapping come from imagenet/6.3/evaluation. The fresh baseline run from step 4 can therefore be compared separately and is optional.

~~~sh
python imagenet/run.py prepare_hl --val ILSVRC2012_img_val.tar --v2 imagenetv2-matched-frequency.tar.gz
python imagenet/run.py extract --split dev --views base sal72 center86 square sal55 full --modes float int8 unclip up down powl powr --batch 6
python imagenet/run.py heads dev base-float base-int8 base-unclip base-up base-down base-powl base-powr sal72-float center86-float square-float sal55-float full-float
python imagenet/run.py evaldev
python imagenet/run.py choose
python imagenet/run.py check_batch
python imagenet/run.py rerank
python imagenet/run.py devselect
python imagenet/run.py validate62
python imagenet/run.py refresh62 dev test valid
python imagenet/run.py dense
python imagenet/run.py extract --split test valid --views base sal72 full --batch 4 --graph
python imagenet/run.py heads test base-float sal72-float full-float
python imagenet/run.py heads valid base-float sal72-float full-float
python imagenet/run.py evaluate_hl
python imagenet/run.py rescore
python imagenet/run.py audit_image
python imagenet/run.py audit_image --check
python imagenet/run.py audit_image --dense
python imagenet/run.py audit_image --dense --check
python imagenet/run.py discriminant
~~~

The final discriminant study was exploratory and used only development data after the V2 holdout was examined. The main rule is frozen in [plan.json](imagenet/extension/training/plan.json). The 6.2 replay moves PIL preparation outside graph capture, hoists a constant and exposes the pre-ranking scores in memory. It checks the pinned source before modifying the in-memory function. The upstream file on disk stays unchanged.

## Archive boundaries

[The package inventory](results/package-provenance.json) records the byte digests for original experiment scripts, numerical artifacts and records from the two earlier bundles. Path-dependent originals are available for provenance in [original-scripts](results/original-scripts/). Use the organized entry points above to run the study. English reports and the HTML builder replace the earlier localized presentation, screenshots and packaging utilities. The root checksums cover the organized files. The release manifest covers all large score arrays. Downloaded datasets, upstream working copies, third-party weights, Python packages, temporary compilation output and duplicate hard links are represented by their sources or installation steps.


## Archive verification records

The [ImageNetV2 manifest](imagenet/6.3/preparation/v2/manifest.csv) includes per-image dimensions, encoding, size and SHA-256. The optional check_data.py utility needs Python 3.11 or later and Pillow. Run it in a scratch folder containing the original Matched Frequency tarball to recreate the manifest and summary. It extracts the dataset and writes files in that folder.

The [transfer log](results/transfer.log), [download log](results/retrieve.log), [array reconstruction log](results/reconstruction.log) and [replay log](results/replay.log) record the independent round trip of the scores-v1 release. The main branch includes these post-release checks. The score files and evaluation code are unchanged from the tagged release.
