# EdgeLLM on a Colab TPU v6e-1

**Quick step-by-step: `START_HERE.md` (top of the zip).** This file has the details.

Everything for the Colab run lives in this `colab/` folder. The rest of the repo is used unchanged: `tools/train.py`, `src/`.

| File | Where it runs | What it does |
|---|---|---|
| `EdgeLLM_Colab_TPU.ipynb` | Colab | The notebook: setup, smoke test, full training, report |
| `colab_train.py` | Colab | Wraps `tools/train.py`: copies data and checkpoints between Drive and the VM, resumes across sessions |
| `tpu_check.py` | Colab | Checks that PyTorch/XLA sees the TPU, with a matmul speed test |
| `requirements-colab.txt` | Colab | `torch==2.9.0` + `torch_xla[tpu]==2.9.0` |
| `manifest.py` | laptop (`make`), anywhere (`verify`) | Size + sha256 of every data file, so Colab can check its copies |
| `make_smoke_subset.py` | laptop | Small data subset (~0.6 GB with held-out) for the ~30 min smoke test |
| `upload_to_drive.ps1` | laptop | rclone upload of code, smoke subset and data |
| `test_colab_train.py` | laptop / Colab | Tests the wrapper; `--real` also runs the real `train.py` on CPU |

**Who does what:** **Part A** runs on the computer that has the data SSD. It uploads into the Google Drive of the **training account**. **Part B** runs the notebook in Colab with that same Google account.

---

## Part A: upload (the computer with the data SSD, PowerShell, in the repo folder with the venv active)

### A1. Drive space
About **210 GB** is needed in that Drive: 185 GB of data, 0.6 GB smoke subset, and ~20 GB of checkpoints (~1.3 GB each: the newest 2, plus one every 20,000 steps).
That means a 2 TB Google One plan. Upload with the **training account**, as in A2. Files uploaded by a different account into a shared folder count against the uploader's storage, not the owner's.

### A2. rclone, signed in to the training account's Drive (once)
```powershell
winget install Rclone.Rclone        # then open a new terminal
rclone config
#   n (new remote) -> name: gdrive -> storage: drive
#   client_id / client_secret: leave empty (or your own Google API client: faster, fewer rate limits)
#   scope: 1 (full access) -> service_account_file: empty -> advanced config: n
#   auto config: y  -> a browser opens: sign in with the training Google account
#   shared drive: n -> y (keep)
rclone about gdrive:                # shows that Drive's size and free space
```
If the account owner can't sign in on this computer, they can run `rclone authorize "drive"` on their own computer and send the token.
That token gives full access to that Drive, so treat it like a password.

### A3. Code (again after every code change)
Upload `edgellm_code.zip` **as it is** (don't unzip it) to `MyDrive/edgellm/edgellm_code.zip`. Notebook cell 1c unzips it on the VM.
It contains `src/`, `tools/` and `colab/`.
With rclone: `.\colab\upload_to_drive.ps1 zip -Zip .\edgellm_code.zip` (without `-Zip`, the script only looks for the zip at the top of each drive, e.g. `E:\edgellm_code.zip`, which may be an older copy).
To upload the unzipped code folders instead: `.\colab\upload_to_drive.ps1 code` (the notebook uses the `code/` folder when there is no zip).

The data below must be on Drive as normal **folders and files**, not as a zip: training reads the files directly.
```
MyDrive/edgellm/
  edgellm_code.zip
  smoke/manifest.json, smoke/build/..., smoke/tokenizer/...        (from F:\edgellm_smoke)
  data/manifest.json,  data/build/train/s1|s2|s3/*.bin, data/build/heldout/*.bin, data/tokenizer/...   (from F:\edgellm)
```
For `data/`, upload only `build\train\**\*.bin`, `build\heldout\*.bin`, `tokenizer\` and `manifest.json`, not `download_tmp` or the other folders.
rclone (below) does this filtering automatically and resumes cleanly. A browser upload also works for the small `smoke` folder.

### A4. Smoke subset (can be done now, while the builds run)
```powershell
python colab\make_smoke_subset.py --dst F:\edgellm_smoke
.\colab\upload_to_drive.ps1 smoke
```
This only needs the first ~0.2 GB of every source file, including dclm and finepdfs_edu, plus the held-out files.
If a source isn't far enough along yet, the script lists it; run it again later.

### A5. Data
While dclm and finepdfs_edu are still building, upload the finished sources:
```powershell
.\colab\upload_to_drive.ps1 data -Skip dclm,finepdfs_edu
```
After **all** builds are done, and `tools\check_build.py` and `tools\scan_zeros.py --full` are clean
(if you stop the dclm build early instead, run `python tools\scan_zeros.py --tail-gb 2 --unfinished` first; the notebook's `S1_STEPS = "max"` then shortens stage 1 to fit):
```powershell
python colab\manifest.py make --root F:\edgellm      # reads all 185 GB once; re-run after an SSD disconnect, it keeps finished hashes
.\colab\upload_to_drive.ps1 data                      # the rest + manifest.json
.\colab\upload_to_drive.ps1 check                     # optional: MD5 compare laptop vs Drive (reads everything again)
```
Notes:
* Every command can be run again at any time. Files already on Drive are skipped, and every upload is MD5-checked by rclone.
  After an SSD disconnect, follow the usual routine and run the same command again.
* The biggest single file is `build\train\s1\dclm.bin`, about 56 GB. Each file has to finish in one go; if it's interrupted, that file starts over.
  At 50 Mbit/s upload, the whole 185 GB takes about 8 h, and dclm alone about 2.5 h. At 20 Mbit/s, it's about 23 h.
* Don't change any data file after the full run has started. `train.py` refuses to resume if file sizes change (`--allow-data-change` overrides this).
* Before sending, you can run `python colab\test_colab_train.py --real` on the laptop (CPU, a few minutes). It tests the wrapper with the real `train.py`.

When A3, A4 and A5 are done, the training account's Drive has `MyDrive/edgellm/{edgellm_code.zip, smoke, data}`.

---

## Part B: training (in Colab)

1. Open the notebook: in Colab, *File → Upload notebook* → `colab/EdgeLLM_Colab_TPU.ipynb` (it's inside the zip).
2. Choose *Runtime → Change runtime type → **TPU v6e-1***. It uses ~4.1 compute units per hour. The account needs ~2 units for the smoke test and ~250–450 for the full run. The smoke test gives the real number.
3. Run the **Settings** cell, then **1a–1d** (every session). 1e is optional: CPU tests of the code, about 5 min.
4. **Smoke test (once):** run 2a, 2b and 2c, then share the output of 2c with the project owner. Check the following:
   * no "Resource exhausted" (out of HBM) errors,
   * 2b prints `restored step 100 (sha256 ok)` and runs through s1 → s2 → s3,
   * tokens/s for each stage and the full-run estimate (hours and compute units).

   To compare settings, change `MICRO_TOKENS` / `CHECKPOINTING` and `SMOKE_RUN_NAME`, then run 2a, 2b and 2c again. The fastest combination that doesn't run out of memory wins.
5. **Full training:** in every session, run Settings, 1a–1d, then **3a**. The first session starts the run; later sessions continue it.
   `S1_STEPS = "max"` (the default) makes stage 1 as long as the uploaded s1 files allow. If dclm was stopped early, the run gets a shorter s1 with the same 40% mix and the same final 10B-token LR decay; with complete data, `max` is the full 134,144 steps.
   3a prints the length it chose. The first session saves the plan to `runs/main/plan.json`, and later sessions refuse to run with a different plan.
   Keep the browser tab open; Colab disconnects runtimes that look abandoned.
   After 3a finishes, run **4** (flush Drive) before you disconnect.
6. **Stopping:** interrupt 3a **once**, or create a file named `STOP` in `MyDrive/edgellm/runs/main/`.
   `train.py` saves a checkpoint at the end of the current step, and it goes to Drive. If you interrupt a second time, it stops immediately and loses the steps since the last checkpoint.
   At the next start, the wrapper removes the `STOP` file by itself.
7. **Result:** `MyDrive/edgellm/runs/main/final_model.pt` and `final_ema.pt` (EMA weights, usually the better ones), plus the `log.jsonl` and checkpoints every 20,000 steps.

### What happens in a session (3a)
1. The newest checkpoint on Drive whose sha256 matches is copied to the VM. A damaged one is skipped, and the one before it is used.
2. The current stage's data is copied from Drive, and every file's sha256 is checked against `manifest.json` during the copy.
   s1 is ~141 GB, s2 and s3 ~30 GB each, plus 0.4 GB held-out. The data goes on the VM disk, or the RAM disk `/dev/shm` if the disk is too small.
   Every other stage gets a same-size empty placeholder, so `train.py` sees the same data fingerprint in every session; it never trains on those.
3. `train.py` runs to the end of that stage. Then the wrapper swaps in the next stage's data and continues.
4. Every minute, new checkpoints and the log go to Drive. Each checkpoint is written under a temporary name, renamed, and then gets a `.json` with its sha256.
   Drive keeps the newest 2, plus every multiple of 20,000 steps.
5. About `SESSION_HOURS` after the VM started, the wrapper stops cleanly: checkpoint, then copy to Drive. A stage that can't start with at least 30 min left isn't started.

If a session dies without a clean stop (crash, disconnect), the next session resumes from the newest checkpoint on Drive.
That loses at most `CKPT_EVERY` steps (500 by default). The log can then show a few step numbers twice; the report keeps the last one.

### Troubleshooting
| Message | Fix |
|---|---|
| `Resource exhausted` / out of memory | Lower `MICRO_TOKENS`, or set `CHECKPOINTING = 1` |
| `the data in manifest.json is too short for this plan` | A source file is shorter than the plan needs. Set `S1_STEPS = "max"`; if s2/s3 are short, that data is incomplete |
| `The plan must stay the same for the whole run` | S1_STEPS or the data changed after the run started. Use the old setting, or a new `RUN_NAME` to start over |
| `... after '--' would go to train.py only` | Stage lengths, `--max-steps` and `--decay-steps` must not go in EXTRA_ARGS; use S1_STEPS |
| `manifest.json has no entry for ...` | The full manifest isn't uploaded yet (A5) |
| `the copy on Drive does not match manifest.json` | Run `.\colab\upload_to_drive.ps1 data` again (and `check`) |
| `not enough space in ...` | Pass `--local-data /dev/shm/edgellm_data` to `colab_train.py` (before `--`) |
| `the data files changed since this run started` | A data file was changed or re-uploaded. Restore the original, or (only if you know why) add `--allow-data-change` to EXTRA_ARGS |
| `Drive sync problem (will retry)` | Usually Drive is full or briefly unreachable; training continues. Free space if it repeats |
| `torch_xla` won't install, or the TPU isn't found | Check the runtime type. PyTorch/XLA 2.9 is the last release (Google's TorchTPU replaces it). If Colab's TPU image stops supporting it, `train.py` needs a TorchTPU device path (ask the project owner) |
