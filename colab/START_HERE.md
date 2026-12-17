# EdgeLLM: what to do (start here)

You have: this zip (the code) and the SSD with the data (`edgellm` and `edgellm_smoke` folders).
You need: ~210 GB free in your Google Drive, and Colab compute units (~2 for the test, ~250–400 for the full run).

## Part 1: on your computer (Windows, PowerShell)

**1. Unzip** `edgellm_code.zip` (it is on the SSD) into a folder, e.g. `C:\edgellm_code`, and open PowerShell there:
```
cd C:\edgellm_code
```

**2. Install rclone** (then close and reopen PowerShell, and `cd C:\edgellm_code` again):
```
winget install Rclone.Rclone
```

**3. Connect rclone to your Google Drive** (once):
```
rclone config
```
Answer: `n` → `gdrive` → `drive` → Enter → Enter → `1` → Enter → `n` → `y` (sign in to Google in the browser and click Allow) → `n` → `y` → `q`

Check: `rclone about gdrive:` should show your Drive's size.

**4. Plug in the SSD** (straight into the computer, no hub). You don't need to know its drive letter:
the commands below find the SSD folders by themselves and print where they found them.

**5. Upload the code and the small test data** (a few minutes):
```
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 zip
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 smoke
```
The `zip` line only finds a zip at the top of a drive (e.g. `E:\edgellm_code.zip`). Make sure that copy is the newest one,
or give the path yourself: `... upload_to_drive.ps1 zip -Zip C:\Work\edgellm\edgellm_code.zip`.
Now you can already do the **smoke test** (Part 2, steps 7–9) while step 6 below runs.

**6. Upload the data** (185 GB: hours, depends on your upload speed; ~8 h at 50 Mbit/s):
```
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 data
```
If it stops for any reason (SSD unplugged, internet), **run the same line again**: finished files are skipped.
Don't move the SSD while this runs.

On Mac/Linux, use these instead (replace `/Volumes/SSD` with where the SSD is mounted):
```
rclone copy /Volumes/SSD/edgellm_code.zip gdrive:edgellm
rclone copy /Volumes/SSD/edgellm_smoke gdrive:edgellm/smoke --progress
rclone copy /Volumes/SSD/edgellm gdrive:edgellm/data --progress --transfers 2 --retries 20 \
  --filter "+ /build/train/**.bin" --filter "+ /build/heldout/*.bin" --filter "+ /tokenizer/**" \
  --filter "+ /manifest.json" --filter "- **"
```

## Part 2: in Colab

**7.** Open https://colab.research.google.com → *File → Upload notebook* → `colab\EdgeLLM_Colab_TPU.ipynb` (from the unzipped folder).

**8.** *Runtime → Change runtime type → **TPU v6e-1*** → Save.

**9. Smoke test (once, ~30–40 min):** run the cells in order: **Settings, 1a, 1b, 1c, 1d, 2a, 2b, 2c**.
(1b asks for Drive access: allow it.) Share the output of **2c** with the project owner.
If a cell shows "Resource exhausted": in Settings set `MICRO_TOKENS` to 16384, change `SMOKE_RUN_NAME` (e.g. `smoke-2`), and run Settings, 2a, 2b, 2c again.

**10. Full training** (after step 6 has finished): run **Settings, 1a, 1b, 1c, 1d, 3a**.
Leave the settings as they are. Keep the browser tab open.
Each session runs up to ~23 h, then stops by itself after saving to Drive. Then run cell **4**.

**11. Next session:** exactly the same as step 10. It continues where it stopped. Repeat until 3a says *training finished*
(about 3–5 sessions). The trained model is in Drive: `edgellm/runs/main/final_ema.pt` (and `final_model.pt`).

**To stop early:** press the stop button on cell 3a **once** and wait for "final sync to Drive", then run cell 4.
Next time, step 10 continues from there.

More detail and troubleshooting: `colab\README.md`.
