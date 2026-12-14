# Night build — xe-serve v0.15.0 line (latest upstream: v0.15.0-rc.3), CPU-only

Built 2026-12-14 ~16:25–16:27 UTC. No systemd action, no GPU run, no :8090
request, no change to `/srv/xe/xe-serve` or `/srv/xe/xe-serve-rc2`.

## Verdict

**Built and gate-clean, but not a true `v0.15.0` release build: upstream has not
published one.** As of 2026-12-14T16:2x UTC, origin contains only
`v0.15.0-rc.1`, `v0.15.0-rc.2` and `v0.15.0-rc.3`. There is no `v0.15.0` tag,
branch, GitHub release, or `xe-serve-kernels-v0.15.0.tar.gz` (both the release
API and the asset URL return 404). `main` is `47007b7` = tag `v0.15.0-rc.3`, and
this checkout's `install.sh` / `src/version.hpp` both still pin rc.3. The
v0.15.0 upgrade guide itself says stable `v0.15.0` lands "once promoted to
`main`" and describes rc.3 as the pre-release soak. So the requested "RELEASE,
not rc.2" content is the rc.3 commit; the binary reports `0.15.0-rc.3`.

Built that commit side-by-side and verified it. Everything except the version
label matches the task's target: commit `47007b7`, kernel-pack SHA
`376343817cc6…`, 87 files.

## Worktree

| Item | Value |
|---|---|
| Remote | `https://github.com/SergiioB/xe-serve.git` |
| Clone | `git clone --depth 50 --no-single-branch` → `/srv/xe/xe-serve-v150` |
| Checkout | detached at tag `v0.15.0-rc.3` |
| Commit | `47007b72b91c733396b1c7d048764cd37b3bac56` (`perf: optimize serving hot paths, multi-engine XMX kernels, and repo positioning`) |
| Tag time | GitHub release published 2026-12-14T10:14:11Z, prerelease=true |
| Worktree state | `git status --short` empty; only gitignored `kernels/*.bin|*.spv` and `build/` added |

## Kernel pack

Documented procedure (`install.sh:263-265`)
`https://github.com/SergiioB/xe-serve/releases/download/<pack-ver>/xe-serve-kernels-<pack-ver>.tar.gz`.
For this commit `<pack-ver>` = `v0.15.0-rc.3` (pinned `KERNEL_PACK_VERSION` and
`KERNELS_SHA256` in `install.sh:11-12`).

| Item | Value |
|---|---|
| Downloaded from | `https://github.com/SergiioB/xe-serve/releases/download/v0.15.0-rc.3/xe-serve-kernels-v0.15.0-rc.3.tar.gz` |
| Local copy | `/srv/xe/kernel-packs/xe-serve-kernels-v0.15.0-rc.3.tar.gz` |
| Tarball SHA-256 | `376343817cc64f464aaf87c8ddb76200634bf5a8de93fb1bf34ebeded27b8797` — **matches the required pin exactly** |
| Contents | **87 files** = 29 required modules × (`.spv` + `_bmg_g21.bin` + `_bmg_g31.bin`); flat layout, no directory prefix |
| Required-stem coverage | `comm -23` of `KERNEL_STEMS` vs installed stems = empty |
| Optional `qwen3_verify_shared_kv` | not present in the pack (optional, not built) |
| Installed to | `xe-serve-v150/kernels/` (58 `.bin` + 29 `.spv`, gitignored) |
| Post-layout file count | 87 |
| Per-file manifest hash (sha256 of sorted sha256sums) | `b7c3de80532a3486a4b40332187a57cdce65758e449a7f22d58d3d21b8fc8f70` |
| Post-layout tarball re-hash | `376343817cc6…` still matches |

Download and unpack used `curl -fL` + `tar -xzf`, the same method as the rc.2 build.

## Build

| Item | Value |
|---|---|
| Command | `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j16` |
| Compiler | GNU C++ 16.2.1, CMake 4.4.4 |
| Flags | identical to live/rc2 recipe: `-O3 -Wall -Wextra`, `-DNDEBUG`, no LTO, no `-march` |
| Result | `[100%] Built target xe-serve`, exit 0, **102 s** wall |
| Log | `/srv/xe/logs/night/build-v150.log` |
| Binary | `/srv/xe/xe-serve-v150/build/xe-serve`, 8,015,800 B |

No build-system fixes were needed.

## Verification

### Version / help

```
$ ./build/xe-serve --version
xe-serve 0.15.0-rc.3 (commit 47007b72b91c, kernel-pack v0.15.0-rc.3/sha256 37634381,
pack-schema 1, api v1, features: dflash,mtp,vision,loop,tp,lora,responses-beta)
```

- No `serve` subcommand needed, as required.
- Commit and pack SHA in the banner are the verified values.
- Help prints normally (leading `xe-serve 0.15.0-rc.3 — Native Intel Xe2 …`); extended
  `--help` output is present and ends with the model-support list.
- Linked against `libze_loader.so.1` (`/usr/lib/libze_loader.so.1`).

### Static audit (AGENTS.md requirement)

`python3 tests/audit_static.py` in the worktree → **exit 0, `ALL STATIC STABILITY GATES PASSED!`**
(15 `[PASS]`, 1 `[WARN]`, 0 `[FAIL]`). Log: `/srv/xe/logs/night/audit-v150.log`.

Highlights:
- OpenCL preprocessed macro / ABI gates pass (1003 launches, 779 kernels, 0 mismatches).
- `_decode128` spill-coverage gate passes.
- C++ `-Wall -Wextra -Wuninitialized` clean.
- Docker/kernel-count/version-parity gate passes **for `0.15.0-rc.3`** (87 files).
- Release claim + SHA parity gate passes against `376343817cc6…`.
- Only warning: pre-existing `test_prefill_track2_cpu` known-failing exclusion.

## Deviations / blockers

1. **No upstream `v0.15.0` release exists.** `git ls-remote --tags` shows only rc.1/rc.2/rc.3;
   `GET /repos/SergiioB/xe-serve/releases/tags/v0.15.0` → 404;
   `…/releases/download/v0.15.0/xe-serve-kernels-v0.15.0.tar.gz` → 404. `main` == `v0.15.0-rc.3`.
2. Because of (1), the binary reports `0.15.0-rc.3`, not `0.15.0`. Re-labeling it would
   require editing `src/version.hpp` / `install.sh` and would break the audit's version-parity
   gate, so no source was modified.
3. The required kernel-pack SHA (`376343817cc6…`) is the rc.3 asset with filename
   `xe-serve-kernels-v0.15.0-rc.3.tar.gz`; no differently named `v0.15.0` asset exists.
4. No GPU run, no systemd, no port binds, no service restarts, per budget.

## Next step for the orchestrator

When upstream publishes the stable tag/release, re-run:

```bash
cd /srv/xe
git -C xe-serve-v150 fetch --tags origin
git -C xe-serve-v150 checkout --detach v0.15.0
# install.sh will then pin KERNEL_PACK_VERSION=v0.15.0; download+verify its SHA, unpack to kernels/
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j16
python3 tests/audit_static.py
```

The current rc.3 build at `xe-serve-v150/build/xe-serve` is usable for CPU-only
inspection now; it loads the verified rc.3 pack when run with the worktree root as cwd.
