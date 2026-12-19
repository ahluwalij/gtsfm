# GTSfM Dask performance bottleneck analysis

This report profiles end-to-end GTSfM runs under Dask and ranks the measured bottlenecks by wall-clock time.

## Summary

- The two-view front end (correspondence generation plus two-view estimation) is the largest stage with one worker:
  70.3515 s, 49.71 percent of the 141.5215 s run. It parallelizes well: 38.7153 s with 2 workers and 23.2570 s with 4 workers.
- The back end (rotation averaging, translation averaging, data association and triangulation, bundle adjustment,
  post-merge retriangulation and result alignment) does not get faster with more workers: 61.5920 s, 63.1924 s and
  60.8315 s for 1, 2 and 4 workers. With 4 workers it is 63.55 percent of the run.
- Going from 1 to 4 workers cuts total wall time from 141.5215 s to 95.7263 s (1.478x), while the front end alone
  speeds up 3.025x. Past 2 workers the serial back end sets the floor.
- Dask data movement is small on this scene: 0.0 s of recorded transfer with 1 worker, 13.4631 s summed over workers
  with 2 workers, and 1.1182 s with 4 workers. Recorded deserialization time was 0.0 s in all three runs.
- Fixed overhead outside SceneOptimizer.run (imports, Dask cluster spinup, cache-root plugin registration and
  shutdown) is 8.7068 s, 9.4881 s and 10.6489 s for 1, 2 and 4 workers.
- The default NetVLAD global descriptor makes the worker exceed its memory budget on small machines, and the Dask
  nanny then restarts the worker and the run fails.

## Setup

| Item | Value |
| --- | --- |
| Machine | MacBook with Apple M1, 8 CPU cores, 17.18 GB RAM, macOS 26.7.2 arm64, CPU only (CUDA_VISIBLE_DEVICES="") |
| Commit | eec1147c8f96bbf0cb9e8d48689a52bd53f31b5a |
| Dataset | tests/data/set1_lund_door (12 images) |
| Config | sift_front_end.yaml, --loader olsson, --max_resolution 760, exhaustive retrieval without a global descriptor |
| Dask | --threads_per_worker 1, --worker_memory_limit 6GB, --num_workers 1, 2 and 4 |
| Versions | Python 3.12.16, torch 2.7.1, dask 2025.9.1, distributed 2025.9.1, gtsam 4.3.0, numpy 2.2.6, OpenCV 4.12.0 |
| Thread limits | TORCHINDUCTOR_COMPILE_THREADS=1, OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=2, OPENCV_FOR_THREADS_NUM=2 |
| Cache | Cold, isolated cache directory per run (--cache-root) |

Each run used one scripts/profile_dask_run.py invocation, for example:

    python scripts/profile_dask_run.py --profile-out RUN --cache-root RUN/cache --save-raw-task-stream -- \
      --config_name sift_front_end.yaml --loader olsson --dataset_dir tests/data/set1_lund_door \
      --max_resolution 760 --num_workers 1 --threads_per_worker 1 --worker_memory_limit 6GB --dashboard_port :0 \
      --output_root RUN/out \
      image_pairs_generator.global_descriptor=null '~image_pairs_generator.retriever' \
      +image_pairs_generator.retriever._target_=gtsfm.retriever.ExhaustiveRetriever

The harness wraps GtsfmRunner without changing GTSfM code. It times imports, Dask cluster spinup and shutdown,
and patches the stage entry points of SceneOptimizer to record wall-clock time per stage. It also records the
Dask task stream (compute, transfer and deserialize time per task) and samples process-tree memory twice per second.
The raw summaries are in docs/dask-perf/lund_exh_w{1,2,4}_profile_summary.json.

The machine had other work running: the 1-minute load average was 3.16, 3.40 and 4.50 at the start of the 1, 2 and
4 worker runs. Each configuration ran once, so small differences between runs include host noise.

The intended RTX 3080 rig could not be used for timed runs. Its WSL GPU driver stopped responding during this work:
nvidia-smi and several Python processes stayed in uninterruptible sleep inside the WSL GPU driver
(dxgglobal_acquire_process_adapter). Runs there were limited to CPU with a CUDA stub library. One rig attempt
with the default NetVLAD retriever ran out of worker memory (see below), and a later rig attempt was still in
two-view estimation when this report was written, so no rig timings are reported.

## Stage-by-stage wall clock

All times are seconds. "Back end and other" is the SceneOptimizer.run time minus retrieval, image loading,
two-view verification, 2D track generation, graph partitioning and metrics export.

| Stage | 1 worker | 2 workers | 4 workers |
| --- | ---: | ---: | ---: |
| Import gtsfm.runner | 3.5805 | 3.8488 | 3.5789 |
| Dask cluster spinup | 0.6147 | 0.6409 | 0.7026 |
| Cache-root plugin registration | 3.3853 | 3.7284 | 4.7192 |
| Image pair retrieval | 0.3303 | 0.4030 | 0.4319 |
| Image loading (futures and one-view data) | 0.2759 | 0.2819 | 0.2903 |
| Two-view verification, total | 70.3515 | 38.7153 | 23.2570 |
| - correspondence generation | 32.2876 | 18.0523 | 11.2616 |
| - two-view estimation | 38.0062 | 20.6621 | 11.9946 |
| 2D tracks | 0.0675 | 0.0713 | 0.0773 |
| Graph partitioning | 0.0001 | 0.0001 | 0.0000 |
| Save metrics reports | 0.1974 | 0.3471 | 0.1894 |
| Back end and other | 61.5920 | 63.1924 | 60.8315 |
| SceneOptimizer.run total | 132.8147 | 103.0111 | 85.0774 |
| Dask cluster shutdown | 0.8574 | 0.9807 | 1.3335 |
| Whole process wall time | 141.5215 | 112.4992 | 95.7263 |
| /usr/bin/time real time | 142.49 | 113.46 | 96.62 |

Share of whole process wall time:

| Part | 1 worker | 2 workers | 4 workers |
| --- | ---: | ---: | ---: |
| Two-view verification | 49.71% | 34.41% | 24.30% |
| Back end and other | 43.52% | 56.17% | 63.55% |
| Outside SceneOptimizer.run | 6.15% | 8.43% | 11.12% |

All three runs reconstructed the same scene: 12 of 12 cameras, about 10,075 tracks, mean reprojection error 0.16 px.

## Dask scheduler, transfer and worker use

| Metric | 1 worker | 2 workers | 4 workers |
| --- | ---: | ---: | ---: |
| Tasks in task stream | 103 | 213 | 219 |
| Summed compute time over tasks (s) | 68.7797 | 147.2919 | 159.9779 |
| Summed transfer time over workers (s) | 0.0 | 13.4631 | 1.1182 |
| Transfer events | 0 | 19 | 52 |
| Summed deserialize time (s) | 0.0 | 0.0 | 0.0 |
| Worker utilization reported by harness | 51.79% | 78.03% | 47.34% |
| Peak process-tree RSS (MB) | 2228.42 | 3004.10 | 4380.77 |

The summed compute time counts nested tasks more than once (22, 50 and 68 tasks are fully contained in another task
on the same worker), so it is not a wall-clock figure. With one worker the front end runs inline in the driver
process, so most front-end time does not appear in the worker task stream. With 2 or more workers the front end is
submitted as Dask tasks.

Largest back-end tasks by compute time (seconds, from the task stream):

| Task | 1 worker | 2 workers | 4 workers |
| --- | ---: | ---: | ---: |
| _run_ba_and_evaluate | 19.4045 | 19.3790 | 20.7620 |
| _run_post_merge_retriangulation | 16.0409 | 16.1120 | 16.6130 |
| run_triangulation_and_evaluate | 14.1692 | 9.7200 | 8.5420 |
| run_translation_averaging | 2.6701 | 9.3750 | 5.9840 |
| save_gtsfm_data | 2.1580 | 2.2770 | 2.1680 |

With 4 workers, per-worker busy time was unbalanced: 75.19 s on one worker versus 25.94 s, 27.53 s and 29.07 s on
the other three. The busy worker held the long serial back-end tasks.

## Memory: NetVLAD descriptor loading

The default sift_front_end.yaml retrieval uses NetVLAD global descriptors. Loading the NetVLAD weights inside a
Dask worker pushed the worker past its memory budget:

- On the rig (WSL, 19 GiB RAM, --worker_memory_limit 4GB), the worker reached 2.98 GiB against a 3.73 GiB limit,
  one garbage collection pass took 95.447 s, and the nanny restarted the worker after it exceeded 95 percent of its
  budget. The run then failed with FutureCancelledError because the scattered GlobalDescriptorCacher was lost.
- On the Mac, the same failure happened with a 6 GB worker limit, both with the default retriever and with
  sequential.yaml, which still builds the global descriptor object.

For 12 images, exhaustive retrieval avoids this and took 0.3303 s to 0.4319 s.

## Top bottlenecks ranked by measured time

1. Serial back end, about 61 s in every run. With 4 workers it is 60.8315 s, 63.55 percent of wall time.
   Bundle adjustment (_run_ba_and_evaluate, 19.4045 s to 20.7620 s), post-merge retriangulation
   (_run_post_merge_retriangulation, 16.0409 s to 16.6130 s) and triangulation
   (run_triangulation_and_evaluate, 14.1692 s with 1 worker) are single tasks that run on one worker.
2. Two-view front end with few workers. 70.3515 s with 1 worker (49.71 percent), of which correspondence
   generation is 32.2876 s and two-view estimation is 38.0062 s. It drops to 23.2570 s with 4 workers.
3. Fixed startup and shutdown overhead, 8.7068 s to 10.6489 s. Importing gtsfm.runner takes about 3.6 s and
   registering the cache-root plugin on the workers takes 3.3853 s to 4.7192 s.
4. Worker memory failure while loading NetVLAD. Not a time cost when it succeeds on large machines, but it
   stopped runs on both machines tested here with the default retriever.
5. Uneven worker load in the back end. One of 4 workers was busy 75.19 s while the others were busy under 30 s.

## Recommendations

1. Profile and speed up the back end first. It is the floor at about 61 s once the front end is parallel, and its
   largest tasks (bundle adjustment and post-merge retriangulation) are single serial tasks. Measure inside those
   tasks before changing them.
2. Use more than one Dask worker for the front end. Two workers cut two-view verification from 70.3515 s to
   38.7153 s, and four workers cut it to 23.2570 s.
3. Avoid loading NetVLAD in workers on machines with small worker memory limits, or raise the limit. For small image
   sets, exhaustive or sequential retrieval without global descriptors avoids the failure.
4. Startup overhead is small in absolute terms (under 11 s here) but grows as a share of short runs. It matters
   most when many small clusters are reconstructed one after another.
5. Transfer and deserialization are not bottlenecks on this 12-image scene. Recheck them on larger scenes before
   spending effort there.

## Limits

- One dataset of 12 images, one run per worker count, CPU only, on an Apple M1 host with other work running.
- The back-end figure is a residual of stage timers, not a direct timer around the back end.
- No GPU timings, because the rig GPU driver was unresponsive.
