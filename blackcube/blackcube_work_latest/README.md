# BlackCube Benchmark

BlackCube is a Fedora/Linux GPU + CPU benchmark with a graphical application menu.

The menu provides:
1. **2 Minute Benchmark** — starts a timed 120-second run.
2. **Endless Benchmark** — runs until the benchmark window is closed or interacted with.
3. **Previous Benchmarks** — lists saved benchmark report files.
4. A **display-resolution slider** with 720p, 1080p, 1440p, and 4K presets.
5. A **Fullscreen / Windowed** toggle. Fullscreen mode is also applied to the benchmark window.
6. A **Simulate power spikes** check box (off by default).

### Simulated power spikes

When enabled, the run repeats a 3-second cycle: 2 seconds of light load (CPU and RAM workers paused, one GPU draw pass), then 1 second of full CPU and RAM load with the cube drawn four times per frame. This creates sharp load steps; how large the resulting power swing is depends on the hardware, drivers and power management. Stutters are judged within each load level, and the first frames after a step are ignored. Scores from runs with spikes on are not comparable with runs with spikes off; each report records the setting. The timing constants are at the top of `src/main.cpp`.

Each completed or interrupted run writes a plain-text report to the `benchmarks/` folder. The report filename includes the local date and time (for example, `Benchmark_2026-12-22_11-17-00.txt`) and includes the detected GPU and CPU names, resolution, completion status, and benchmark metrics.

The benchmark renders a rotating cube made from six 100 × 100 tile faces. Every tile receives an independently randomized full-spectrum RGB colour and independently randomized raised height. Tile colours and heights are regenerated when their face rotates out of view. The experimental lighting/shadow shader has been removed; tiles are rendered with their original unlit colours.

During a run, the window shows whole-number FPS and elapsed time, CPU/GPU telemetry, and a streaming system-RAM copy workload. A live CPU panel identifies the processor and displays one square per logical CPU, arranged in an adaptive grid; each square shows its core/thread index and utilization percentage. A separate, enlarged GPU/VRAM panel identifies the GPU and displays aggregate GPU busy percentage and VRAM used percentage/capacity when the DRM driver exposes those sysfs sensors. Linux DRM does not provide a portable physical VRAM-chiplet map or per-chiplet utilization, so those details are explicitly marked unavailable rather than fabricated. GPU compute-unit/core percentages are likewise not exposed by standard telemetry; the displayed GPU percentage is device-wide.

The RAM bandwidth result is reported in GB/s (decimal gigabytes, measured as read plus write traffic). Results include CPU score, GPU score, RAM bandwidth, microstutters, and stutters. CUDA Core, Tensor Core, and RT Core utilization are listed separately and shown as N/A because standard OpenGL/Linux telemetry does not expose reliable per-engine utilization for those units.

## Build on Fedora

```bash
sudo dnf install gcc-c++ cmake make glfw-devel mesa-libGL-devel
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/blackcube
```

Benchmark reports are written relative to the application's current working directory in `benchmarks/`.

The interface font is DejaVu Sans Mono Bold, embedded in `src/font_atlas.h`, so no extra font package is needed.
