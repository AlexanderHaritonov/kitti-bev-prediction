# KITTI BEV Predictions

Predicting car tracks in a bird's-eye view (BEV), from the KITTI raw drives.

Done so far: training data and baselines (constant velocity, linear Kalman with [postion,speed] state model).


## Website

Live at https://kitti-bev-predictions.pages.dev/

Rebuild the static website, all drives (about 30 s):

```bash
venv/bin/python -m visualization.world_bev.world_bev_site
```

Output in `site/world_bev/`: open `site/world_bev/index.html`.
It reads `samples/` and `predictions/`, made by the earlier steps.

## Samples

The samples (training, validation, test) are on GitHub as release `samples-v1`.
[SAMPLES.md](SAMPLES.md) has the download, the format, and how to score your own predictor against the baselines.

## Setup

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
```

Scripts run from this folder: `venv/bin/python -m <folder>.<script>`.

## Next

- kNN baseline
- UKF baseline
- a Mamba-Koopman model.

## License

Code: MIT, see [LICENSE](LICENSE).
The samples, and the maps and scores on the website, come from the KITTI raw data and are under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
