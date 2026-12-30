# Data guide

## Files from a run

All files use seconds, metres and metres per second. `x` is east, `y` is north and `z` is height, measured from the centre of the area. Headings and azimuths are degrees clockwise from north.

### truth.csv: where every jet really was, once a second

| Column | Meaning |
|---|---|
| `t_s` | Time |
| `jet_id`, `team` | B01, B02... for Blue and R01, R02... for Red |
| `profile` | Generic jet type: `fast`, `agile` or `heavy` |
| `route` | `patrol`, `sweep`, `merge`, `dash` or `weave` |
| `x_m`, `y_m`, `z_m` | Position |
| `vx_mps`, `vy_mps`, `vz_mps`, `speed_mps` | Velocity and speed |
| `mach`, `heading_deg`, `g_load` | Mach number, heading and turn load (empty for recorded flights) |

### detections.csv: what the dummy radars reported

| Column | Meaning |
|---|---|
| `t_s`, `radar` | Time and which radar |
| `range_m`, `azimuth_deg`, `elevation_deg` | The noisy measurement |
| `x_m`, `y_m`, `z_m` | The same measurement as a position |
| `answer_jet_id` | The jet behind it, or `false_alarm`. For scoring only, so do not feed it to a tracker |

### tracks.csv: what the tracker worked out

| Column | Meaning |
|---|---|
| `t_s`, `track_id` | Time and track number |
| `x_m` to `speed_mps` | Estimated position, velocity and speed |
| `uncertainty_m` | The filter's own estimate of its position error |
| `coasting` | 1 if this look had no detection for the track |
| `answer_jet_id` | The nearest matching jet, added afterwards by the scoring step |

`metadata.json` holds the scores and every setting, so a run can be repeated exactly. `replay.json` holds the data for the replay page.

## Public datasets and tools

None of these are copied into this repository. Check the terms before you redistribute anything.

| Source | Useful for | Terms to know |
|---|---|---|
| [Stone Soup](https://github.com/dstl/Stone-Soup) `docs/demos/OpenSky_Plane_States.csv` | Recorded civil flights over the UK. Works with `python -m jettrack adsb` | The repository is MIT. The flights come from the OpenSky Network, so its terms may also apply |
| [OpenSky Network](https://openskynetwork.github.io/opensky-api) | More recorded civil flights in the same format | Research and non-commercial use. Ask them about commercial use |
| [traffic](https://github.com/xoolive/traffic) | Sample trajectories and tools for cleaning flight data | Check `license.md` in the repository |
| [JSBSim](https://github.com/JSBSim-Team/jsbsim) | Realistic flight dynamics, if point-mass motion is too simple | The library is LGPL 2.1. Its F-16 model file is marked GPL |

The `adsb` command needs the columns `time`, `icao24`, `lat`, `lon` and either `geoaltitude` or `baroaltitude`. It also uses `callsign`, `onground` and `lastposupdate` when they are there.
