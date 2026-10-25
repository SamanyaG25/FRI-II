# Robot assets

The robot models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). They're downloaded here instead of committed, because the meshes take about 50 MB.

| Model | Menagerie folder | License |
|---|---|---|
| Franka Emika Panda arm (no gripper) | `franka_emika_panda/panda_nohand.xml` | Apache-2.0 |
| LEAP Hand (right) | `leap_hand/right_hand.xml` | MIT |

Download them (from the `Simulation/` folder):

```bash
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git assets/menagerie
git -C assets/menagerie sparse-checkout set franka_emika_panda leap_hand
```

Tested with Menagerie commit `f3b6013629c7b94f8ee93fd977b161fa8350f9bc`.

`color_sort_env.build_model()` combines them at load time: the Panda base goes at the table edge, and the LEAP palm is mounted on the Panda flange.
