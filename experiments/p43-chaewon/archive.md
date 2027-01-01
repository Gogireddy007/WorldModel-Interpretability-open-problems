# Reproduction and scope

Experiment directories contain available protocols, measurements, verification records and reproduction instructions. The original P43 controlled-scaling archive, `P43_Controlled_Scaling_Results.zip`, is stored in four byte segments on Google Drive (access required). Its recorded SHA-256 is `fd669a67220ff6f59fdf19e82f95fd216e0a451b9a97327fafce07d228a8145d`. Download all four P43 segments and concatenate them in numerical order using binary mode to reconstruct the original ZIP.

| Segment | SHA-256 |
| --- | --- |
| [part01](https://drive.google.com/file/d/1uZ5i0Enla9QOXDdVQDdU09Wksg5jpTh7/view) | `ffcea2d282afe9b0969ca107b307810b5dde0a4997085273bc7fc87494dcd4a2` |
| [part02](https://drive.google.com/file/d/1TW1cSEuZ8s3lWqIPooK4x1gAheSKmuSM/view) | `a4f5133b5a0555d8a3fa581ac71e43da7856373e2d13dfb240e7331faa5f77f8` |
| [part03](https://drive.google.com/file/d/1hNIh7uEnXy90PZE9U7a5Q-GvmmbCtiuS/view) | `6fd03703dfc3eacbfe2c62091657483eb66aeeacf2c8740bbac5ebad0a674f11` |
| [part04](https://drive.google.com/file/d/1XWR7vUIeogL191KFxO_s5Trh7SSacG24/view) | `d4be651e74966ecfd692d014d3edad828a819d0adba790f867c0e6635dfc5079` |

```python
from pathlib import Path
import shutil
with open('P43_Controlled_Scaling_Results.zip', 'wb') as out:
    for i in range(1, 5):
        with Path(f'p43_controlled_scaling.zip.part{i:02}').open('rb') as part:
            shutil.copyfileobj(part, out)
```

The concatenated segments match the recorded SHA-256. The original ZIP passed CRC checks for all 127 entries. Verify the reconstructed archive against the SHA-256 above before extraction.

