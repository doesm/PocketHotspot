# External Tools Directory

This directory contains external executable tools required by PocketHotspot.

## SMINA

SMINA is used for affinity scoring and atom term calculations in PocketHotspot.

### Installation

Place the `smina` executable in this directory (`bin/smina`) and make it executable:

```bash
chmod +x bin/smina
```

The code will automatically detect it here. Alternatively, you can install smina system-wide and ensure it's in your PATH.

### Download

- **SourceForge**: https://sourceforge.net/projects/smina/
- **GitHub**: https://github.com/mwojcikowski/smina
- **Conda**: `conda install -c conda-forge smina`

### License and Attribution

**SMINA** is distributed under dual licenses:
- Apache License 2.0
- GNU General Public License v2.0

SMINA is a fork of AutoDock Vina maintained by **David Koes** at the University of Pittsburgh. It is customized for scoring function development and high-performance energy minimization.

**Citation** (for academic use):
```
Koes, D.R., Baumgartner, M.P., & Camacho, C.J. 
"Lessons Learned in Empirical Scoring with smina from the CSAR 2011 Benchmarking Exercise."
Journal of Chemical Information and Modeling, 2013, 53(8), 1893-1904.
doi: 10.1021/ci300604z
```

For more information, visit: https://sourceforge.net/projects/smina/
