# SEP-PRISM data setup

The dataset is intentionally not stored in this GitHub repository. Download the processed **SEP-PRISM Data** release from [Zenodo](https://doi.org/10.5281/zenodo.21297634).

After downloading and extracting the dataset, point the code to its processed-data directory:

```bash
export SEP_DATA_ROOT=/absolute/path/to/sep_prism_data
```

On Windows PowerShell:

```powershell
$env:SEP_DATA_ROOT = "C:\path\to\sep_prism_data"
```

The runners use the `Future_OSEP_label` target column and the proton-flux and XRS-B channels sampled at five-minute cadence. Do not commit downloaded data, model bundles, cached embeddings, or generated results to this repository.
