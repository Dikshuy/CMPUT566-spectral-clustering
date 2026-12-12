# CMPUT566-spectral-clustering

Spectral clustering with the eigenvectors of the random-walk Laplacian L_rw learned by ALLO.

## Setup

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

download COIL20, Fashion MIST and MNIST dataset:
```
mkdir -p data && cd data
curl -LO https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -LO http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f.gz
  (mkdir -p mnist && cd mnist && curl -LO https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz); done
```

## Running

```
python -m scripts.train_allo --data.name spirals --allo.graph-coef 300 --run.steps 15000 --run.name spirals  # individual run
./scripts/run.sh                                                                                             # run altogether
```

A run holds out `data.test_frac` of the points, builds the kNN graph on the rest, and trains ALLO on it for
every seed in `run.seeds` at once. It reports, on the training and the held-out points:

- eigenvector quality against the exact eigenvectors (subspace overlap, matched cosines, eigenvalue errors);
- k-means clustering (ACC with Hungarian matching, NMI, ARI) of the first k eigenvectors, against k-means on
  the raw data.

The held-out points are embedded by evaluating the ALLO network, and the exact eigenvectors by Nyström extension;
their reference is the exact eigenvectors of the graph over all the points.
