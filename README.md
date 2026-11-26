ml-assignment3-cifar10/
├── environment.yml          # or requirements.txt (torch, torchvision, scikit-learn, numpy, scipy, matplotlib)
├── README.md                # exact reproduction commands + final commit hash
├── src/
│   ├── split.py             # stratified 45k/5k split seeded with numeric roll number
│   ├── models.py            # MLPs, CNNs, Conv Autoencoders, Denoising AE, Linear Probe
│   ├── q1_mlp.py            # Q1(a) spatial blindness/capacity comparison & Q1(b) label-noise memorisation
│   ├── q2_cnn_vs_mlp.py     # Q2(a) fair CNN vs MLP, Q2(b) pixel permutation, Q2(c) occlusion/translation study
│   ├── q3_autoencoders.py   # Q3(a) bottleneck sweep, Q3(b) denoising AE + fixed CNN classifier, Q3(c) linear probe
│   ├── q4_svm_clustering.py # Q4(a) C & kernel sweep, Q4(b) hard class pairs & boundary inspection, Q4(c) K-Means/GMM
│   └── make_plots.py        # scripts generating all required tables & plots
├── artifacts/
│   ├── split_indices.npz    # saved stratified split indices
│   ├── logs/                # JSON/CSV metrics per run
│   └── figures/             # PDF/PNG figures for CVPR report
└── report/
    └── main.tex             # CVPR two-column LaTeX source (max 10 pages excl. references)
