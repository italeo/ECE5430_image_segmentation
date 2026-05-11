import os
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
from scipy.fftpack import dct
from scipy.stats import multivariate_normal
from PIL import Image

# PART (a)
# Estimate prior probabilities
# --------------------------------------------------------------------------

# Path to training data
data_path = os.path.join("data", "TrainingSamplesDCT_8.mat")

# Load .mat file
data = loadmat(data_path)

# Show all variables inside the .mat file
print(data.keys())

# Extract training samples
# Foreground = cheetah
# Background = grass
FG = data["TrainsampleDCT_FG"]
BG = data["TrainsampleDCT_BG"]

# Number of samples
num_fg = FG.shape[0]
num_bg = BG.shape[0]

# Total samples
total_samples = num_fg + num_bg

# Prior probabilities
P_cheetah = num_fg / total_samples
P_grass = num_bg / total_samples

# Print results
print("\nPART (a): Prior Probabilities")
print(f"Foreground (cheetah) samples : {num_fg}")
print(f"Background (grass) samples   : {num_bg}")
print(f"Total samples                : {total_samples}\n")

print(f"P(cheetah) = {P_cheetah:.6f}")
print(f"P(grass)   = {P_grass:.6f}")

# PART (b)
# Compute histograms of feature X
# --------------------------------------------------------------------------

def second_largest_index(vector):
    """
    Returns the index of the second largest magnitude.
    """

    # Magnitudes
    abs_vector = np.abs(vector)

    # Indices of sorted magnitudes (descending)
    sorted_indices = np.argsort(abs_vector)[::-1]

    # Largest index is usually DC coefficient
    # Return second largest index
    return sorted_indices[1]

# Extract feature X
FG_features = np.array(
    [second_largest_index(sample) for sample in FG]
)

BG_features = np.array(
    [second_largest_index(sample) for sample in BG]
)

# Compute histograms
bins = np.arange(65)

FG_hist, _ = np.histogram(
    FG_features,
    bins=bins,
    density=True
)

BG_hist, _ = np.histogram(
    BG_features,
    bins=bins,
    density=True
)

# Plot histograms
plt.figure(figsize=(12, 6))

# Foreground histogram
plt.subplot(1, 2, 1)

plt.bar(np.arange(len(FG_hist)), FG_hist)

plt.title("P(X | cheetah)")
plt.xlabel("Feature Index")
plt.ylabel("Probability")

# Background histogram
plt.subplot(1, 2, 2)

plt.bar(np.arange(len(BG_hist)), BG_hist)

plt.title("P(X | grass)")
plt.xlabel("Feature Index")
plt.ylabel("Probability")

plt.tight_layout()
plt.show()
plt.close()

# DCT Function
# --------------------------------------------------------------------------

def dct2(block):
    """
    2D DCT
    """
    return dct(
        dct(block.T, norm='ortho').T,
        norm='ortho'
    )

# Zig-Zag Scan
# --------------------------------------------------------------------------

# Zig-Zag Scan
# --------------------------------------------------------------------------

# Zig-Zag Scan
# --------------------------------------------------------------------------

zigzag_path = os.path.join(
    "data",
    "Zig-Zag Pattern.txt"
)

# Load zig-zag ordering
zigzag_pattern = np.loadtxt(
    zigzag_path,
    dtype=int
).flatten()

def zigzag_scan(block):

    # Flatten block
    flat = block.flatten()

    # Reorder using zig-zag pattern
    return flat[zigzag_pattern]

# PART (c)
# Classify cheetah image using Bayesian Decision Rule
# --------------------------------------------------------------------------

# Load image
img_path = os.path.join("data", "cheetah.bmp")

img = Image.open(img_path).convert("L")

# Convert to numpy array and normalize
img_array = np.array(img) / 255.0

height, width = img_array.shape

# Output mask
A = np.zeros((height - 7, width - 7))

# Sliding 8x8 window
# --------------------------------------------------------------------------

for i in range(height - 7):

    for j in range(width - 7):

        # Extract 8x8 block
        block = img_array[i:i+8, j:j+8]

        # Compute DCT
        block_dct = dct2(block)

        # Convert to vector
        vector = zigzag_scan(block_dct)

        # Feature X
        X = second_largest_index(vector)

        # Bayesian Decision Rule
        P_fg = FG_hist[X] * P_cheetah
        P_bg = BG_hist[X] * P_grass

        # Classification
        if P_fg > P_bg:
            A[i, j] = 1
        else:
            A[i, j] = 0

# Display classification mask
# --------------------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(A, cmap='gray')

plt.title("Classification Mask")

plt.axis("off")

plt.show()
plt.close()

# PART (d)
# Compute probability of error
# --------------------------------------------------------------------------

# Load ground truth mask
mask_path = os.path.join("data", "cheetah_mask.bmp")

true_mask = Image.open(mask_path).convert("L")

# Convert to numpy array
true_mask = np.array(true_mask)

# Convert to binary
true_mask = (true_mask > 127).astype(np.uint8)

# Crop mask to match output dimensions
true_mask = true_mask[:A.shape[0], :A.shape[1]]

# Compute classification error
predicted_mask = A.astype(np.uint8)

num_errors = np.sum(predicted_mask != true_mask)

total_pixels = true_mask.size

P_error = num_errors / total_pixels

# Print results
print("\nPART (d): Probability of Error")

print(f"Misclassified pixels : {num_errors}")
print(f"Total pixels         : {total_pixels}")
print(f"Probability of error : {P_error:.6f}")

# PART (e)
# Multivariate Gaussian Modeling using MLE
# --------------------------------------------------------------------------

# Load new training data
new_data_path = os.path.join(
    "data",
    "TrainingSamplesDCT_8_new.mat"
)

new_data = loadmat(new_data_path)

# Extract training sets
FG_new = new_data["TrainsampleDCT_FG"]
BG_new = new_data["TrainsampleDCT_BG"]

# Mean vectors
mu_fg = np.mean(FG_new, axis=0)
mu_bg = np.mean(BG_new, axis=0)

# Covariance matrices
cov_fg = np.cov(FG_new, rowvar=False, bias=True)
cov_bg = np.cov(BG_new, rowvar=False, bias=True)

# Print results
print("\nPART (e): Gaussian Modeling")

print("\nForeground (cheetah)")
print("Mean vector shape      :", mu_fg.shape)
print("Covariance shape       :", cov_fg.shape)

print("\nBackground (grass)")
print("Mean vector shape      :", mu_bg.shape)
print("Covariance shape       :", cov_bg.shape)

# PART (f)
# Gaussian Bayesian Classifier
# --------------------------------------------------------------------------

# Select best 8 features
feature_separation = np.abs(mu_fg - mu_bg)

best_features = np.argsort(feature_separation)[-8:]

print("\nPART (f): Best 8 Features")
print(best_features)

# Small regularization
epsilon = 1e-6

# Regularized covariance matrices
cov_fg_reg = cov_fg + epsilon * np.eye(64)
cov_bg_reg = cov_bg + epsilon * np.eye(64)

# Gaussian models
gaussian_fg_64 = multivariate_normal(
    mean=mu_fg,
    cov=cov_fg_reg
)

gaussian_bg_64 = multivariate_normal(
    mean=mu_bg,
    cov=cov_bg_reg
)

# Output mask
A_64 = np.zeros((height - 7, width - 7))

# Sliding window classification
# --------------------------------------------------------------------------

for i in range(height - 7):

    for j in range(width - 7):

        # Extract block
        block = img_array[i:i+8, j:j+8]

        # Compute DCT
        block_dct = dct2(block)

        # Convert to vector
        x = zigzag_scan(block_dct)

        # Posterior probabilities
        P_fg = gaussian_fg_64.pdf(x) * P_cheetah
        P_bg = gaussian_bg_64.pdf(x) * P_grass

        # MAP decision rule
        if P_fg > P_bg:
            A_64[i, j] = 1
        else:
            A_64[i, j] = 0

# Compute probability of error
# --------------------------------------------------------------------------

predicted_64 = A_64.astype(np.uint8)

num_errors_64 = np.sum(predicted_64 != true_mask)

P_error_64 = num_errors_64 / total_pixels

print("\n64D Gaussian Classifier")
print(f"Probability of error : {P_error_64:.6f}")

# Display mask
# --------------------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(A_64, cmap='gray')

plt.title("64D Gaussian Classification")

plt.axis("off")

plt.show()
plt.close()

# 8D Gaussian Classifier
# --------------------------------------------------------------------------

# Reduced means
mu_fg_8 = mu_fg[best_features]
mu_bg_8 = mu_bg[best_features]

# Reduced covariance matrices
cov_fg_8 = cov_fg[np.ix_(best_features, best_features)]
cov_bg_8 = cov_bg[np.ix_(best_features, best_features)]

# Regularization
cov_fg_8 += epsilon * np.eye(8)
cov_bg_8 += epsilon * np.eye(8)

# Gaussian models
gaussian_fg_8 = multivariate_normal(
    mean=mu_fg_8,
    cov=cov_fg_8
)

gaussian_bg_8 = multivariate_normal(
    mean=mu_bg_8,
    cov=cov_bg_8
)

# Output mask
A_8 = np.zeros((height - 7, width - 7))

# Sliding window classification
# --------------------------------------------------------------------------

for i in range(height - 7):

    for j in range(width - 7):

        # Extract block
        block = img_array[i:i+8, j:j+8]

        # Compute DCT
        block_dct = dct2(block)

        # Convert to vector
        x_full = zigzag_scan(block_dct)

        # Keep best 8 features
        x = x_full[best_features]

        # Posterior probabilities
        P_fg = gaussian_fg_8.pdf(x) * P_cheetah
        P_bg = gaussian_bg_8.pdf(x) * P_grass

        # MAP decision rule
        if P_fg > P_bg:
            A_8[i, j] = 1
        else:
            A_8[i, j] = 0

# Compute probability of error
# --------------------------------------------------------------------------

predicted_8 = A_8.astype(np.uint8)

num_errors_8 = np.sum(predicted_8 != true_mask)

P_error_8 = num_errors_8 / total_pixels

print("\n8D Gaussian Classifier")
print(f"Probability of error : {P_error_8:.6f}")

# Display mask
# --------------------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(A_8, cmap='gray')

plt.title("8D Gaussian Classification")

plt.axis("off")

plt.show()
plt.close()

# PART (g) and PART (h)
# Gaussian Mixture Models with Diagonal Covariance Matrices
# --------------------------------------------------------------------------

# Dimensions to test
dimensions = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]

# Number of random initializations
NUM_MODELS = 5

# Number of EM iterations
num_iterations = 15

# Mixture components for part (h)
component_list = [1, 2, 4, 8, 16, 32]

# EM Algorithm
# --------------------------------------------------------------------------

def EM_GMM_DIAGONAL(data, K, iterations, seed):

    np.random.seed(seed)

    N, d = data.shape

    # Initialize means
    random_indices = np.random.choice(
        N,
        K,
        replace=False
    )

    mu = data[random_indices]

    # Initialize diagonal variances
    sigma = np.array([
        np.var(data, axis=0) + 1e-6
        for _ in range(K)
    ])

    # Initialize mixture weights
    pi = np.ones(K) / K

    # Responsibility matrix
    h = np.zeros((N, K))

    # EM iterations
    # ----------------------------------------------------------------------

    for iteration in range(iterations):

        print(
            f"Seed {seed} | "
            f"K={K} | "
            f"Iteration {iteration+1}"
        )

        # E-step
        # ------------------------------------------------------------------

        for k in range(K):

            gaussian = multivariate_normal(
                mean=mu[k],
                cov=np.diag(sigma[k]),
                allow_singular=True
            )

            h[:, k] = (
                pi[k]
                * gaussian.pdf(data)
            )

        # Normalize responsibilities
        h_sum = np.sum(h, axis=1, keepdims=True)

        h = h / (h_sum + 1e-12)

        # M-step
        # ------------------------------------------------------------------

        Nk = np.sum(h, axis=0)

        for k in range(K):

            # Update means
            mu[k] = (
                np.sum(
                    h[:, k][:, np.newaxis]
                    * data,
                    axis=0
                )
                / Nk[k]
            )

            # Update diagonal variances
            sigma[k] = (
                np.sum(
                    h[:, k][:, np.newaxis]
                    * (data - mu[k])**2,
                    axis=0
                )
                / Nk[k]
            )

            # Regularization
            sigma[k] += 1e-6

            # Update mixture weights
            pi[k] = Nk[k] / N

    return mu, sigma, pi

# PART (g)
# C = 8 Gaussian Components
# --------------------------------------------------------------------------

print("\nPART (g): GMM with C = 8")

K = 8

# Train foreground mixtures
# --------------------------------------------------------------------------

FG_models = []

print("\nTraining Foreground GMMs")

for seed in range(NUM_MODELS):

    mu, sigma, pi = EM_GMM_DIAGONAL(
        FG_new,
        K,
        num_iterations,
        seed
    )

    FG_models.append((mu, sigma, pi))

# Train background mixtures
# --------------------------------------------------------------------------

BG_models = []

print("\nTraining Background GMMs")

for seed in range(NUM_MODELS):

    mu, sigma, pi = EM_GMM_DIAGONAL(
        BG_new,
        K,
        num_iterations,
        seed + 100
    )

    BG_models.append((mu, sigma, pi))

# Store errors for all 25 classifier pairs
# --------------------------------------------------------------------------

classifier_errors = {}

for fg_index in range(NUM_MODELS):

    for bg_index in range(NUM_MODELS):

        classifier_name = (
            f"FG{fg_index+1}-BG{bg_index+1}"
        )

        classifier_errors[classifier_name] = []

# Evaluate all dimensions
# --------------------------------------------------------------------------

for d in dimensions:

    print(f"\nTesting dimension {d}")

    selected_features = np.argsort(
        feature_separation
    )[-d:]

    # Evaluate all 25 classifier pairs
    # ----------------------------------------------------------------------

    for fg_index in range(NUM_MODELS):

        for bg_index in range(NUM_MODELS):

            classifier_name = (
                f"FG{fg_index+1}-BG{bg_index+1}"
            )

            print(classifier_name)

            mu_fg_gmm, sigma_fg_gmm, pi_fg_gmm = (
                FG_models[fg_index]
            )

            mu_bg_gmm, sigma_bg_gmm, pi_bg_gmm = (
                BG_models[bg_index]
            )

            # Output mask
            A_gmm = np.zeros(
                (height - 7, width - 7)
            )

            # Sliding window classification
            # --------------------------------------------------------------

            for i in range(height - 7):

                if i % 50 == 0:
                    print(f"Row {i}")

                for j in range(width - 7):

                    # Extract block
                    block = img_array[
                        i:i+8,
                        j:j+8
                    ]

                    # Compute DCT
                    block_dct = dct2(block)

                    # Convert to vector
                    x_full = zigzag_scan(block_dct)

                    # Keep selected dimensions
                    x = x_full[selected_features]

                    # Foreground likelihood
                    # ------------------------------------------------------

                    P_fg = 0

                    for k in range(K):

                        gaussian = multivariate_normal(
                            mean=mu_fg_gmm[k][
                                selected_features
                            ],
                            cov=np.diag(
                                sigma_fg_gmm[k][
                                    selected_features
                                ]
                            ),
                            allow_singular=True
                        )

                        P_fg += (
                            pi_fg_gmm[k]
                            * gaussian.pdf(x)
                        )

                    P_fg *= P_cheetah

                    # Background likelihood
                    # ------------------------------------------------------

                    P_bg = 0

                    for k in range(K):

                        gaussian = multivariate_normal(
                            mean=mu_bg_gmm[k][
                                selected_features
                            ],
                            cov=np.diag(
                                sigma_bg_gmm[k][
                                    selected_features
                                ]
                            ),
                            allow_singular=True
                        )

                        P_bg += (
                            pi_bg_gmm[k]
                            * gaussian.pdf(x)
                        )

                    P_bg *= P_grass

                    # MAP Decision Rule
                    # ------------------------------------------------------

                    if P_fg > P_bg:
                        A_gmm[i, j] = 1
                    else:
                        A_gmm[i, j] = 0

            # Compute probability of error
            # --------------------------------------------------------------

            predicted_gmm = A_gmm.astype(np.uint8)

            num_errors_gmm = np.sum(
                predicted_gmm != true_mask
            )

            P_error_gmm = (
                num_errors_gmm / total_pixels
            )

            print(
                f"Error = {P_error_gmm:.6f}"
            )

            classifier_errors[
                classifier_name
            ].append(P_error_gmm)

# Plot results for part (g)
# --------------------------------------------------------------------------

plt.figure(figsize=(12, 8))

for classifier_name, errors in classifier_errors.items():

    plt.plot(
        dimensions,
        errors,
        marker='o',
        linewidth=1,
        alpha=0.7,
        label=classifier_name
    )

plt.xlabel("Dimension")

plt.ylabel("Probability of Error")

plt.title(
    "Part (g): Probability of Error vs Dimension\n"
    "for 25 GMM Classifier Pairs"
)

plt.grid(True)
plt.legend(fontsize=6)
plt.show()
plt.close()

# PART (h)
# Vary Number of Mixture Components
# --------------------------------------------------------------------------

print("\nPART (h): Varying Mixture Components")

# Store average error curves
component_errors = {}

# Loop through component counts
# --------------------------------------------------------------------------

for K in component_list:

    print(f"\nTesting K = {K}")

    dimension_errors = []

    # Train one foreground GMM
    mu_fg, sigma_fg, pi_fg = EM_GMM_DIAGONAL(
        FG_new,
        K,
        num_iterations,
        0
    )

    # Train one background GMM
    mu_bg, sigma_bg, pi_bg = EM_GMM_DIAGONAL(
        BG_new,
        K,
        num_iterations,
        100
    )

    # Loop through dimensions
    # ----------------------------------------------------------------------

    for d in dimensions:

        print(f"Dimension {d}")

        selected_features = np.argsort(
            feature_separation
        )[-d:]

        # Output mask
        A_h = np.zeros(
            (height - 7, width - 7)
        )

        # Sliding window classification
        # --------------------------------------------------------------

        for i in range(height - 7):

            for j in range(width - 7):

                block = img_array[
                    i:i+8,
                    j:j+8
                ]

                block_dct = dct2(block)

                x_full = zigzag_scan(block_dct)

                x = x_full[selected_features]

                # Foreground likelihood
                P_fg = 0

                for k in range(K):

                    gaussian = multivariate_normal(
                        mean=mu_fg[k][selected_features],
                        cov=np.diag(
                            sigma_fg[k][selected_features]
                        ),
                        allow_singular=True
                    )

                    P_fg += (
                        pi_fg[k]
                        * gaussian.pdf(x)
                    )

                P_fg *= P_cheetah

                # Background likelihood
                P_bg = 0

                for k in range(K):

                    gaussian = multivariate_normal(
                        mean=mu_bg[k][selected_features],
                        cov=np.diag(
                            sigma_bg[k][selected_features]
                        ),
                        allow_singular=True
                    )

                    P_bg += (
                        pi_bg[k]
                        * gaussian.pdf(x)
                    )

                P_bg *= P_grass

                # MAP decision rule
                if P_fg > P_bg:
                    A_h[i, j] = 1
                else:
                    A_h[i, j] = 0

        # Compute probability of error
        predicted_h = A_h.astype(np.uint8)

        num_errors_h = np.sum(
            predicted_h != true_mask
        )

        P_error_h = (
            num_errors_h / total_pixels
        )

        print(
            f"Error = {P_error_h:.6f}"
        )

        dimension_errors.append(P_error_h)

    component_errors[K] = dimension_errors

# Plot results for part (h)
# --------------------------------------------------------------------------

plt.figure(figsize=(12, 8))

for K, errors in component_errors.items():

    plt.plot(
    dimensions,
    errors,
    marker='o',
    label=f"FG{i+1}-BG{j+1}"
)

plt.xlabel("Dimension")

plt.ylabel("Probability of Error")

plt.title(
    "Part (h): Probability of Error vs Dimension\n"
    "for Different Numbers of Mixture Components"
)

plt.legend()

plt.grid(True)

plt.show()
plt.close()

# Display representative segmentation mask
# --------------------------------------------------------------------------

print("\nDisplaying representative segmentation mask")

# Use all 64 dimensions
selected_features = np.arange(64)

# Use first classifier pair
mu_fg_rep, sigma_fg_rep, pi_fg_rep = FG_models[0]

mu_bg_rep, sigma_bg_rep, pi_bg_rep = BG_models[0]

# Output mask
A_display = np.zeros((height - 7, width - 7))

# Sliding window classification
# --------------------------------------------------------------------------

for i in range(height - 7):

    for j in range(width - 7):

        # Extract block
        block = img_array[i:i+8, j:j+8]

        # Compute DCT
        block_dct = dct2(block)

        # Convert to vector
        x = zigzag_scan(block_dct)

        # Foreground likelihood
        # ------------------------------------------------------------------

        P_fg = 0

        for k in range(8):

            gaussian = multivariate_normal(
                mean=mu_fg_rep[k],
                cov=np.diag(sigma_fg_rep[k]),
                allow_singular=True
            )

            P_fg += (
                pi_fg_rep[k]
                * gaussian.pdf(x)
            )

        P_fg *= P_cheetah

        # Background likelihood
        # ------------------------------------------------------------------

        P_bg = 0

        for k in range(8):

            gaussian = multivariate_normal(
                mean=mu_bg_rep[k],
                cov=np.diag(sigma_bg_rep[k]),
                allow_singular=True
            )

            P_bg += (
                pi_bg_rep[k]
                * gaussian.pdf(x)
            )

        P_bg *= P_grass

        # MAP decision rule
        # ------------------------------------------------------------------

        if P_fg > P_bg:
            A_display[i, j] = 1
        else:
            A_display[i, j] = 0

# Display segmentation mask
# --------------------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(A_display, cmap='gray')

plt.title(
    "Representative GMM Segmentation Mask\n"
    "(C = 8, Dimension = 64)"
)

plt.axis("off")

plt.show()
plt.close()