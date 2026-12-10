import numpy as np
import pandas as pd

# Paths
embedding_file = "claim_embeddings.npy"
metadata_file = "metadata.csv"

# Load data
embeddings = np.load(embedding_file)
metadata = pd.read_csv(metadata_file)

print("=" * 60)
print("        SENTENCE EMBEDDING VERIFICATION")
print("=" * 60)

# 1. Basic information
print(f"\nNumber of claims       : {embeddings.shape[0]:,}")
print(f"Embedding dimensions   : {embeddings.shape[1]}")
print(f"Embedding matrix shape: {embeddings.shape}")
print(f"Data type              : {embeddings.dtype}")

# 2. Verify dimensions
assert embeddings.shape[1] == 384
print("\n✓ Each claim has a 384-dimensional embedding")

# 3. Verify number of claims matches metadata
assert len(metadata) == embeddings.shape[0]
print("✓ Number of embeddings matches number of claims")

# 4. Check for invalid values
has_nan = np.isnan(embeddings).any()
has_inf = np.isinf(embeddings).any()

print(f"✓ Contains NaN : {has_nan}")
print(f"✓ Contains Inf : {has_inf}")

# 5. Show an actual claim and its vector
print("\n" + "=" * 60)
print("                SAMPLE EMBEDDING")
print("=" * 60)

index = 2

print("\nClaim:")
print(metadata.iloc[index]["claim"])

print("\nLabel:")
print(metadata.iloc[index]["verifiable"])

print("\n384-dimensional vector:")
print(embeddings[index])

# 6. Show first 10 dimensions separately
print("\nFirst 10 dimensions:")
print(embeddings[index][:10])

# 7. Final verification
if (
    embeddings.shape[1] == 384
    and len(metadata) == embeddings.shape[0]
    and not has_nan
    and not has_inf
):
    print("\n" + "=" * 60)
    print("✓ EMBEDDING SUCCESSFULLY COMPLETED")
    print("=" * 60)
else:
    print("\n✗ EMBEDDING VERIFICATION FAILED")
