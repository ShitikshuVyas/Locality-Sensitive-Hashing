# Scalable Solution for Identifying Product Duplicates

## Introduction

The problem statement which is the motivation of this project is the difficulty in identifying product duplicates, specifically televisions (TVs), where the same TV is sold in different stores with different descriptions. We aim to analyse these different descriptions, and identify when they are referring to the same TV.

However, due to the vast number of TVs (1,624 in our dataset), comparing every pair of TVs would require 1,624 × 1,623 / 2 ≈ 1.3 million comparisons, and this number grows quadratically as the number of products goes up. We hence proceed with an LSH (Locality-Sensitive Hashing) algorithm, which allows us to make far fewer comparisons, while still being effective in identifying duplicates. Importantly, this is a scalable solution, and the same logic can be applied to a different number of products or different products altogether, for the problem of identifying duplicates.

This is an individual assignment for the Text Mining and Recommender Systems course at Erasmus University Rotterdam, the Netherlands.

## Data

The dataset used in the model can be found here: [https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip](https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip)

It contains data on 1,624 TVs, sold by four different shops, namely Amazon, Best Buy, Newegg and TheNerds. Each listing contains the shop name, a title, a map of features (key–value pairs) and the model ID. The model ID is never used to identify duplicates (as it may be missing from larger or different datasets, which would defeat our purpose of scalability); it is only used for training and evaluation purposes.

## Process

1. **Cleaning and normalisation.** The data is checked for missing values, and leading/trailing blank spaces are removed (Python would interpret `' HDTV'` as different from `'HDTV'`). We remove the names of the stores from the titles, as this is a misleading differentiating factor: the same TV sold by Amazon and Newegg shouldn't be classified as unique only because the model interpreted the shop names as unique features. The data is then normalised, because the same features are often described slightly differently by different stores, for example:

   | Different formats in the data | Normalised to |
   |---|---|
   | `120 Hz`, `120-Hz`, `120 hertz` | `120hz` |
   | `29"`, `29''`, `29 in`, `29-inch`, `29 inches` | `29 inches` |
   | `$12`, `12$`, `USD 12` | `12 usd` |
   | `USB-C` | `usb c` |
   | `cd/m²` | `cd m2` |

2. **Token representations.** Each listing is converted into a set of words (tokens) in three different ways: a) title + feature key–value pairs; b) title + feature values; c) title only. Comparing the Jaccard similarity of the 399 true duplicate pairs shows that c) title only is much better at identifying true duplicates than a) and b).

3. **Removing common words.** Words that appear in more than 10% of the listings' titles (for example `hdtv`, `led`, `1080p`) are removed, so that the most common words across genuinely different TVs don't create false duplicates.

4. **MinHash.** Every token set is converted into a vector of integers (a MinHash signature), because comparing two MinHash signatures gives an estimate of the Jaccard similarity.

5. **LSH.** Using the MinHash signatures, LSH (bands × rows) identifies the candidate pairs that should be compared for duplication, instead of comparing all pairs. Candidate pairs from the same shop are discarded. This is at the heart of producing a scalable solution.

6. **Classification and transitivity.** A Random Forest classifies the candidate pairs as duplicates or not, using similarity features of the two listings (title similarity, matching model codes, brand, screen size and feature values). We also take into account transitivity: if A is a duplicate of B, and B is a duplicate of C, then A should also be a duplicate of C. Pairs are grouped from most to least likely, and a group never contains two listings from the same shop.

7. **Evaluation.** We run 5 bootstraps, each using about 63% of the listings for training and the remaining ~37% as the test set. We report PQ (pair quality), PC (pair completeness), F1\*, the fraction of comparisons, and the final precision, recall and F1-score, for different configurations of bands × rows (25×8, 40×5, 50×4, 67×3, 100×2, 200×1).

## Results

For the configuration of 100 bands × 2 rows, only about 3% of all possible pairs are compared, while LSH still keeps about 91% of the true duplicates. The average F1-score across the 5 bootstrap samples is **0.7035**.

## Repository structure

| File                                                              | Contents                                                                                                                          |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `Text_Mining_and_Recommender_Systems_Individual_Assignment.ipynb` | The full code: data loading, cleaning, token representations, MinHash, LSH, classification, transitivity and bootstrap evaluation |
| `README.md`                                                       | This file                                                                                                                         |

## How to run

1. Install Python 3 and the required packages:
	pip install numpy pandas matplotlib scikit-learn
2. Download `TVs-all-merged.zip` from the link above (no need to unzip it).
3. In the notebook, change `zip_path` to the location of the zip file on your computer.
4. Run all cells from top to bottom. The full run takes about 5 minutes, most of it in the cell that tests different band/row settings.

Settings that can be changed: the number of bands and rows, the common-word cutoff (`max_df`, default 0.10) and the number of bootstraps (`num_bootstraps`, default 5).

## Notes

- MinHash and LSH are implemented from scratch; scikit-learn is only used for the Random Forest.
- Random Forest results can differ slightly between scikit-learn versions.

## Author

Shitikshu, MSc Econometrics and Management Science, Erasmus University Rotterdam
