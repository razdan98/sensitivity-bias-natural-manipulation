import random
import tqdm
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

NEGATIVE_DATA = pd.read_csv("../../Stimuli/Negative_words.csv")
OUTPUT_PATH = 'negative_2grps_04.csv'

def process_iteration(_):
    # Shuffle the rows of the negative_data dataframe
    data_shuffled = NEGATIVE_DATA.sample(frac=1).reset_index(drop=True)

    # Split the data into 4 equal-sized groups
    group_size = 96
    groups = [data_shuffled.iloc[i:i + group_size] for i in range(0, len(data_shuffled), group_size)]

    # Calculate the means for each column in each group
    means = {'DATA': data_shuffled}
    for col in data_shuffled.columns[3:-1]:
        if col not in ['N2_F', 'UN2_F']:
            means[col] = {}
            col_mse = 0
            col_mean = data_shuffled[col].mean()
            col_std = data_shuffled[col].std()
            for i, group in enumerate(groups):
                group_mean = group[col].mean()
                z_score = ((group_mean - col_mean) / col_std)
                if np.abs(z_score) > 0.04:
                    return None
                col_mse += z_score ** 2
                means[col][f"Group {i+1}"] = group_mean
            means[col]["Total"] = col_mean
            means[col]["MSE"] = col_mse # Divide by total length

    return means

# Define the number of iterations
num_iterations = 800000
# Use joblib for parallel execution
means_list = Parallel(n_jobs=-1)(delayed(process_iteration)(_) for _ in tqdm.tqdm(range(num_iterations)))


import operator

# Calculate the sum of MSEs for each dictionary in the list
mse_sums = {}
for means_dict in means_list:
  if means_dict:

      mse_sum = 0
      for col in means_dict:
        if col not in ['DATA', 'MSE Sum', 'Knwn']:
          if col in ['AOA', 'CELEX', 'Log_Freq_HAL', 'Concreteness_Rating', 'Emotional_Valence', 'Emotional_Arousal', 'Emotional_Dominance', 'NPhon', 'NSyll']:
            mse_sum += means_dict[col]["MSE"] * 4
          else:
            mse_sum += means_dict[col]["MSE"]
      mse_sums[mse_sum] = means_dict

# Sort the dictionaries by the sum of MSEs and select the top 3
top_3_means = sorted(mse_sums.items(), key=operator.itemgetter(0))[:3]

# Add the MSE sum to each of the top 3 dictionaries
for mse_sum, means_dict in top_3_means:
  means_dict["MSE Sum"] = mse_sum

# Print the top 3 dictionaries
for means_dict in top_3_means:
  print(means_dict)


top_3_means[0][1]['DATA'].to_csv(OUTPUT_PATH, index=False)
