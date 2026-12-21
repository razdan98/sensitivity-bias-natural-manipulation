import gensim.downloader as api
import itertools
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
import seaborn
import pandas as pd
import numpy as np

# Load the pre-trained Word2Vec model
model = api.load('word2vec-google-news-300')

# Your lists of words
negative_words_1 = ['abortion', 'abrupt', 'afraid', 'agitation', 'allergic', 'amputation', 'anemia', 'appendicitis', 'arthritis', 'asthma', 'autopsy', 'blood', 'bowels', 'burial', 'carcass', 'cholera', 'coma', 'cramp', 'crisis', 'cyanide', 'deathbed', 'defect', 'deficit', 'disability', 'disgust', 'error', 'eulogy', 'euthanasia', 'evasive', 'failure', 'filth', 'funeral', 'fungus', 'glaucoma', 'gory', 'grievous', 'harm', 'hazardous', 'headache', 'heartbroken', 'heartburn', 'illicit', 'impair', 'incorrect', 'incurable', 'infect', 'inflammation', 'inject', 'intestine', 'intolerance', 'intolerance', 'leprosy', 'loss', 'malnutrition', 'malpractice', 'messy', 'mistake', 'morbid', 'morgue', 'mourning', 'nausea', 'negligent', 'obese', 'operation', 'overgrown', 'pneumonia', 'powerless', 'radiation', 'rectum', 'sanitarium', 'separation', 'shriek', 'sickness', 'sorrowful', 'spasm', 'spew', 'spit', 'stingy', 'sunburn', 'symptom', 'syphilis', 'syringe', 'toxic', 'trauma', 'tuberculosis', 'unending', 'unfortunate', 'unhealthy']
negative_words_2 = ['abduct', 'accuse', 'anarchist', 'annoy', 'assault', 'beggar', 'blackmailer', 'blemish', 'blockade', 'bossy', 'brat', 'bureaucrat', 'callous', 'cocaine', 'confine', 'costly', 'courtroom', 'criticize', 'crook', 'damage', 'demolish', 'deprive', 'detonation', 'disastrous', 'discredit', 'discriminate', 'dismal', 'ditch', 'evict', 'executioner', 'federal', 'felony', 'grudge', 'guillotine', 'guilty', 'handcuff', 'hellish', 'hijack', 'imprisonment', 'interrogate', 'jail', 'junkie', 'kidnap', 'killing', 'limp', 'manipulate', 'manslaughter', 'monarchy', 'nuisance', 'opposition', 'orphanage', 'patronize', 'penalty', 'perjury', 'pimp', 'politician', 'prejudice', 'problematic', 'prosecute', 'prostitute', 'punishment', 'punitive', 'purgatory', 'racist', 'ransom', 'refusal', 'retribution', 'scorn', 'scum', 'scurry', 'senate', 'slob', 'smuggler', 'snide', 'snooty', 'stab', 'stutter', 'subdue', 'suppress', 'suspect', 'terrorize', 'thrash', 'trial', 'troublesome', 'uneducated', 'unruly', 'vandal', 'victim']
neutral_words_1 = ['affiliation', 'affront', 'anomaly', 'apparition', 'astrology', 'bayonet', 'boundary', 'trigger', 'cluck', 'theatrical', 'corrective', 'countless', 'crush', 'curriculum', 'digestive', 'wildcat', 'drill', 'smash', 'elderly', 'emotional', 'enforce', 'exemption', 'factor', 'fetish', 'fleshy', 'foreign', 'rebound', 'genetic', 'haggle', 'heroine', 'highway', 'empire', 'illusion', 'mastermind', 'incarnate', 'indecent', 'induction', 'inspect', 'jumpy', 'kink', 'legion', 'magnitude', 'majority', 'minion', 'multitude', 'newscast', 'obligation', 'superstition', 'pelvis', 'perilous', 'platoon', 'challenger', 'promoter', 'psychiatry', 'radius', 'ration', 'rebellion', 'recollect', 'tighten', 'restock', 'rookie', 'runway', 'scaffold', 'scamp', 'scramble', 'seller', 'singular', 'slang', 'sterile', 'stud', 'stunt', 'slingshot', 'suggestive', 'swoop', 'temptress', 'chiropractor', 'trifle', 'tycoon', 'bazooka', 'understudy', 'nonchalant', 'mascara', 'unload', 'parachute', 'urchin', 'vitals', 'wench', 'whirl']
neutral_words_2 = ['sword', 'adhere', 'adversary', 'airborne', 'airway', 'albino', 'dramatic', 'brace', 'bulldog', 'bystander', 'cahoots', 'clamp', 'complexity', 'conform', 'conjure', 'crock', 'crunch', 'decoy', 'defensive', 'denominator', 'dental', 'deterrent', 'deviate', 'diagnosis', 'diffuse', 'gigantic', 'usefulness', 'distant', 'elude', 'exception', 'whirlwind', 'erupt', 'fickle', 'finance', 'forecast', 'fringe', 'gooey', 'casino', 'signify', 'breathless', 'horoscope', 'hulk', 'hunch', 'ignite', 'imitation', 'impenetrable', 'indigenous', 'initiation', 'lubricant', 'massive', 'maximum', 'medicinal', 'calculation', 'microscopic', 'millennium', 'momentary', 'necessity', 'observe', 'pagan', 'peasant', 'pivotal', 'plunge', 'prank', 'stormy', 'presidential', 'shuffleboard', 'daredevil', 'rapture', 'rascal', 'ravenous', 'recoil', 'reflex', 'refugee', 'remission', 'retreat', 'sedate', 'species', 'squawk', 'squeaky', 'squeal', 'extinguisher', 'utilize', 'torrent', 'trilogy', 'twig', 'unborn', 'watchman', 'liquor']

words = ['affiliation', 'affront', 'anomaly', 'apparition', 'astrology', 'bayonet', 'boundary', 'trigger', 'cluck', 'theatrical', 'corrective', 'countless', 'crush', 'curriculum', 'digestive', 'wildcat', 'drill', 'smash', 'elderly', 'emotional', 'enforce', 'exemption', 'factor', 'fetish', 'fleshy', 'foreign', 'rebound', 'genetic', 'haggle', 'heroine', 'highway', 'empire', 'illusion', 'mastermind', 'incarnate', 'indecent', 'induction', 'inspect', 'jumpy', 'kink', 'legion', 'magnitude', 'majority', 'minion', 'multitude', 'newscast', 'obligation', 'superstition', 'pelvis', 'perilous', 'platoon', 'challenger', 'promoter', 'psychiatry', 'radius', 'ration', 'rebellion', 'recollect', 'tighten', 'restock', 'rookie', 'runway', 'scaffold', 'scamp', 'scramble', 'seller', 'singular', 'slang', 'sterile', 'stud', 'stunt', 'slingshot', 'suggestive', 'swoop', 'temptress', 'chiropractor', 'trifle', 'tycoon', 'bazooka', 'understudy', 'nonchalant', 'mascara', 'unload', 'parachute', 'urchin', 'vitals', 'wench', 'whirl']

lists = [negative_words_1, negative_words_2, neutral_words_1, neutral_words_2]

# Function to get the cosine similarity between two words
def get_cosine_similarity(word1, word2):
    if word1 in model.key_to_index and word2 in model.key_to_index:
        return model.similarity(word1, word2)
    else:
        return None


def get_similarities_mean(words_list):
    similarities = []
    for word1, word2 in itertools.combinations(words_list, 2):
        similarity = get_cosine_similarity(word1, word2)
        if similarity is not None:
            similarities.append(similarity)
        else:
            print(word1,word2)
    if similarities:
        return np.mean(similarities)
    else:
        return 0

# Calculate similarities for each list
similarities_per_list = []

for words in lists:
    similarities = []
    for word1, word2 in itertools.combinations(words, 2):
        if word1 in model and word2 in model:
            similarity = get_cosine_similarity(word1, word2)
            similarities.append(similarity)
    similarities_per_list.append(similarities)

# Combine similarities for lists 1 and 2, and for lists 3 and 4
combined_list_1_2 = similarities_per_list[0] + similarities_per_list[1]
combined_list_3_4 = similarities_per_list[2] + similarities_per_list[3]

# Perform t-test between combined lists
t_stat_combined, p_value_combined = ttest_ind(combined_list_1_2, combined_list_3_4, equal_var=False)  # Welch's t-test

# Display t-test result
print(f"Combined List 1+2 vs Combined List 3+4 - t-statistic: {t_stat_combined:.4f}, p-value: {p_value_combined:.4f}")

# Calculate mean and standard error of the mean (SEM) for each group
mean_1_2 = np.mean(combined_list_1_2)
sem_1_2 = np.std(combined_list_1_2) / np.sqrt(len(combined_list_1_2))

mean_3_4 = np.mean(combined_list_3_4)
sem_3_4 = np.std(combined_list_3_4) / np.sqrt(len(combined_list_3_4))

# Prepare data for combined lists plotting
data_combined = {
    'Group': ['Negative_lists', 'Neutral_lists'],
    'Mean Similarity': [mean_1_2, mean_3_4],
    'SEM': [sem_1_2, sem_3_4]
}

df_combined = pd.DataFrame(data_combined)

# Calculate mean and SEM for individual lists
means = [np.mean(similarities) for similarities in similarities_per_list]
sems = [np.std(similarities) / np.sqrt(len(similarities)) for similarities in similarities_per_list]

# Prepare data for individual lists plotting
data_individual = {
    'Group': ['Neg1', 'Neg2', 'Neut1', 'Neut2'],
    'Mean Similarity': means,
    'SEM': sems
}

df_individual = pd.DataFrame(data_individual)

# Perform pairwise t-tests for individual lists
pairwise_p_values = {}
for (i, group1), (j, group2) in itertools.combinations(enumerate(data_individual['Group']), 2):
    t_stat, p_value = ttest_ind(similarities_per_list[i], similarities_per_list[j], equal_var=False)
    pairwise_p_values[(group1, group2)] = p_value

# Function to add significance annotations
def add_significance(ax, p_values, data, y_col, x_col):
    y_max = data[y_col].max()
    step = 0.03  # step between annotations
    for (group1, group2), p_value in p_values.items():
        y, h, col = y_max + step, step / 2, 'k'
        x1, x2 = data[x_col].tolist().index(group1), data[x_col].tolist().index(group2)
        sig = None
        if p_value < 0.05:
            sig = 'p < 0.05'
        if p_value < 0.01:
            sig = 'p < 0.01'
        if p_value < 0.001:
            sig = 'p < 0.001'
        if sig:
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
            ax.text((x1 + x2) * .5, y + h, sig, ha='center', va='bottom', color=col)
            y_max += step

# Create bar plot for combined lists
plt.figure(figsize=(8, 6))
ax_combined = sns.barplot(x='Group', y='Mean Similarity', data=df_combined, palette='Set2', capsize=0.2, ci=None)
plt.errorbar(x=df_combined['Group'], y=df_combined['Mean Similarity'], yerr=df_combined['SEM'], fmt='none', c='black', capsize=5)
plt.title('Mean Similarity Comparison (Combined Lists)')
plt.ylabel('Mean Similarity')
plt.xlabel('Group')

# Add significance annotation for combined lists
if p_value_combined < 0.001:
    y, h, col = max(df_combined['Mean Similarity']) + 0.1, 0.05, 'k'
    x1, x2 = 0, 1
    plt.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c=col)
    plt.text((x1 + x2) * .5, y + h, 'p < 0.001', ha='center', va='bottom', color=col)

plt.show()

# Create bar plot for individual lists
plt.figure(figsize=(10, 6))
ax_individual = sns.barplot(x='Group', y='Mean Similarity', data=df_individual, palette='Set2', capsize=0.2, ci=None)
plt.errorbar(x=df_individual['Group'], y=df_individual['Mean Similarity'], yerr=df_individual['SEM'], fmt='none', c='black', capsize=5)
plt.title('Mean Similarity Comparison (Individual Lists)')
plt.ylabel('Mean Similarity')
plt.xlabel('Group')

# Add significance annotations for individual lists
add_significance(ax_individual, pairwise_p_values, df_individual, 'Mean Similarity', 'Group')

plt.show()
