# Engagement Score Prediction

## Predict how engaging a video is for a particular user on an online video-sharing platform, using user details, video category information and per-user history. The final model is a LightGBM regressor with per-user target features and reaches a validation RMSE of about 0.63.

## 1. Problem statement

ABC is an online content sharing platform where users create, upload and share videos (entertainment, education, sports, technology and more, up to 10 minutes each). Users can like, comment and share videos. Based on a user's interaction with a video, an engagement score is assigned to that video for that user.

Understanding the engagement score shows which content appeals to which users and helps the platform keep a larger audience engaged.

### Task: regression, predicting engagement_score (a value from 0 to 5) for every row of the test set.
Metric used in this project: RMSE (root mean squared error). Lower is better.
### 2. Dataset
File	Rows	Description
train.csv	89,197	Features plus the target engagement_score
test.csv	11,121	Same features, no target
sample_submission.csv	11,121	Format of the submission file
#### Column	Meaning
#### row_id	Unique identifier of the row
#### user_id	Unique identifier of the user
#### category_id	Category of the video
#### video_id	Unique identifier of the video
#### age	Age of the user
#### gender	Gender of the user (Male, Female)
#### profession	Student, Working Professional or Other
#### followers	Number of users following the category
#### views	Total views of the videos in the category
#### engagement_score	Target: engagement of the video for the user

### What the data shows:

There are no missing values and no duplicate rows.
Every user_id, category_id and video_id in the test set also appears in the training set.
Each user appears about 3 times in the training data. Scores of the same user are close to each other (typical standard deviation 0.45) compared with all rows (0.86), so a user's other scores are a strong signal.
Men, students and younger users have higher average scores.
### 3. Approach
Inspection and cleaning: check missing values, duplicates, consistent labels in train and test. No cleaning was needed. Scores of exactly 0 are valid.
Exploratory analysis: distributions, score by gender, profession and age group, correlation heatmap.
Feature engineering:
row_id is dropped because it is only a counter and the test row_id values lie outside the training range.
gender and profession become fixed 0/1 columns, so train and test always have the same columns.
category_id and video_id are kept for the tree model.
Per-user features: the mean score and the number of the user's other rows. For training rows these are built out-of-fold, so a row never sees its own target (no leakage).
Validation: 5-fold cross-validation where the user features are rebuilt inside every fold.
Final model: LightGBM trained on all training data. Predictions are clipped to the valid range of 0 to 5.
### 4. Results
Approach	RMSE
Predicting the average score	0.862
Version 1: Linear Regression on all raw columns	0.750
Linear Regression, one-hot category_id and video_id, no row_id	0.702
LightGBM, no user features	0.686
LightGBM with per-user features (60/40 split)	0.640
Final pipeline, 5-fold cross-validation	0.631

Per-fold RMSE of the final pipeline: 0.631, 0.630, 0.639, 0.624, 0.631.

### 5. Important fixes: what was wrong in version 1
#	Problem in version 1	Why it was wrong	Fix
1	The model cells were missing (LR, features, y_pred used but never created)	The notebook could not run from top to bottom	Complete, runnable pipeline
2	row_id used as a feature	It is only an identifier, and test values are outside the training range	Dropped
3	category_id and video_id fed as numbers to Linear Regression	Linear models assume ID 40 is "more" than ID 20, which is meaningless	Tree model, or one-hot encoding
4	LabelEncoder fitted separately on the test set	Test categories can get different numbers than in train	Fixed 0/1 columns built the same way for both
5	The user's history was ignored	Users repeat (about 3 rows each) and their scores are similar	Out-of-fold per-user mean and count
6	np.object, deprecated distplot and positional countplot	Fail or warn on current libraries	Updated plotting code
### 6. How to run
bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn jupyter
jupyter notebook Engagement_score_corrected.ipynb

Keep train.csv, test.csv and sample_submission.csv in the same folder as the notebook. Running all cells prints the validation scores and writes my_submission_improved.csv.

### 7. Repository structure
├── Engagement_score_corrected.ipynb   # final notebook, split into steps
├── engagement_model_corrected.py      # same pipeline as a plain script
├── train.csv
├── test.csv
├── sample_submission.csv
├── my_submission_improved.csv         # predictions for the test set
└── README.md

If you keep the first notebook (AMC_first_model.ipynb), move it to an old_version/ folder and mention that it contains the problems listed in section 5.

### 8. Future improvements
Tune the LightGBM settings with GridSearchCV or Optuna.
Add more user and video history features, such as the average score of each video and each category, or the user's average score per category.
Try other models (XGBoost, CatBoost) and blend them.
Add the official competition metric if it is not RMSE.
### 9. Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Seaborn, Jupyter Notebook.
