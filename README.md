# Women's Clothing Review Sentiment Classifier

A multiclass NLP project that predicts whether a customer review is
**Negative, Neutral or Positive**, deployed as a Streamlit web app.

**Live app:** https://review-sentiment-classifiergit-yhq2c99mhgrk7xdo2m5hqk.streamlit.app/

## Dataset
- Source: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
- 23,486 reviews; 22,634 remained after removing missing and duplicate reviews
- Input column: `Review Text`
- Target column: `Sentiment`, created from `Rating`
  (1-2 = Negative, 3 = Neutral, 4-5 = Positive)

## Method
1. Checked missing values and duplicates, then removed them
2. Cleaned text: lowercase, removed URLs/punctuation/digits and stop words
   (kept negations like "not")
3. Text representation: TF-IDF (unigrams + bigrams)
4. Trained Multinomial Naive Bayes, Logistic Regression and Linear SVM
5. Evaluated with accuracy, precision, recall, F1 and confusion matrix
6. Selected the best model by macro F1 and saved it with joblib

## Results
| Model | Accuracy | Macro F1 |
|---|---|---|
| Multinomial Naive Bayes | [fill] | [fill] |
| Logistic Regression | [fill] | [fill] |
| Linear SVM | [fill] | [fill] |

**Best model:** Logistic Regression. Neutral is the hardest class because
neutral reviews overlap with positive and negative ones.

![Confusion matrices](confusion_matrices.png)

## Files
- `NLP_Project.ipynb`: full code (preprocessing, training, evaluation)
- `app.py`: Streamlit app
- `best_model.pkl`, `tfidf_vectorizer.pkl`: saved model and vectorizer
- `requirements.txt`: libraries needed

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Author
Eshal Rashid, Business Data Analytics, Comsats University Islamabad, Lahore campus
