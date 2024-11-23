
# Chapter1: Exercises & Note 1:

In this chapter we have covered some of the most important concepts in Machine  Learning. In the next chapters we will dive deeper and write more code, but before we  do, make sure you know how to answer the following questions:

## 1.  How would you define Machine Learning?

### What Is Machine Learning?
1. Machine Learning is the science (and art) of programming computers so they can  learn from data.

2. Here is a slightly more general definition:
   [Machine Learning is the] field of study that gives computers the ability to learn  without being explicitly programmed.
   —Arthur Samuel, 1959

3. And a more engineering-oriented one:
   A computer program is said to learn from experience E with respect to some task T and some performance measure P, if its performance on T, as measured 
   by P, improves with experience E.
   —Tom Mitchell, 1997

**First Machine learning:  1990s:** it was the spam filter.
(it has actually learned so well that you seldom need to flag an email as spam any more).

**There are four major categories:**
1. Supervised learning.
2. Unsupervised learning.
3. Semi-supervised learning.
4. Reinforcement Learning.

**Here are some of the most important supervised learning algorithms (covered in this book):**

* k-Nearest Neighbors
* Linear Regression
* Logistic Regression
* Support Vector Machines (SVMs)
* Decision Trees and Random Forests
* Neural networks.

**Here are some of the most important unsupervised learning algorithms (most of  these are covered in Chapter 8 and Chapter 9):**
* Clustering 
  1. K-Means 
  1. DBSCAN
  1. Hierarchical Cluster Analysis (HCA)
* Anomaly detection and novelty detection 
  1. One-class SVM
  1. Isolation Forest
* Visualization and dimensionality reduction 
  1. Principal Component Analysis (PCA) 
  1. Kernel PCA
  1. Locally-Linear Embedding (LLE)
  1. t-distributed Stochastic Neighbor Embedding (t-SNE)
•  Association rule learning 
  1. Apriori
  1. Eclat


## 2.  Can you name four types of problems where it shines?

* Insufficient Quantity of Training Data
* Nonrepresentative Training Data
* Sampling bias
* Poor-Quality Data
* Irrelevant Features
* Overfitting the Training Data
* Underfitting the Training Data

**Insufficient Quantity of Training Data:**

For a toddler to learn what an apple is, all it takes is for you to point to an apple and say “apple” (possibly repeating this procedure a few times). Now the child is able to recognize apples in all sorts of colors and shapes. Genius.

Machine Learning is not quite there yet; it takes a lot of data for most Machine Learning algorithms to work properly. Even for very simple problems you typically need thousands of examples, and for complex problems such as image or speech recognition you may need millions of examples (unless you can reuse parts of an existing model).


**Nonrepresentative Training Data:**
In order to generalize well, it is crucial that your training data be representative of the new cases you want to generalize to. This is true whether you use instance-based  learning or model-based learning.

For example, the set of countries we used earlier for training the linear model was not perfectly representative; a few countries were missing. Figure 1-21 shows what the data looks like when you add the missing countries.

If you train a linear model on this data, you get the solid line, while the old model is represented by the dotted line. As you can see, not only does adding a few missing countries significantly alter the model, but it makes it clear that such a simple linear model is probably never going to work well. It seems that very rich countries are not happier than moderately rich countries (in fact they seem unhappier), and conversely some poor countries seem happier than many rich countries.

By using a nonrepresentative training set, we trained a model that is unlikely to make accurate predictions, especially for very poor and very rich countries.

It is crucial to use a training set that is representative of the cases you want to generalize to. This is often harder than it sounds: if the sample is too small, you will have sampling noise (i.e., nonrepresentative data as a result of chance), but even very large samples can be nonrepresentative if the sampling method is flawed. This is called sampling bias.

**Sampling bias:**
**Prompt:** describe sampling bias in machine learning

**ChatGPT said:**

Sampling bias in machine learning refers to a situation where the training data is not representative of the overall population or problem domain the model is meant to generalize to. This can lead to models that perform poorly on unseen or real-world data, as they may have learned patterns that are not universally applicable.

Causes of Sampling Bias
1. Underrepresentation: Certain groups or features are underrepresented in the dataset.
  * Example: A facial recognition system trained on data with predominantly lighter-skinned individuals may perform poorly on darker- skinned individuals.
1. Overrepresentation: Certain groups or features are overrepresented, causing the model to focus disproportionately on them.
		○ Example: Spam detection trained with a high percentage of spam emails may classify borderline cases as spam.
1. Selection Bias: The data is collected in a way that favors certain outcomes or populations.
		○ Example: Survey data collected online may exclude individuals without internet access.
1. Survivorship Bias: Focusing only on successful or available examples while ignoring others.
		○ Example: Analyzing only the best-performing startups might lead to skewed conclusions about success factors.
1. Temporal Bias: Data is collected during a specific period that does not reflect future conditions.
		○ Example: Stock price predictions based on a bullish market might fail in a bearish market.

**Effects of Sampling Bias**
* Reduced Model Accuracy: The model performs well on the training set but poorly on diverse real-world data.
* Unfair Outcomes: In applications like hiring or lending, sampling bias can lead to discriminatory practices.
* Misleading Insights: Incorrect conclusions may be drawn about relationships between features.

**Mitigation Strategies**
1. Diverse Data Collection: Ensure the dataset covers the full range of scenarios the model will encounter.
1. Resampling Techniques: Use oversampling, undersampling, or synthetic data generation to balance the dataset.
1. Stratified Sampling: Divide the population into strata and sample proportionally from each.
1. Bias Audits: Evaluate and test the model for fairness and performance across different subgroups.
1. Domain Expertise: Involve experts to validate the data collection process and ensure coverage.
1. Data Augmentation: Introduce variations to expand underrepresented categories in the dataset.


**Poor-Quality Data:**

It is often well worth the effort to spend time cleaning up your training data. The truth is, most data scientists spend a significant part of their time doing just that. For example:
* If some instances are clearly outliers, it may help to simply discard them or try to fix the errors manually.
* If some instances are missing a few features (e.g., 5% of your customers did not specify their age), you must decide whether you want to ignore this attribute altogether, ignore these instances, fill in the missing values (e.g., with the median age), or train one model with the feature and one model without it, and so on.

**Irrelevant Features**
A critical part of the success of a Machine Learning project is coming up with a good set of features to train on. This process, called feature engineering, involves:
* Feature selection: selecting the most useful features to train on among existing features.
* Feature extraction: combining existing features to produce a more useful one (as we saw earlier, dimensionality reduction algorithms can help).
* Creating new features by gathering new data.

**Overfitting the Training Data:**
**Overfitting**: it means that the model performs well on the training data, but it does not generalize well.

Overfitting happens when the model is too complex relative to the amount and noisiness of the training data. The possible solutions are:
* To simplify the model by selecting one with fewer parameters (e.g., a linear model rather than a high-degree polynomial model), by reducing the number of attributes in the training data or by constraining the model.
* To gather more training data.
* To reduce the noise in the training data (e.g., fix data errors and remove outliers).

**I can say that:** Overfitting happens when training data are not enough.

Constraining a model to make it simpler and reduce the risk of overfitting is called regularization.

Figure 1-23 shows three models: the dotted line represents the original model that was trained with a few countries missing, the dashed line is our second model trained with all countries, and the solid line is a linear model trained with the same data as the first model but with a regularization constraint. You can see that regularization forced the model to have a smaller slope, which fits a bit less the training data that the model was trained on, but actually allows it to generalize better to new examples.

**Underfitting the Training Data**
As you might guess, underfitting is the opposite of overfitting: it occurs when your model is too simple to learn the underlying structure of the data. For example, a linear model of life satisfaction is prone to underfit; reality is just more complex than the model, so its predictions are bound to be inaccurate, even on the training examples.

**The main options to fix this problem are:**
* Selecting a more powerful model, with more parameters
* Feeding better features to the learning algorithm (feature engineering)
* Reducing the constraints on the model (e.g., reducing the regularization hyperparameter)


## 3.  What is a labeled training set?

A labeled training set is a dataset used in supervised machine learning that contains both:
   1. Input data: Features or variables that describe the examples (e.g., images, text, numerical data, etc.).
   1. Labels: The corresponding target outputs or desired results for each example in the dataset.

These labels provide the "ground truth," allowing the machine learning model to learn the relationship between the input features and the outputs.
Example:

**Image Classification**
* Input data: Images of animals.
* Labels: Names of the animals (e.g., "cat," "dog," "bird").

**Regression Task**
* Input data: Characteristics of houses (e.g., size, number of bedrooms, location).
* Labels: The house price.

| Size (sq. ft)	| Bedrooms	| Location	| Price ($)
| ------------- | ------------- |------------- |------------- |
| 1200	| 3	| Suburban	| 250,000
| 2000	| 4	| Urban	| 450,000

**Why Is It Important?**

The labeled training set is essential for the learning process in supervised learning models because it allows the model to compare its predictions with the actual labels and adjust itself (through techniques like backpropagation in neural networks) to minimize errors.
Challenges in Creating Labeled Training Sets:

* Time and Cost: Labeling large datasets can be time-consuming and expensive, especially when it requires domain expertise (e.g., medical imaging, legal documents).
* Quality of Labels: Inaccurate or inconsistent labeling can lead to poor model performance.
* Scalability: Collecting and labeling data at scale is often a bottleneck.

**In Summary:**
A labeled training set forms the foundation of supervised machine learning tasks by providing the necessary guidance for a model to learn meaningful patterns and make accurate predictions.

**Notice:**

* Dataset samples better use the actual data that will be in production.
* Labeling must cover with space padding around the object/values, to lead better results.
* To overcome time consuming in labeling process, bellow the suggestion:
   * Training model on small labeling data set,
   * Generate labeling for all data using inference it by small model above.
   * Evaluation labeled data set. Resolve error on it. 

## 4.  What are the two most common supervised tasks?

**Types of Supervised Learning Tasks:**
1. **Classification**
   1. Definition: The task of predicting a discrete category or class label for each input.
   1. Examples:
      1. Spam email detection: "spam" or "not spam."
      1. Image classification: Identifying whether an image contains a "cat," "dog," or "bird."
      1. Disease diagnosis: Predicting "diabetic" or "non-diabetic" based on patient data.
1. **Regression**
   1. Definition: The task of predicting a continuous numerical value for each input.
   1. Examples:
       1. Predicting house prices based on size, location, and amenities.
       1. Forecasting stock prices or sales over time.
       1. Estimating the lifespan of a machine based on usage data.
1. **Ranking**
   1. Definition: The task of predicting an ordered list or priority based on input data.
   1. Examples:
      1. Search engine ranking: Determining the most relevant web pages for a query.
      1. Product recommendation: Ranking products based on user preferences.
      1. Predicting loan repayment risk and prioritizing clients.
1. **Sequence Labeling**
   1. Definition: The task of assigning a label to each element in a sequence.
   1. Examples:
   1. Part-of-speech tagging in natural language processing (e.g., tagging "run" as a verb or noun).
      1. Named entity recognition (e.g., identifying names of people, organizations, or locations in text).
      1. Bioinformatics: Labeling DNA sequences with functional annotations.
1. **Time Series Prediction**
   1. Definition: The task of forecasting future values based on historical time-dependent data.
   1. Examples:
      1. Weather forecasting based on past meteorological data.
      1. Demand prediction in supply chain management.
      1. Predicting energy consumption patterns.
1. **Multi-Label Classification**
   1. Definition: A task where each input may belong to multiple categories simultaneously.
   1. Examples:
      1. Movie genre prediction: A movie can be "comedy," "action," and "drama" simultaneously.
      1. Tagging posts on social media (e.g., #travel, #adventure).


## 5.  Can you name four common unsupervised tasks?

1. **Clustering**
   1. Definition: Grouping similar data points together based on their features without pre-assigned labels.
   1. Examples:
      1. Customer segmentation in marketing (e.g., grouping customers by purchasing behavior).
      1. Document clustering for organizing articles or research papers.
      1. Grouping species in ecological data based on characteristics.

1. **Dimensionality Reduction**
   1. Definition: Reducing the number of features (dimensions) in the dataset while retaining the most important information.
   1. Examples:
      1. Principal Component Analysis (PCA) for visualizing high-dimensional data in 2D or 3D.
      1. Reducing features in image datasets for computational efficiency.
      1. Data compression for large-scale datasets.

1. **Anomaly Detection**
   1. Definition: Identifying rare or unusual data points that do not fit the overall data distribution.
   1. Examples:
      1. Detecting fraudulent transactions in banking.
      1. Identifying defective items in manufacturing processes.
      1. Monitoring network traffic to detect cybersecurity threats.

1. **Association Rule Mining**
   1. Definition: Discovering relationships, patterns, or associations between items in large datasets.
   1. Examples:
      1. Market basket analysis (e.g., "Customers who buy bread are likely to buy butter").
      1. Recommender systems for e-commerce.
      1. Identifying co-occurrence patterns in medical diagnoses.

**Summary Table:**
| Task	| Goal	| Example
| ------------- | ------------- |------------- |
| Clustering	| Group similar items together	| Customer segmentation
| Dimensionality Reduction	| Simplify high-dimensional data	| PCA for visualization
| Anomaly Detection	| Identify unusual data points	| Fraud detection
| Association Rule Mining	| Discover relationships between items	| Market basket analysis



## 6.  What type of Machine Learning algorithm would you use to allow a robot to walk in various unknown terrains?

To enable a robot to walk in various unknown terrains, a Reinforcement Learning (RL) algorithm is the most suitable choice. RL is ideal for this task because it allows the robot to learn optimal actions by interacting with its environment, which is crucial when dealing with unpredictable and dynamic terrains.

## 7.  What type of algorithm would you use to segment your customers into multiple groups?

To segment customers into multiple groups, you would use a Clustering Algorithm, which is an unsupervised machine learning approach. These algorithms group customers based on similarities in their features, such as demographics, purchasing behavior, or browsing patterns, without requiring labeled data.

## 8.  Would you frame the problem of spam detection as a supervised learning problem or an unsupervised learning problem?

These criteria are not exclusive; you can combine them in any way you like. For example, a state-of-the-art spam filter may learn on the fly using a deep neural network model trained using examples of spam and ham; this makes it an online, model based, supervised learning system.

## 9.  What is an online learning system?

**Online learning**
In online learning, you train the system incrementally by feeding it data instances sequentially, either individually or by small groups called mini-batches. Each learning step is fast and cheap, so the system can learn about new data on the fly, as it arrives (see Figure 1-13).

Online learning is great for systems that receive data as a continuous flow (e.g., stock prices) and need to adapt to change rapidly or autonomously. It is also a good option if you have limited computing resources: 

## 10.  What is out-of-core learning?

Out-of-core learning is usually done offline (i.e., not on the live system), so online learning can be a confusing name. Think of it as incremental learning.

## 11.  What type of learning algorithm relies on a similarity measure to make predictions?

A k-Nearest Neighbors (k-NN) algorithm is an example of a supervised learning algorithm that relies on a similarity measure to make predictions. Here's how it works:

**k-Nearest Neighbors (k-NN) Algorithm**
* How It Works: k-NN makes predictions based on the similarity between the input (query point) and the existing training data. When a new data point is given, the algorithm:
      1. Measures the similarity (or distance) between the new point and all the points in the training set.
      1. Identifies the k nearest neighbors (i.e., the k most similar points).
      1. Makes a prediction based on the labels (for classification) or values (for regression) of these nearest neighbors.
* Similarity Measure: The algorithm typically uses a distance metric to quantify similarity, such as:
      1. Euclidean distance (most common for numerical data).
      1. Manhattan distance (also known as L1 distance).
      1. Cosine similarity (often used in text data).
* Prediction:
      1. Classification: The label assigned to the new point is determined by the majority class of its k nearest neighbors.
      1. Regression: The value assigned to the new point is the average (or weighted average) of the values of its k nearest neighbors.

**Other Algorithms That Rely on Similarity Measures:**
1. Support Vector Machines (SVM) with RBF Kernel:
      1. SVM can be extended with a Radial Basis Function (RBF) kernel to measure similarity in higher-dimensional spaces and classify data based on proximity to support vectors.
1. Nearest Centroid Classifier:
      1. This is a variation of k-NN where the class label of a point is determined by the closest class centroid (mean of points in that class).
1. Clustering Algorithms:
      1. K-Means or DBSCAN: These algorithms also rely on similarity (e.g., distance between points) to group similar data together.
1. Collaborative Filtering in Recommender Systems:
      1. In user-based or item-based collaborative filtering, similarity measures (like cosine similarity or Pearson correlation) are used to recommend products or services by finding similar users or items.

**Key Features of Algorithms Using Similarity:**
* Distance-Based: They rely heavily on a metric (like Euclidean distance) to compute similarity between data points.
* Instance-Based: Many of these algorithms don't require explicit model training; they memorize the training data and make predictions during inference by comparing new instances to stored data points.
* Adaptability: They can be flexible and work well for various types of data, such as numerical, categorical, or text, as long as a meaningful similarity measure is chosen.


## 12.  What is the difference between a model parameter and a learning algorithm’s hyperparameter?

**Key Differences:**
Aspect	Model Parameters	Hyperparameters
Definition	Learned values from data during training.	Predefined settings that control the learning process.
Role	Define the model and its predictions.	Control the behavior of the learning algorithm.
Learning Process	Learned automatically through optimization (e.g., gradient descent).	Set manually before training begins.
Examples	Weights in a neural network, coefficients in linear regression.	Learning rate, number of trees in a random forest, number of epochs.
Optimization	Optimized through the model's training.	Optimized through techniques like grid search, random search, or Bayesian optimization.

**Summary:**
* Model parameters are the internal variables that a model adjusts during training to learn the data patterns (e.g., weights in a neural network).
* Hyperparameters are external settings that control the learning process and must be set before training begins (e.g., learning rate, number of trees in a random forest).

## 13.  What do model-based learning algorithms search for? What is the most common strategy they use to succeed? How do they make predictions?

* What They Search For: Model-based algorithms search for a representation of the data distribution or the model of the environment that allows them to generalize well and make accurate predictions or decisions.
* Common Strategy: The most common strategy used is optimization (minimizing loss or maximizing rewards), with techniques like gradient descent in supervised learning and value iteration or policy optimization in reinforcement learning. Regularization and exploration are also important strategies.
* Prediction Process: Once trained, the model makes predictions by using its learned parameters to generate outputs based on input data (supervised) or by simulating future states and rewards (reinforcement learning).


## 14.  Can you name four of the main challenges in Machine Learning?

1. **Insufficient Quantity of Training Data**
Machine Learning takes a lot of data for most Machine Learning algorithms to work properly. Even for very simple problems you typically need thousands of examples, and for complex problems such as image or speech recognition you may need millions of examples (unless you can reuse parts of an existing model).
1. **Nonrepresentative Training Data**
In order to generalize well, it is crucial that your training data be representative of the new cases you want to generalize to.
It is crucial to use a training set that is representative of the cases you want to generalize to. This is often harder than it sounds: if the sample is too small, you will have sampling noise (i.e., nonrepresentative data as a result of chance), but even very large samples can be nonrepresentative if the sampling method is flawed. This is called sampling bias.
1. **Poor-Quality Data**
  Obviously, if your training data is full of errors, outliers, and noise (e.g., due to poor quality measurements), it will make it harder for the system to detect the underlying patterns, so your system is less likely to perform well. 
   It is often well worth the effort to spend time cleaning up your training data. The truth is, most data scientists spend a significant part of their time doing just that.
1. **Irrelevant Features:**
A critical part of the success of a Machine Learning project is coming up with a good set of features to train on. This process, called feature engineering, involves:
   1. Feature selection: selecting the most useful features to train on among existing features.
   1. Feature extraction: combining existing features to produce a more useful one (as we saw earlier, dimensionality reduction algorithms can help).
   1. Creating new features by gathering new data.
1. **Overfitting the Training Data (less data)**
Overfitting happens when the model is too complex relative to the amount and noisiness of the training data. 
1. **The possible solutions are:**
   1. To simplify the model by selecting one with fewer parameters (e.g., a linear model rather than a high-degree polynomial model), by reducing the number of attributes in the training data or by constraining the model
   1. To gather more training data
   1. To reduce the noise in the training data (e.g., fix data errors and remove outliers)
1. **Underfitting the Training Data**
As you might guess, underfitting is the opposite of overfitting: it occurs when your model is too simple to learn the underlying structure of the data. For example, a linear model of life satisfaction is prone to underfit; reality is just more complex than the model, so its predictions are bound to be inaccurate, even on the training examples.
1. **The main options to fix this problem are:**
   1. Selecting a more powerful model, with more parameters
   1. Feeding better features to the learning algorithm (feature engineering)
   1. Reducing the constraints on the model (e.g., reducing the regularization hyperparameter)

## 15.  If your model performs great on the training data but generalizes poorly to new instances, what is happening? Can you name three possible solutions?

When your model performs well on the training data but generalizes poorly to new instances, it is a classic case of overfitting. Overfitting occurs when the model becomes too complex and learns not only the underlying patterns in the training data but also the noise or irrelevant details. As a result, the model performs excellently on the training data but fails to generalize to unseen data because it has essentially memorized the training set rather than learning generalizable patterns.

**Possible Solutions to Overfitting:**

1. Regularization:
      1. What it is: Regularization techniques add a penalty to the model’s complexity to prevent overfitting. By discouraging overly complex models, they help improve generalization.
      1. Common Regularization Methods:
          1. L1 Regularization (Lasso): Adds a penalty equal to the absolute value of the coefficients to the loss function, which can lead to sparse models by pushing some weights to zero.
          1. L2 Regularization (Ridge): Adds a penalty equal to the square of the coefficients, which prevents large weights and smooths the model.
          1. Elastic Net: A combination of L1 and L2 regularization.
      1. How it helps: Regularization reduces model complexity, preventing it from fitting noise in the training data, and improves the model’s ability to generalize to new data.

1. Cross-Validation:
      1. What it is: Cross-validation is a technique used to assess the performance of a model on different subsets of the data. The most common method is k-fold cross-validation, where the data is split into kkk subsets, and the model is trained on k−1k-1k−1 subsets and tested on the remaining subset. This process is repeated for each subset.
      1. How it helps: Cross-validation ensures that the model’s performance is evaluated on different data splits, providing a more reliable estimate of its ability to generalize to new data. It also helps detect overfitting by showing whether the model's performance on validation data differs significantly from its performance on training data.
	
1. Reduce Model Complexity (Simplify the Model):
      1. What it is: A complex model (e.g., deep neural networks with many layers, high-degree polynomial regression) is more likely to overfit. Reducing model complexity can involve:
         1. Using a simpler model (e.g., fewer features or parameters).
         1. Reducing the depth of decision trees or the number of layers in neural networks.
         1. Using techniques like pruning in decision trees to remove unnecessary branches.
      1. How it helps: A simpler model is less likely to overfit because it has fewer opportunities to learn noise or irrelevant patterns from the training data.

**Additional Solutions:**
   1. Early Stopping (for neural networks): This involves monitoring the model’s performance on the validation set during training and stopping the training process when performance starts to degrade, preventing the model from learning noise in the later stages of training.
   1. Increase Training Data: Providing more data for the model to learn from helps reduce overfitting by giving the model a broader range of examples to generalize from, making it less likely to memorize specific instances.
   1. Dropout (for neural networks): Dropout is a regularization technique where, during training, random neurons are "dropped" or set to zero to prevent the model from becoming too reliant on any single feature or neuron.

**Summary:**
Overfitting happens when a model learns the noise in the training data rather than generalizing well. To mitigate overfitting, you can:
1. Use regularization to constrain the model.
1. Apply cross-validation to evaluate the model’s performance more reliably.
1. Simplify the model by reducing its complexity.


## 16.  What is a test set and why would you want to use it?

A test set is a subset of your dataset that is not used during the training of the model. It is reserved specifically for evaluating the final performance of the trained model. After the model has been trained on the training set and potentially validated through cross-validation or a validation set, the test set serves as a way to assess how well the model generalizes to new, unseen data.

**Why Use a Test Set?**
1. **Evaluate Generalization Ability:**
   1. The test set helps you determine how well the model can make predictions on data that it has never seen before. This is important because a model that performs well on the training data but poorly on the test set is likely overfitting, i.e., it has memorized the training data but cannot generalize to new data.
1. **Unbiased Performance Measurement:**
   1. The test set serves as an unbiased measure of model performance. Since the model has not seen the test data during training or hyperparameter tuning, it provides a more accurate assessment of how the model is likely to perform in real-world scenarios, where it will encounter new data.
1. **Hyperparameter Tuning:**
   1. The test set should only be used once you are completely done with training and hyperparameter tuning. Using the test set for tuning decisions would lead to data leakage and can cause overly optimistic performance estimates. It must remain untouched during the training process to serve as a true evaluation benchmark.
1. **Assess Overfitting and Underfitting:**
   1. By comparing the model’s performance on the test set with its performance on the training set, you can identify if your model is overfitting (great performance on the training set, poor on the test set) or underfitting (poor performance on both the training and test sets).

**Typical Data Split:**
   1. Training Set: Typically, 60%-80% of the data, used to train the model.
   1. Validation Set: Often 10%-20%, used to tune hyperparameters and select the best model during training.
   1. Test Set: Typically 10%-20%, reserved for final evaluation once the model is fully trained.

**Notice:**

It is common to use 80% of the data for training and hold out 20% for testing. However, this depends on the size of the dataset: if it contains 10 million instances, then holding out 1% means your test set will contain 100,000 instances: that’s probably more than enough to get a good estimate of the generalization error.

## 17.  What is the purpose of a validation set?

The validation set serves a critical role in the model development process by helping to tune hyperparameters and assess the model's performance during training. It is a subset of the dataset that is separate from both the training set and the test set, and it is used during the training process to guide model selection and prevent overfitting.

- [ ] ## 18.  What can go wrong if you tune hyperparameters using the test set?

- [ ] ## 19.  What is repeated cross-validation and why would you prefer it to using a single validation set?


