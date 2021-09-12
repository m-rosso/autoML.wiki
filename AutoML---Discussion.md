Supervised machine learning applies statistical and mathematical techniques to historical data in order to discover patterns for solving a predictive modeling task. The development and maintenance of machine learning applications should follow a pipeline that starts with domain knowledge, so the problem and objectives can be correctly defined. But usually most time is spent creating codes and gathering data so it can be processed in such a way that a model is finally trained and got ready to be deployed into production.

The empirical stages of a **machine learning pipeline** require not only time for development and test, but also some expertise with coding languages, statistical and mathematical procedures, and technologies of data processing (transformations, learning algorithms, and so on). *Automated Machine Learning (AutoML)* is the process under which the choice and setting of components for the machine learning pipeline become automatically defined as some performance metrics are optimized, or another predefined constraints are satisfied. This automation means that minimal human intervention is required for these stages of the pipeline.

The development of pipelines for ML applications consists of the choice and setting of their components, and this choice relies on the optimization of some performance (or even operational) metrics. Optimizing a metric of reference implies that the successive definition of components and their parameters is done in order to maximize/minimize some function of the predictions conditional on the true labels. Not just that, the selection of the best constructed pipeline, or the definition of weights in a stack of pipelines, also depends on the optimization of some objective function.

As the figure below illustrates, AutoML tools can provide automation of data cleaning, feature engineering, inputs construction (from data pre-processing with all transformations needed to feature extraction, learning and selection) and data modeling (hyper-parameters tuning, model selection, training and validation). Note that this machine learning pipeline refers to the data pipeline that applies for model training, while data pipeline or production ends when input data is prepared and ready to feed the trained model. Besides, model deployment and monitoring can also be automated, although these stages belong to Machine Learning Operations (MLOps) framework.

![ml_pipeline](https://raw.githubusercontent.com/m-rosso/autoML/main/ml_pipeline.jpeg)

Description of and discussion on the components of machine learning pipelines are left for another circumstance, but one important point should be present here: when developing a ML pipeline, one can either keep a unified set of data preparation procedures and only explore distinct learning algorithms, or one can test combinations of different data preparation procedures with different learning algorithms, so the stages previous to data modeling are not unique across the collection of tested pipelines. In the second scenario, the reference to a "model" can be ambiguous, since it may refer both to a specific trained learning algorithm or to the complete pipeline.

Another aspect that should be discussed briefly is the ordering for the sequence *transformations*, *features extraction and learning*, *features selection/dimensionality reduction*. The order suggested by the figure above can be replaced by some appealing alternatives, such as: i) features selection, then features extraction and learning, and finally data transformations; ii) data transformations, features selection, and then features extraction and learning; iii) procedures like features extraction, selection, matrix decomposition, and then data transformations (as implemented by Auto-sklearn); iv) data transformations and dimensionality reduction in parallel, and finally features selection (as implemented by TPOT).

The sequence of procedures in a ML pipeline can be slightly modified from that in the figure by implementing some fine tuning of hyperparameters after model selection. This can help improving performance without excessively increasing computational time and complexity. Moreover, it is possible to first optimize hyperparameters, and only then select features (as implemented by MLJAR).

Finally, implicit in the figure is the required choice, during the hyperparameters optimization, among the use of the selected features or the entire collection of variables , or even the implementation of features selection at each iteration of K-folds (or other validation strategy). *Irrespective of the choice, it is crucial that the definition of whichever parameter in the ML pipeline does not rely on the entire training data at once*, reason why a validation strategy is so important.

Even though all the above mentioned stages can be automated, different AutoML tools cover different combinations of these procedures. Another crucial point is that the [goal of AutoML depends on its user](https://www.kdnuggets.com/2021/05/next-generation-automl-frameworks.html), which brings into consideration aspects other than predictive performance of final pipeline and model: usability, data understanding, interpretability of predictions, explainability both of models and the AutoML process, all of them matter for machine learning users.

-------------
#### Selected tools

Understanding the scope of AutoML, and given its possibilities of implementation, we discuss here main tools for automating the machine learning pipeline (all available for Python). They were selected after the reading of multiple web articles on the topic, and the complete list of [references](#references)<a href='#references'></a> can be found by the end of this document. The selection of tools was guided by two criteria: first, the most cited libraries were picked given their popularity and claimed advantages (as mentioned below); second, another collection of tools were selected as a consequence of some interesting features.

Libraries selected for their spread usage are:
* [Auto-sklearn](https://automl.github.io/auto-sklearn/master/).
* [TPOT](https://epistasislab.github.io/tpot/).
* [Hyperopt](https://hyperopt.github.io/hyperopt-sklearn/).
* [AutoKeras](https://autokeras.com/).

Another three tools were mentioned to have attributes that justify their exploration:
* [MLJAR](https://mljar.com/): has different modules according to the objective of the user.
* [PyCaret](https://pycaret.org/): the [article](https://towardsdatascience.com/automated-machine-learning-using-pycaret-4bb90ab3e2c7) discussing it emphasized its very simple use.
* [MLBox](https://mlbox.readthedocs.io/en/latest/): handles concept drift and returns ML interpretability.

In the sequence, each one of these alternatives are going to be presented and discussed in detail. Main points to pay attention at each tool are advantages and disadvantages, most adequate contexts for using it, and stages of machine learning pipeline subject to optimization.

--------------
#### Auto-sklearn

Auto-sklearn is constructed upon [scikit-learn](https://scikit-learn.org/) Python library for ML. Consequently, one of its advantages is the simple usage, since it requires the initialization of an object from which fit and predict methods are executed making use of provided data. As the authors of the tool mention, **Bayesian optimization** is applied for choosing among the best alternatives of inputs construction, for hyperparameters tuning and for model selection. In fact, not only one model is chosen, but an ensemble of the best K models is returned after the search process. The above discussion on what is understood by a "*machine learning model*" is important for Auto-sklearn: when searching across different ML pipelines, also the data preparation procedures vary, and not only the learning algorithm, so the stages before the data modeling are not unique for the different tested pipelines. Therefore, an ensemble of the best models imply that different pipelines are applied to the same data, and their outputs are combined to generate the final predictions.

Focusing on how Auto-sklearn produces a pipeline, the basis of its procedure relies on [Caruana et al (2004)](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf), the same approach of MLJAR AutoML. Consequently, after an ensemble of models is produced, an optimization algorithm takes place in order to define the best weights for all constructed pipelines. If K-folds CV is the validation strategy, then out-of-sample predictions for each pipeline are combined to choose the weights in the stack.

The complexity of the search process consists of the most important set of arguments when initializing the classification or regression AutoML object. Below, we find the Auto-sklearn functioning in more detail, given by the main aspects of the [Auto-sklearn API](https://automl.github.io/auto-sklearn/master/api.html). Finally, the setup demands the installment of requirements by passing *curl https://raw.githubusercontent.com/automl/auto-sklearn/master/requirements.txt | xargs -n 1 -L 1 pip3 install*, followed by *pip install auto-sklearn*.

**Main parameters:** below we find the most important Auto-sklearn initialization parameters for classification (slightly changes are expected for other tasks). Although many more can contribute to achieve good results, these are the arguments most likely to impact the user experience:
* **Complexity of the search space:** these parameters control the complexity of the search, mainly by the definition of constraints for the time that the algorithm has to find the best ML pipeline.
    * *time_left_for_this_task:* time (seconds) for searching the best ML pipeline. The higher it is, the higher the chance of finding a model with great performance.
    * *per_run_time_limit:* time constraint (seconds) for training each model. More flexibility is reached by increasing the time available for training each model in the ensemble.
    * *memory_limit:* memory constraint (megabytes) for each trained model.


* **Model estimation:** these parameters make more flexible the model estimation procedures.
    * Parameters for controlling the ensemble size:
        * *ensemble_size:* number of models for the final ensemble that should be constructed.
        * *ensemble_nbest:* from the complete collection of tested models, defines the number that ultimately configure an ensemble.
        * *max_models_on_disc:* maximum number of models that can be kept on disc. Also controls the size of the final ensemble.
   
    * Parameters for defining the covered components of a ML pipeline:
        * *include_estimators* and *exclude_estimators:* collection of ML algorithms to include into and exclude from the search.
        * *include_preprocessors* and *exclude_preprocessors:* collection of data preprocessing procedures to include into and exclude from the search.
    
    * Parameters of the validation strategy:
        * *resampling_strategy:* procedure to more adequately choose parameters and models.
        * *resampling_strategy_arguments*: arguments for the chosen validation strategy.
        * *metric:* performance metric for choosing the best models.
        * *scoring_functions:* performance metrics that should be calculated during the search.


* **Computation parameters:**
    * *n_jobs:* number of jobs to run in parallel.

**Main methods and attributes:** once the Auto-sklearn object has been initialized, fit and predict can be implemented to transform data into useful information. Besides, metadata concerning the search process, tested and selected ML pipelines can also be accessed.
* **Model estimation and application:**
    * *fit():* as inputs and outputs are passed as arguments, machine learning models are optimized and then constitute an ensemble using the best models.
    * *predict() and predict_proba():* combine passed inputs with the final model that is trained to generate predictions (*predict_proba* is used for predicting probabilities).
    * *refit():* uses the configured final model to re-estimate using inputs and outputs that are passed as arguments.


* **Search process:**
    * *sprint_statistics():* returns statistics related with the search across multiple alternatives of ML pipeline, such as the number of tested, sucessful and failed models, and so on. 


* **ML pipelines:**
    * *cv_results_:* attribute that returns a dictionary easily converted into a dataframe whose rows are pipelines and columns are their components (inputs construction procedures and parameters, ML algorithms and hyperparameters) and additional information (status of the pipeline, budget time, and so on).
    * *get_models_with_weights():* returns the list with the constructed and selected ML pipelines together with their weights in the ensemble.
    * *leaderboard():* returns statistics concerning each of the selected ML pipelines.

**Alternatives for the pipeline components under optimization:** by describing the possible methods (and their parameters) of data preparation and data modeling, we can get to know both how Auto-sklearn operates and which ML components are subject to optimization, either for understanding or controlling during the initialization. The information presented below come from the [source paper](https://papers.nips.cc/paper/2015/hash/11d0e6287202fced83f79975ec59a3a6-Abstract.html), thus it may have suffered some slight changes across the time.
* **Data preparation procedures:** authors of Auto-sklearn divide the preparation of data for training into two main procedures:
    * [*Feature preprocessing*](https://github.com/automl/auto-sklearn/tree/master/autosklearn/pipeline/components/feature_preprocessing): refers to transformations that not just modify the values of features, but actually create new variables or select among all available options. As the authors mention in the paper, one (or none) method of the following categories are selected to compose a pipeline: features selection (such as variance thresholding), kernel approximation (such as Nystroem sampling), matrix decomposition (such as PCA), embeddings, feature clustering (feature agglomeration), polynomial transformation, and supervised features selection (based on regularized SVMs, for instance).

    * [*Data preprocessing*](https://github.com/automl/auto-sklearn/tree/master/autosklearn/pipeline/components/data_preprocessing): whenever they apply, the following data transformations are implemented: rescaling of the inputs (numerical features), imputation of missing values (numerical features), one-hot encoding (categorical features), balancing of the response variable.


* **Machine learning algorithms and hyperparameters:**
    * Both [classifiers](https://github.com/automl/auto-sklearn/tree/master/autosklearn/pipeline/components/classification) and [regressors](https://github.com/automl/auto-sklearn/tree/master/autosklearn/pipeline/components/regression) follow the same categories of algorithms: general linear models (such as linear classification), support vector machines, discriminant analysis (LDA and QDA), KNN, naive Bayes, decision trees, and ensembles (such as gradient boosted trees).
    * Below, we find the collection of hyperparameters under optimization for some of the classification algorithms explored by Auto-sklearn:
        * [KNN](https://github.com/automl/auto-sklearn/blob/master/autosklearn/pipeline/components/classification/k_nearest_neighbors.py): number of neighbors (*n_neighbors*), type of weighting for the instances within the neighborhood (*weights*), parameter for the Minkowski metric that calculates distances (*p*).
        * [Random forest](https://github.com/automl/auto-sklearn/blob/master/autosklearn/pipeline/components/classification/random_forest.py): function that evaluates the quality of splits (*criterion*), maximum number of features considered at each split (*max_features*), minimum number of instances to generate a split (*min_samples_split*), minimum number of instances in terminal leaves (*min_samples_leaf*), whether to produce samples with replacement when constructing trees (*bootstrap*).
        * [Gradient boosting classifier](https://github.com/automl/auto-sklearn/blob/master/autosklearn/pipeline/components/classification/gradient_boosting.py): learning rate (*learning_rate*), minimum number of instances in terminal leaves (*min_samples_leaf*), maximum number of terminal nodes in each constructed tree (*max_leaf_nodes*), regularization parameter (*l2_regularization*), whether to implement early stopping (*early_stop*), parameter of patience for early stopping (*n_iter_no_change*), fraction of data for validation during early stopping (*validation_fraction*).
        * [SVM](https://github.com/automl/auto-sklearn/blob/master/autosklearn/pipeline/components/classification/libsvm_svc.py): regularization parameter (*C*), type of kernel (*kernel*), degree for polynomial extension (*degree*), kernel coefficient (*gamma*), linear coefficient (*coef0*), whether to use the shrinking heuristic (*shrinking*), tolerance for stopping estimation (*tol*).

**Advantages:**
* Strong theoretical foundation and robust optimization procedure.
* Simple initialization and use.
* Nice assessment of results.
* Good control of the space of pipelines to be explored.
* Paper of reference that presents and discusses the structure of the tool.

**Disadvantages:**
* Confuse compreheension of the components of constructed pipelines.
* No visualization of results.
* Restricted to scikit-learn methods.
* Necessary to save the constructed pipeline using [pickle](https://docs.python.org/3/library/pickle.html).
* Setup of the tool may be problematic (even that it is straightforward using Google Colab).

**Useful links:**
* [Documentation](https://automl.github.io/auto-sklearn/master/).
* [Github page](https://github.com/automl/auto-sklearn).
* [Source paper](https://papers.nips.cc/paper/2015/hash/11d0e6287202fced83f79975ec59a3a6-Abstract.html).

------------------
#### TPOT

TPOT stands for *Tree-based Pipeline Optimization Tool*, and this name suggests how its optimization procedure occurs. An evolutionary algorithm is ran in top of a tree-based representation of a machine learning pipeline. Similarly to Auto-sklearn, TPOT optimizes both inputs construction and data modeling (hyperparameters tuning and model selection), where the transformers and estimators are mainly derived from scikit-learn library. Another similarity with Auto-sklearn relies on the simple usage of TPOT, which also requires the initialization of an AutoML object, followed by the execution of a fit method. A difference from Auto-sklearn relies on the fact that only one pipeline is selected among all the tested alternatives.

TPOT constructs a pipeline based on a *genetic optimization algorithm* that takes data preparation and data modeling methods as primitives to construct a pipeline following a tree-based structure, so the constructed pipeline can have a relatively arbitrary format. The genetic programming randomly creates a collection of pipelines upon the available primitives, after which some of the best among them are selected to be further improved across successive generations of pipelines. Each generation inherits from the previous one, as its pipelines are modified by the adding or removing of primitives.

In addition to the simple usage, TPOT has another advantage concerning its output after the search has been completed: a Python file can be exported containing codes for executing the selected pipeline. The complexity of the search is also controlled through arguments during the initialization, but now they refer to the evolutionary search. From the complete collection of initialization parameters, methods and attributes found in the [TPOT API](https://epistasislab.github.io/tpot/api/), the main aspects for implementing this tool as an AutoML solution are discussed below. The setup is pretty straightforward: just execute *pip install tpot* and import the library and any necessary classes or functions.

**Main parameters:** below we find the most important initialization parameters for the optimization of a classification pipeline. Again, there are three types of parameters: those who regulate the complexity of the search, parameters that give some control over the model estimation and 
* **Complexity of the search space:**
    * *generations:* number of iterations for the pipeline optimization process.
    * *population_size:* number of elements to be search over during each iteration.
    * *offspring_size:* number of offspring to produce in each genetic programming generation. The total number of tested pipelines is given by *generations*\**offspring_size* + *population_size*.
    * *max_time_mins:* time budget (minutes) for the algorithm to finally select the best pipeline.
    * *max_eval_time_mins:*: time budget (minutes) for each tested pipeline.
    * *config_dict:* this parameter allows the definition of which procedures and parameters of data preparation and modeling can be tested during the search.
    * *early_stop:* number of generations with no improvement after which the search should stop.


* **Model estimation:**
    * *cv:* cross-validation strategy for assessing tested pipelines.
    * *scoring:* performance metric optimized during the search.
    * *subsample:* random fraction of training data used at each iteration.


* **Computation parameters:**
    * *n_jobs:* number of processes to use in parallel.

**Main methods and attributes:** TPOT provides a short, but efficient collection of attributes for assessing the constructed ML pipelines and the selected one.
* **Model estimation and application:**
    * *fit():* as inputs and outputs are passed as arguments, machine learning pipelines are tested and then the best one is chosen and refitted using the entire training data.
    * *predict() and predict_proba():* combine passed inputs with the final pipeline to generate predictions (*predict_proba* is used for predicting probabilities).
    * *score():* directly returns the performance metric of reference evaluated on passed data.
    * *export():* export the optimized pipeline as Python code.


* **ML pipelines:**
    * *fitted_pipeline_:* scikit-learn object of the selected pipeline.
    * *pareto_front_fitted_pipelines_:* dictionary with the Pareto-efficient pipelines tested during the search. This efficiency refers to the trade-off between pipeline complexity (number of steps in the pipeline) and the predictive performance of the pipeline.
    * *evaluated_individuals_:* dictionary with the pipelines tested during the search.

**Alternatives for the pipeline components under optimization:** also the authors of TPOT distguish among three collections of methods that sequentially process data so that models are fitted to learn how to predict a response from input variables. Again, the below presented ML pipeline components and their alternatives explored during the search are found in the [source paper](http://proceedings.mlr.press/v64/olson_tpot_2016.pdf).
* **Data preparation procedures:**
    * *Feature preprocessing operators:* transform values of variables by modifying the scale, producing polynomial terms, reducing the dimensionality (PCA), and so on.
    * *Feature selection operators:* reduce the number of columns in the dataset by selection the most promising features (according to some predefined criteria).


* **Machine learning algorithms and hyperparameters:**
    * *Supervised classification operators:* mainly algorithms from scikit-learn (plus XGBoost and neural networks, for instance), these operators implement the classification as parameters are learnt from the data. The available algorithms range from logistic regression and KNN to decision trees and random forest.
    * Now, we check on the hyperparameters under optimization for some of the main classification algorithms (references [1](https://github.com/EpistasisLab/tpot/blob/master/tpot/config/classifier.py) and [2](https://github.com/EpistasisLab/tpot/blob/master/tpot/config/classifier_nn.py)):
        * Logistic regression: type of regularization (*penalty*), regularization parameter (*C*), dual or primal formulation of the optimization problem (*dual*).
        * Linear SVM: type of regularization (*penalty*), loss function (*loss*), dual or primal formulation of the optimization problem (*dual*), tolerance for stopping estimation (*tol*), regularization parameter (*C*).
        * Random forest: function that evaluates the quality of splits (*criterion*), maximum number of features considered at each split (*max_features*), minimum number of instances to generate a split (*min_samples_split*), minimum number of instances in terminal leaves (*min_samples_leaf*), whether to produce samples with replacement when constructing trees (*bootstrap*).
        * Gradient boosting classifier: learning rate (*learning_rate*), minimum number of instances in terminal leaves (*min_samples_leaf*), minimum number of instances to generate a split (*min_samples_split*), maximum depth of trees (*max_depth*), fraction of training instances used to produce each estimator (*subsample*), maximum number of features considered at each split (*max_features*).
        * XGBoost: learning rate (*learning_rate*), fraction of training instances used to produce each estimator (*subsample*), maximum depth of trees (*max_depth*), *min_child_weight*.
        * PyTorch: learning rate (*learning_rate*), batch size (*batch_size*), number of epochs (*num_epochs*), weight decay for the learning (*weight_decay*).

**Advantages:**
* Strong theoretical foundation and robust optimization procedure.
* Simple initialization and use.
* Diverse collection of available methods (not restricted to scikit-learn).
* Control of the space of pipelines to be explored.
* Paper of reference that presents and discusses the structure of the tool.

**Disadvantages:**
* Weak assessment of results.
* No visualization of results.
* No immediate way to save the constructed pipeline (pickle has failed to produce an object during the empirical tests).

**Useful links:**
* [Documentation](https://epistasislab.github.io/tpot/).
* [Github page](https://github.com/EpistasisLab/tpot).
* [Source paper](http://proceedings.mlr.press/v64/olson_tpot_2016.pdf).

-------------
#### MLJAR

This AutoML tool is maybe less known than the three previous libraries. But it has the great advantage of bringing more [control](https://www.kdnuggets.com/2021/05/next-generation-automl-frameworks.html) over the objectives for the ML pipeline construction, which again covers from data preparation to model selection. The central idea of MLJAR is that the purpose of the AutoML framework should vary according with its user, as performance optimization may not be the only reason for automatically constructing a ML pipeline: interpretability/explainability, data insights and quick response time can be even more important than accurate predictions for some users. This is provided by MLJAR through an initialization argument for the AutoML called *mode*.

Currently, MLJAR supports four different modes: i) *explain*: adequate for producing a pipeline whose main objective is to give insights about the empirical subject at hand, so it focus on producing explanations about individual predictions and does not optimize hyperparameters of the trained models; ii) *perform:* even though it tries to optimize model performance, more weight is put to the time response of individual predictions at production; iii) *compete:* this mode gives more importance to the predictive performance of developed pipelines, so it optimizes several distinct parameters and procedures of data preparation and modeling; iv) *optuna:* it uses [Optuna](https://optuna.org/) framework for hyperparameters optimization, thus it is expected to return models that are even more tuned, at the cost of a higher search time.

Another interesting functionality of MLJAR is its automatic documentation of the developed pipeline. In addition to the [project website](https://mljar.com/), the [MLJAR API](https://supervised.mljar.com/api/) is also a crucial resource for the best use of this tool, where the most important components of that API is reproduced next. The setup requires only the execution of the command line *pip install mljar-supervised*.

**Main parameters:** even that more control over the estimation is possible, only the most important parameters for a general AutoML application are presented in the list below.
* **Complexity of the search space:**
    * *mode:* modes for the AutoML implementation. The following alternatives are available: *Explain*, *Perform*, *Compete*, and *Optuna*. If *Compete* or *Optuna* are chosen, then the search space will be more complex than the two other alternatives.
    * *total_time_limit:* time budget (seconds) for the search.
    * *model_time_limit:* time budget (seconds) for each developed model.
    * *Time budget (seconds) for the Optuna hyperparameters tuning:* time budget (seconds) for the Optuna hyperparameters tuning.


* **Model estimation:**
    * *algorithms:* list of algorithms that should be constructed.
    * *train_ensemble:* whether an ensemble of models should be constructed from the collection of tested models.
    * *stack_models:* whether a stack of models should be constructed from the collection of tested models.
    * *eval_metric:* performance metric that should be optimized during the search.
    * *validation_strategy:* dictionary with the validation strategy and its parameters.
    * *explain_level:* level of explanations to produced for the final model.


* **Computation parameters:**
    * *results_path:* path to the folder where outcomes should be placed.
    * *n_jobs:* number of processes to use in parallel.


**Main methods and attributes:** MLJAR has several methods and attributes for assessing the outcomes of the ML pipeline search. However, the most important is *report*. Additionally, multiple files concerning the ML pipeline construction are saved after the search, such as: a README file with visualizations describing each trained model and presenting performance metrics for them, besides of the description of the procedures conducted during the training (from preprocessing to modeling), the same information for the ensemble/stack of models, and finally the description of the training data.
* **Model estimation and application:**
    * *fit():* as inputs and outputs are passed as arguments, machine learning pipelines are tested, and then either the best one is chosen and refitted using the entire training data, or an ensemble/stack of models is built.
    * *predict() and predict_proba():* combine passed inputs with the final model to generate predictions (*predict_proba* is used for predicting probabilities).
    * *score():* returns the accuracy evaluated on passed data.


* **ML pipelines:**
    * *get_leaderboard()*: dataframe with tested models and some basic statistics concerning their estimation.
    * *report():* returns information about tested models and the best one.

**Alternatives for the pipeline components under optimization:** differently from Auto-sklearn and TPOT, each trained model shares the same data preparation steps, so that the only difference among tested pipelines refers to the learning algorithm used. Once the preprocessing is done (procedures mentioned below whenever possible), simple algorithms (baseline - average of response -, decision tree, linear model) and default algorithms are trained (algorithms mentioned below using default values for hyperparameters). Then, hyperparameter optimization takes place, which is followed by two possible features extraction ([*golden features*](https://supervised.mljar.com/features/golden_features/) method) and [selection](https://supervised.mljar.com/features/features_selection/) approaches. Finally, models are fine tuned and an ensemble/stack of models is developed.
* **Data preparation procedures:**
    * The [data preprocessing](https://github.com/mljar/mljar-supervised/tree/master/supervised/preprocessing) procedures consist of the scaling of numerical variables, the imputation of missings, and the transformation of categorical, datetime and textual variables.


* **Machine learning algorithms and hyperparameters:**
    * MLJAR makes available most of the major [supervised learning algorithms](https://github.com/mljar/mljar-supervised/tree/master/supervised/algorithms) for testing throughout the search. From sklearn logistic regression to gradient boosted models of LightGBM, XGBoost and CatBoost, MLJAR pipelines can even make use of neural networks for the predictive task.
    * Now we find the [hyperparameters](https://supervised.mljar.com/features/algorithms/) under optimization for some of the learning algorithms covered by MLJAR:
        * Decision tree: function that evaluates the quality of splits (*criterion*), maximum depth of trees (*max_depth*).
        * Random forest: function that evaluates the quality of splits (*criterion*), maximum depth of trees (*max_depth*), maximum number of features considered at each split (*max_features*), minimum number of instances to generate a split (*min_samples_split*).
        * XGBoost: learning rate (*eta*), maximum depth of trees (*max_depth*), *min_child_weight*, fraction of training instances used to produce each estimator (*subsample*), fraction of columns used to produce each estimator (*colsample_bytree*).
        * CatBoost: learning rate (*learning_rate*), maximum depth of trees (*depth*), fraction of training instances used to produce each estimator (*subsample*), fraction of columns used to produce each estimator (*rsm*), minimum number of instances in terminal leaves (*min_data_in_leaf*).
        * LightGBM: learning rate (*learning_rate*), maximum number of terminal nodes in each constructed tree (*num_leaves*), fraction of training instances used to produce each estimator (*bagging_fraction*), fraction of columns used to produce each estimator (*feature_fraction*), minimum number of instances in terminal leaves (*min_data_in_leaf*).
        * Keras neural network: learning rate (*learning_rate*), batch size (*batch_size*), number of neurons in the first and second dense layers (*dense_1_size*, *dense_2_size*), fraction of neurons to be dropped out at each epoch of training (*dropout*), momentum parameter for the learning (*momentum*), weight decay for the learning (*decay*).

**Advantages:**
* Diversity of modes that apply for different types of users.
* Simple initialization and use.
* Nice assessment of results.
* Comprehensive visualization of results.
* Diverse collection of available methods (not restricted to scikit-learn, and including neural networks from Keras).

**Disadvantages:**
* No control of the space of pipelines to be explored (except for the ML algorithms).
* Unique data preparation procedures for all tested pipelines.
* Poor compreheension of the components of constructed pipelines.
* Absence of reference paper presenting its theoretical foundation and optimization procedure.
* Necessary to save the constructed pipeline using [pickle](https://docs.python.org/3/library/pickle.html).

**Useful links:**
* [Website](https://mljar.com/).
* [Documentation](https://supervised.mljar.com/).
* [Github page](https://github.com/mljar/mljar-supervised).

------------
#### PyCaret

As MLJAR, PyCaret is an AutoML tool with great emphasis on the control the user has over the ML pipeline construction. Therefore, the usage is again less straightforward than those for more traditional libraries, such as Auto-sklearn and TPOT, even though this does not imply in any particular issue for the user. The workflow with PyCaret starts with the *setup* of the data, when all data preparation procedures are automatically executed, at the same time the user has lot of flexibility for choosing how they take place. Once the data is prepared, data modeling is implemented, leading to the best model that can be even further tuned. PyCaret has several distinct alternatives for visualization, from validation metrics to feature importances and, of cource, the developed ML pipeline. The setup is easy: just execute *pip install pycaret* and import the classes and functions needed throughout the application.

**Main parameters:** PyCaret works differently from the previous AutoML tools. Instead of initializing an object and using methods and attributes upon it, the standard usage of PyCaret depends on the sequential execution of functions (or callable classes): *setup*, which prepares the data for searching over a collection of available ML algorithms; *compare_models*, which fits several distinct classification methods and presents the validation performance metrics for comparison; *create_model*, *ensemble_model*, *blend_models*, or *stack_models*, which fit the final model (or ensemble, blend, or stack of best models) using the entire training data; *tune_model*, which further optimizes hyperparameters of selected models; and *finalize_model*, which refits the final model using the entire data, including the hold-out (test) data.
* **Data processing parameters:** all of these parameters initializes the AutoML process within PyCaret as the *setup* function is called. They condition how data is prepared for the ML pipeline construction.
    * *target*: name of the response variable.
    * *estimation_id*: identification of the estimation.
    * *preprocess*: whether data should be preprocessed or have already been treated.
    * *pca*: whether to apply PCA.
    * *polynomial_features*: whether to apply polynomial transformation.
    * *feature_selection*: whether to implement features selection.


* **Complexity of the search space:**
    * *budget_time*: time budget (minutes) for the algorithm to finally select the best models. Declared within the *compare_models* function.

* **Model estimation:**
    * *fold_strategy*, *fold* parameters of validation strategy. Declared within the *setup* function.
    * *score* and *optimize*: performance metric of reference. Declared within the *compare_models* function and the *create_model* (or *stack_models*, and so on) and *tune_model* functions, respectively.
    * *n_select*: number of models to select. Declared within the *compare_models* function.


* **Computation parameters:** parameters declared within the *setup* function.
    * *n_jobs*: number of processes to use in parallel.
    * *use_gpu*: whether to use GPU or CPU.


**Main functions:** as mentioned above, PyCaret does not have an initialized object from where methods and attributes are called. Instead, several distinct functions (or callable classes) can be used in order to estimate and apply trained ML pipelines.
* **Model estimation and application:** in addition to all of those mentioned above, the following allow the estimation, application and evaluation of developed models.
    * *plot_model*: produces a visualization of the model evaluation on test data.
    * *predict_model*: produces predictions on test data.
    * *interpret_model*: analyzes the predictions generated from a trained model.


* **ML pipelines:**
    * *save_model*: as the final model is saved, the constructed ML pipeline is printed out.
    * *deploy_model*: deploys the transformation pipeline and trained model on cloud.

**Alternatives for the pipeline components under optimization:** also PyCaret do not test out different combinations of data preparation procedures with different machine learning algorithms. So, once data is passed and the preprocessing is configured during the initialization of the *setup* class, only one data preparation (inputs construction, response variable treatment, and so on) is implemented and applies for all machine learning methods to be tested.
* **Data preparation procedures:** even though they were not mentioned in the initialization parameters, a comprehensive collection arguments demonstrate the alternatives available for data preparation procedures within PyCaret. Arguments as *numeric_imputation* and categorical_imputation* control how imputation of missing values occur, while *high_cardinality_features* and *ignore_low_variance* affect the transformation of categorical data. Concerning numerical inputs, *normalize, normalize_method*, *remove_multicollinearity*, *polynomial_features*, *feature_interaction* and *feature_ratio* are all arguments that give control over how transformations take place. *pca_method* and pca_method* refer to dimensionality reduction in addition to features selection (*feature_selection*). Finally, *remove_outliers* and *fix_imbalance* relate to the composition of training data.


* **Machine learning algorithms and hyperparameters:** a list of ML methods can be declared in parameters *include* and *exclude* of *compare_models* function, so specific methods can be included or avoided during the search. Additionally, customized grid of hyperparameters and search libraries and algorithms can be used as *custom_grid*, *search_library* and *search_algorithm* parameters of *tune_model* are declared. By calling the function *models*, we find the list of available machine learning algorithms, ranging from logistic regression, KNN, naive Bayes, decision trees, random forest and GBM from sklearn to LightGBM and XGBoost.

**Advantages:**
* Diverse collection of available methods (not restricted to scikit-learn).
* Good compreheension of the components of constructed pipelines, since we should declare them during initialization.
* Extensive visualization of results.
* Nice assessment of results.
* Large control of the space of pipelines to be explored.

**Disadvantages:**
* Initialization and usage are not simple and clear.
* Even that more control is good for any development tool, the excessive control over the pipelines under construction may confuse the user, specially because the AutoML framework assumes that most of the procedures should be abstracted from the user.
* Unique data preparation procedures for all tested pipelines.
* Absence of reference paper presenting its theoretical foundation and optimization procedure.
* Although the assessment of results is good, only few objects are saved after the search has been completed.

**Useful links:**
* [Documentation](https://pycaret.org/).
* [Github](https://github.com/pycaret/pycaret).

---------------
#### Additional tools

1. **Hyperopt-sklearn**: another AutoML tool that is based on scikit-learn, Hyperopt-sklearn is a more user-friendly version of *Hyperopt* library. Even so, it is slightly more complex than Auto-sklearn and TPOT, since it receives as initialization arguments the collections of data pre-processing and learning algorithms that should be tested during the optimization, in addition to parameters for controlling the complexity of the search process. Similarly to Auto-sklearn, Hyperopt-sklearn applies Bayesian optimization in order to define the best ML pipeline for a given application. Similarly to TPOT, Hyperopt-sklearn also presents the best pipeline, which here can be printed out after the search has been completed. It is [claimed](https://towardsdatascience.com/4-python-automl-libraries-every-data-scientist-should-know-680ff5d6ad08) that this AutoML tool has a greater emphasis on hyperparameters definition in comparison to other popular tools. The setup requires *pip install git+https://github.com/hyperopt/hyperopt-sklearn.git* followed by the imports of resources from *hpsklearn* and *hyperopt*.
    * **Useful links:**
        * [Documentation](https://hyperopt.github.io/hyperopt-sklearn/).
        * [Github page](https://github.com/hyperopt/hyperopt-sklearn).
        * [Source paper](https://conference.scipy.org/proceedings/scipy2014/pdfs/komer.pdf).


2. **MLBox**: this tool is another modern approach to AutomL since, besides of inputs construction and data modeling, it also provides interpretations for model predictions. An additional interesting functionalities are its handling of concept drifts and the possibility of implementing model stacking. The setup is simple: *pip install mlbox*, and then just imports the modules, classes and functions needed for the implementation from mlbox.
    * **Useful links:**
        * [Documentation](https://mlbox.readthedocs.io/en/latest/).


3. **AutoKeras**: AutoKeras is great for developing neural networks without the need for appropriately defining a huge collection of hyperparameters in addition to the design of the network architecture. Consequently, AutoKeras accomplishes both grid/random search for the definition of regularization, learning, dropout and many other hyperparameters, and also the architecture search. Like other AutoML tools, AutoKeras also executes the inputs construction stage of the ML pipeline, which, for deep learning traditional tasks (image classification, NLP, etc.), involves complex procedures as vectorizing, embeddings, and so on. The most amazing about AutoKeras is that all these complexities are abstracted into a very user-friendly API which resembles the scikit-learn interface. Finally, as the name suggests, all model components are derived from Tensorflow and Keras API, which may be cumbersome for beginners. The setup depends on executing *pip install autokeras* and importing any necessary functions and classes.
    * **Useful links:**
        * [Documentation](https://autokeras.com/).
        * [Github page](https://github.com/keras-team/autokeras?spm=a2c65.11461447.0.0.68b37903FriPcD).

----------------
Check the folder of [empirical tests](https://github.com/m-rosso/autoML/tree/main/Empirical%20Tests) for codes and discussion comparing selected AutoML tools (Auto-sklearn, TPOT, MLJAR, and PyCaret).

--------------
<a id='references'></a>
#### References

[Automated Machine Learning](https://en.wikipedia.org/wiki/Automated_machine_learning).
<br>
[Automated Machine Learning (AutoML) Libraries for Python](https://machinelearningmastery.com/automl-libraries-for-python/).
<br>
[Automated Machine Learning in Python](https://www.kdnuggets.com/2019/01/automated-machine-learning-python.html).
<br>
[4 Python AutoML Libraries Every Data Scientist Should Know](https://towardsdatascience.com/4-python-automl-libraries-every-data-scientist-should-know-680ff5d6ad08).
<br>
[8 AutoML Libraries to Automate Machine Learning Pipeline](https://medium.com/swlh/8-automl-libraries-to-automate-machine-learning-pipeline-3da0af08f636).
<br>
[Top AutoML Libraries for Building Your ML Pipelines](https://hub.packtpub.com/top-automl-libraries-for-building-ml-pipelines/).
<br>
[The Next-Generation of AutoML Frameworks](https://www.kdnuggets.com/2021/05/next-generation-automl-frameworks.html).
<br>
[Automated Machine Learning using PyCaret](https://towardsdatascience.com/automated-machine-learning-using-pycaret-4bb90ab3e2c7).
<br>
[AutoML: Creating Top-Performing Neural Networks Without Defining Architectures](https://towardsdatascience.com/automl-creating-top-performing-neural-networks-without-defining-architectures-c7d3b08cddc).
<br>
[Tutorial on hyperopt](https://www.kaggle.com/fanvacoolt/tutorial-on-hyperopt).