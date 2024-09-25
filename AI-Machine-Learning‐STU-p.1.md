# Machine Learning
## These are a collection of various Machine Learning algorithms that I've learned over the last two years. They're organized by section and are labeled as such.

### Model Representation & Linear Regression

**`Model Function`**
<img width="626" alt="Screenshot 2024-09-12 at 3 31 23 PM" src="https://github.com/user-attachments/assets/533ef8ae-3ce1-4763-91ba-a00276912b3a">

>`Notations`
<img width="736" alt="Screenshot 2024-09-12 at 3 31 35 PM" src="https://github.com/user-attachments/assets/23513822-da1f-4d2a-b75e-fe144ef0dae7">

>`Problem Statement`
<img width="374" alt="Screenshot 2024-09-12 at 3 31 48 PM" src="https://github.com/user-attachments/assets/159b84e1-eae3-40d0-ab7a-49005c9bb13e">
<img width="262" alt="Screenshot 2024-09-12 at 3 31 53 PM" src="https://github.com/user-attachments/assets/3bbcc3ac-8871-4f94-8ee4-656b1d57e1ec">

>`Model Function`
<img width="372" alt="Screenshot 2024-09-12 at 3 32 09 PM" src="https://github.com/user-attachments/assets/d7addbcc-9a5c-454c-804a-3a31bc4ab9ea">

_Code is found in the `Code`section, titled ModelRepresentation_LinearRegression.
(https://github.com/corytishii/prompt_engineering/commit/794cc06712dcdd03bfabb299207ef5f2d7d77815)_

***

### Cost Function
`Cost Function`
### The `cost` function for linear regression with one variable.
<img width="962" alt="Screenshot 2024-09-12 at 4 38 41 PM" src="https://github.com/user-attachments/assets/c6bf4081-7a45-433d-b6f3-2fae1af7bf06">

>`Problem Statement`
<img width="254" alt="Screenshot 2024-09-12 at 4 38 56 PM" src="https://github.com/user-attachments/assets/9b04fa5d-1e96-49fb-8022-52f79a225b9d">

>`Computing Cost`
<img width="993" alt="Screenshot 2024-09-12 at 4 39 17 PM" src="https://github.com/user-attachments/assets/14bcf720-cc77-4a39-853b-67fa4e9aea30">
*𝑓𝑤,𝑏(𝑥(𝑖)) is our prediction for example 𝑖 using parameters 𝑤,𝑏. 
*(𝑓𝑤,𝑏(𝑥(𝑖))−𝑦(𝑖))2 is the squared difference between the target value and the prediction. 
*These differences are summed over all the `𝑚` examples and divided by `2m` to produce the cost, 𝐽(𝑤,𝑏). 

>`Cost Function Intuition`
<img width="371" alt="Screenshot 2024-09-12 at 4 39 34 PM" src="https://github.com/user-attachments/assets/9841808e-cf95-4513-9391-ad4e84f4a181">
*Finding a model 𝑓𝑤,𝑏(𝑥)=𝑤𝑥+𝑏, with parameters 𝑤,𝑏, which will accurately predict house values given an input 𝑥. The cost is a measure of how accurate the model is on the training data.
*This shows that if 𝑤 and 𝑏 can be selected such that the predictions 𝑓𝑤,𝑏(𝑥) match the target data 𝑦, the (𝑓𝑤,𝑏(𝑥(𝑖))−𝑦(𝑖))2 term will be zero and the cost minimized. 

_Code is found in the `Code`section, titled Cost_Function
(https://github.com/corytishii/prompt_engineering/commit/12dd37aafb9902b1c64fd6a6295eb2a63e0bbc66)._

***

## Gradient Descent Algorithm for Linear Regression
<img width="803" alt="Screenshot 2024-09-13 at 5 03 57 PM" src="https://github.com/user-attachments/assets/15222b78-fc5e-4d84-94a3-14b9b7e868b6">

>`Problem Statement`
<img width="253" alt="Screenshot 2024-09-13 at 5 07 09 PM" src="https://github.com/user-attachments/assets/7339ac46-11e3-4518-9199-2152390f1c9a">

>`Gradient Descent Summary`
<img width="993" alt="Screenshot 2024-09-13 at 5 15 46 PM" src="https://github.com/user-attachments/assets/563f306b-650d-4012-8579-77c922114ca5">

>`Implementing Gradient Descent`
### Needing three functions, to implement a gradient descent algorithm for one feature.

* `compute_gradient` implementing equation (4) and (5) above
* `compute_cost` implementing equation (2) above (code from previous section above)
* `gradient_descent`, utilizing compute_gradient and compute_cost

>_Conventions:_
* The naming of python variables containing partial derivatives follows this pattern, <img width="46" alt="Screenshot 2024-09-13 at 5 22 42 PM" src="https://github.com/user-attachments/assets/52f8ea54-02e5-4757-8df8-5a316034d671"> will be dj_db.
* w.r.t is With Respect To, as in partial derivative of 𝐽(𝑤𝑏) With Respect To 𝑏.

>`compute_gradient`
* `compute_gradient` implements (4) and (5) above and returns <img width="92" alt="Screenshot 2024-09-13 at 5 24 41 PM" src="https://github.com/user-attachments/assets/066186f9-bc8a-4886-b9b1-7e73f1027a17">. The embedded comments describe the operations.

<img width="348" alt="Screenshot 2024-09-13 at 5 08 18 PM" src="https://github.com/user-attachments/assets/5130d756-2b9e-48a6-9d50-11d607780355">
* They described how gradient descent utilizes the partial derivative of the cost with respect to a parameter at a point to update that parameter.
* Using the `compute_gradient` function to find and plot some partial derivatives of our cost function relative to one of the parameters, 𝑤0.

<img width="981" alt="Screenshot 2024-09-13 at 5 08 34 PM" src="https://github.com/user-attachments/assets/3c0da7f9-1dda-4783-9ee0-87c97582bfda">

>`Gradient Descent`
<img width="313" alt="Screenshot 2024-09-13 at 5 08 50 PM" src="https://github.com/user-attachments/assets/14fecdac-b80c-463f-b08a-0f9eb00bb876">

* The cost starts large and rapidly declines as described.
* The partial derivatives, dj_dw, and dj_db also get smaller, rapidly at first and then more slowly. As shown in the diagram, as the process nears the 'bottom of the bowl' progress is slower due to the smaller value of the derivative at that point.
* The progress slows though the learning rate, alpha, remains fixed

>`Increased Learning Rate`
<img width="336" alt="Screenshot 2024-09-13 at 5 09 10 PM" src="https://github.com/user-attachments/assets/f9f97a5b-24d0-471a-abe0-7afd6a026233">

*𝑤 and 𝑏 are bouncing back and forth between positive and negative with the absolute value increasing with each iteration. Each iteration  <img width="46" alt="Screenshot 2024-09-13 at 5 22 42 PM" src="https://github.com/user-attachments/assets/d10b8a67-ddc0-4093-ae9f-e197c6bfbfa6"> changes sign and cost is increasing rather than decreasing. This is a clear sign that the learning rate is too large and the solution is diverging.

*The graph shows 𝑤's progression over the first few steps of gradient descent. 𝑤 oscillates from positive to negative and cost grows rapidly. Gradient Descent is operating on both 𝑤 and 𝑏 simultaneously, so one needs the 3-D plot on the right for the complete picture.

_Code is found in the `Code`section, titled gradientdescent_linearregression
(https://github.com/corytishii/prompt_engineering/commit/9ba04032d8a7b63250603a19ca2f03918e4e5b37)._

***

### NumPy & vectorization
>`Vectors - Abstract`
<img width="346" alt="Screenshot 2024-09-13 at 7 51 58 PM" src="https://github.com/user-attachments/assets/55abf412-4723-49d6-acac-e339273d5b38">

>`Vector Vector dot product`
<img width="670" alt="Screenshot 2024-09-13 at 7 52 13 PM" src="https://github.com/user-attachments/assets/4e0f0873-6c2b-4011-8090-8165e3eac416">
<img width="94" alt="Screenshot 2024-09-13 at 7 52 22 PM" src="https://github.com/user-attachments/assets/bb3112f8-c0f6-4d0d-8278-ab19d74a2063">

>`Matrices - Abstract`
<img width="903" alt="Screenshot 2024-09-13 at 7 52 36 PM" src="https://github.com/user-attachments/assets/e9e30376-d65b-4d42-9ab4-38930f04f8d6">

>a = np.arange(6).reshape(-1, 2) (_This line of code first created a 1-D Vector of six elements. It then reshaped that vector into a 2-D array using the reshape command. This could have been written_)
>a = np.arange(6).reshape(3, 2) (_To arrive at the same 3 row, 2 column array. The -1 argument tells the routine to compute the number of rows given the size of the array and the number of columns._)


_Code is found in the `Code`section, titled NumPy_Vectorization
https://github.com/corytishii/prompt_engineering/commit/f3ac881b5c4c442c36d732d195492a492af50e43

***

### Multiple Variable Linear Regression

>`Notation`
<img width="736" alt="Screenshot 2024-09-14 at 4 25 22 PM" src="https://github.com/user-attachments/assets/124f9b9a-bfb1-4852-914c-086e2bc21772">

>`Problem Statement`
<img width="543" alt="Screenshot 2024-09-14 at 4 25 35 PM" src="https://github.com/user-attachments/assets/eae398e8-4335-4b3e-bd1e-4bda6a13c1fa">

>`Matrix X containing examples`
<img width="867" alt="Screenshot 2024-09-14 at 4 25 50 PM" src="https://github.com/user-attachments/assets/c81629dd-6d03-45ed-b7df-1554fadccf3e">

>`Parameter vector w, b`
<img width="123" alt="Screenshot 2024-09-14 at 4 26 06 PM" src="https://github.com/user-attachments/assets/e01fb19a-daa1-42c2-8a74-02c5272e0787">

>`Model Prediction With Multiple Variables`
<img width="653" alt="Screenshot 2024-09-14 at 4 26 20 PM" src="https://github.com/user-attachments/assets/d5cfbedb-2c17-4fd6-995c-3c0dbde3e135">

>`Single Prediction element by element`
The shape of `x_vec`. It is a 1-D NumPy vector with 4 elements, (4,). The result, `f_wb` is a scalar.

>`Compute Cost With Multiple Variables`
<img width="996" alt="Screenshot 2024-09-14 at 4 26 46 PM" src="https://github.com/user-attachments/assets/be9a3d62-fba6-45f6-954c-ec7d14c9820a">

>`Gradient Descent With Multiple Variables`
<img width="669" alt="Screenshot 2024-09-14 at 4 26 59 PM" src="https://github.com/user-attachments/assets/fe3c3cd3-eab0-4cb3-a52e-26a502fb4dbe">

>`Compute Gradient with Multiple Variables`
* outer loop over all m examples.
<img width="630" alt="Screenshot 2024-09-14 at 4 27 10 PM" src="https://github.com/user-attachments/assets/ccfeca96-7e7a-4eb2-9bf9-a3074a48cabd">
**Expected Result:**
dj_db at initial w,b: -1.6739251122999121e-06
dj_dw at initial w,b:
[-2.73e-03 -6.27e-06 -2.22e-06 -6.92e-05] 

**Expected Result:**
b,w found by gradient descent: -0.00,[ 0.2 0. -0.01 -0.07]
prediction: 426.19, target value: 460
prediction: 286.17, target value: 232
prediction: 171.47, target value: 178 


_Code is found in the `Code`section, titled multiplevariable_linearregression
https://github.com/corytishii/prompt_engineering/commit/adf1a508a0c04fe0b0356aa0493a5386799da4b3

***

###  Feature scaling and Learning Rate (Multi-variable)

>`Notation`
<img width="729" alt="Screenshot 2024-09-14 at 5 40 13 PM" src="https://github.com/user-attachments/assets/8199fded-a7d4-4b97-9dbb-d975f511d08f">

>`Problem Statement - Dataset`
<img width="772" alt="Screenshot 2024-09-14 at 5 40 22 PM" src="https://github.com/user-attachments/assets/46227410-f220-4d60-8c85-cc016aee3cc5">

>`Gradient Descent w/ Multiple Variables`
<img width="983" alt="Screenshot 2024-09-14 at 5 40 36 PM" src="https://github.com/user-attachments/assets/7c9944bc-b55c-47ba-ace7-e6a0491f2c46">

>`Gradient Descent w/ Multiple Variables`
* `m` is the number of training examples in the data set
* 𝑓𝐰,𝑏(𝐱(𝑖)) is the model's prediction, while 𝑦(𝑖) is the target value

>`Learning Rate`
<img width="968" alt="Screenshot 2024-09-14 at 5 40 49 PM" src="https://github.com/user-attachments/assets/432565ec-ea62-4f2e-8f97-cd1badfc55d8">
* 𝛼= 9.9e-7

>`Feature Scaling`
<img width="976" alt="Screenshot 2024-09-14 at 5 41 09 PM" src="https://github.com/user-attachments/assets/0aa4b314-39fb-4859-8715-115ee4e278e3"> 
_Details_
* Feature scaling, essentially dividing each positive feature by its maximum value, or more generally, rescale each feature by both its minimum and maximum values using (x-min)/(max-min). Both ways normalizes features to the range of -1 and 1, where the former method works for positive features which is simple and serves well for the lecture's example, and the latter method works for any features.
<img width="375" alt="Screenshot 2024-09-14 at 5 41 27 PM" src="https://github.com/user-attachments/assets/b71579a2-84b2-4f5b-8d85-53a38eb9a9c3">

>`z-score normalization`
*After z-score normalization, all features will have a mean of 0 and a standard deviation of 1.
<img width="991" alt="Screenshot 2024-09-14 at 5 41 39 PM" src="https://github.com/user-attachments/assets/cf7777a1-6d44-484d-8f5c-f91c095aba38">
***Implementation Note:** When normalizing the features, it is important to store the values used for normalization - the mean value and the standard deviation used for the computations. After learning the parameters from the model, we often want to predict the prices of houses we have not seen before. Given a new x value (living room area and number of bed- rooms), we must first normalize x using the mean and standard deviation that we had previously computed from the training set.

>`Cost Contours`
<img width="244" alt="Screenshot 2024-09-14 at 5 42 06 PM" src="https://github.com/user-attachments/assets/57233015-2e29-4abd-89fc-370920905308">
*Another way to view feature scaling is in terms of the cost contours. When feature scales do not match, the plot of cost versus parameters in a contour plot is asymmetric. 
*the scale of the parameters is matched. The left plot is the cost contour plot of w[0], the square feet versus w[1], the number of bedrooms before normalizing the features. The plot is so asymmetric, the curves completing the contours are not visible. In contrast, when the features are normalized, the cost contour is much more symmetric. The result is that updates to parameters during gradient descent can make equal progress for each parameter. 

_Code is found in the `Code`section, titled featurescaling_learningratemv
https://github.com/corytishii/prompt_engineering/commit/45acf47ccf1e29c54073965085e47f804026ff65

***

### Feature Engineering and Polynomial Regression
<img width="952" alt="Screenshot 2024-09-14 at 6 43 57 PM" src="https://github.com/user-attachments/assets/0c2d0f9e-6647-4905-9545-1e10d1c14d8b">

>`Quick Overview`
<img width="639" alt="Screenshot 2024-09-14 at 6 44 16 PM" src="https://github.com/user-attachments/assets/febeb652-a5e4-4228-8258-61f4f5d60b64">

<img width="981" alt="Screenshot 2024-09-14 at 6 52 12 PM" src="https://github.com/user-attachments/assets/b6142a46-2fa5-4cef-a22e-9c6f42998868">


_Code is found in the `Code`section, titled featureengineering_polynomialregression
https://github.com/corytishii/prompt_engineering/commit/30ee385f99bd3e462a2ec53c0ad9fe422676fe0e

***

### Linear Regression Lab
>`Packages`
<img width="751" alt="Screenshot 2024-09-17 at 5 12 06 PM" src="https://github.com/user-attachments/assets/34b00c55-3978-4c0b-b432-7b3561ec7ad2">

>`Problem Statement`
* Suppose you are the CEO of a restaurant franchise and are considering different cities for opening a new outlet.

*I would like to expand your business to cities that may give your restaurant higher profits.
*The chain already has restaurants in various cities and I have data for profits and populations from the cities.
*You also have data on cities that are candidates for a new restaurant. For these cities, you have the city population.
*Can I use the data to help me identify which cities may potentially give your business higher profits?

>`Dataset`
*Loading the dataset for this task
*The `load_data()` function shown below loads the data into variables `x_train` and `y_train`.
*`x_train` is the population of a city
*`y_train` is the profit of a restaurant in that city. A negative value for profit indicates a loss.
*Both `X_train` and `y_train` are numpy arrays. 
<img width="485" alt="Screenshot 2024-09-17 at 5 21 44 PM" src="https://github.com/user-attachments/assets/b167e9f1-f975-4add-99e3-1ebc3d19b60b">

>`Viewing the variables`
*Code below prints the variable x_train and the type of the variable.
<img width="564" alt="Screenshot 2024-09-17 at 5 22 56 PM" src="https://github.com/user-attachments/assets/5233fc2b-24de-4381-957c-30fd9ea73410">
<img width="608" alt="Screenshot 2024-09-17 at 5 23 46 PM" src="https://github.com/user-attachments/assets/e59ad52f-89f7-403b-913a-7af51f3fe34b">

>`Printing the shape of x_train` and `y_train`.
<img width="831" alt="Screenshot 2024-09-17 at 5 25 42 PM" src="https://github.com/user-attachments/assets/3ecdd03d-61e8-4781-933c-f21f6229b53b">

>**`Visualizing the data`**
*I'm using a scatter plot to visualize the data, since it has only two properties to plot (profit and population).
*Many other problems that we encounter will have more than two properties (for example, population, average household income, monthly profits, monthly sales). When having more than two properties, we can still use a scatter plot to see the relationship between each pair of properties.
<img width="601" alt="Screenshot 2024-09-17 at 5 28 04 PM" src="https://github.com/user-attachments/assets/9d875045-0ff7-4b34-a83c-678eb768dab7">
*With this model, you can then input a new city's population, and have the model estimate your restaurant's potential monthly profits for that city.

>**`Refresher on linear regression`**
*Fit the linear regression parameters (𝑤,𝑏) to your dataset.
*The model function for linear regression, which is a function that maps from x (city population) to y (restaurant's monthly profit for that city) is represented as <img width="140" alt="Screenshot 2024-09-17 at 5 31 11 PM" src="https://github.com/user-attachments/assets/ee895701-bab8-45dc-900c-9eae4fd9cf1f">
*To train a linear regression model, we want to find the best (𝑤,𝑏) parameters that fit the dataset. 
*To compare how one choice of (𝑤,𝑏) is better or worse than another choice, we can evaluate it with a cost function 𝐽(𝑤,𝑏). 𝐽 is a function of (𝑤,𝑏). That is, the value of the cost 𝐽(𝑤,𝑏) depends on the value of (𝑤,𝑏).
*The choice of (𝑤,𝑏) that fits the data the best is the one that has the smallest cost 𝐽(𝑤,𝑏).

*To find the values (𝑤,𝑏) that gets the smallest possible cost 𝐽(𝑤,𝑏), we can use a method called **gradient descent**. With each step of gradient descent, the parameters (𝑤,𝑏) come closer to the optimal values that will achieve the lowest cost 𝐽(𝑤,𝑏).

*The trained linear regression model can then take the input feature 𝑥 (city population) and output a prediction 𝑓𝑤,𝑏(𝑥) (predicted monthly profit for a restaurant in that city).

>**`Compute Cost`**
*This involves repeated steps to adjust the value of your parameter (𝑤,𝑏) to gradually get a smaller and smaller cost 𝐽(𝑤,𝑏).
*At each step of gradient descent, it will be helpful for you to monitor your progress by computing the cost 𝐽(𝑤,𝑏) as (𝑤,𝑏) gets updated. 
* We will implement a function to calculate 𝐽(𝑤,𝑏) so that you can check the progress of your gradient descent implementation.

>**Cost Function**
*The cost function for linear regression 𝐽(𝑤,𝑏) is defined as <img width="254" alt="Screenshot 2024-09-17 at 5 38 19 PM" src="https://github.com/user-attachments/assets/71168584-d6b8-48f0-93db-9c0bb0c48e1b">
* We can think of 𝑓𝑤,𝑏(𝑥(𝑖)) as the model's prediction of your restaurant's profit, as opposed to 𝑦(𝑖), which is the actual profit that is recorded in the data. 𝑚 is the number of training examples in the dataset

>**Model prediction**
*For linear regression with one variable, the prediction of the model 𝑓𝑤,𝑏 for an example 𝑥(𝑖) is representented as:<img width="168" alt="Screenshot 2024-09-17 at 5 39 35 PM" src="https://github.com/user-attachments/assets/1b62d5da-7fd9-44a1-9dac-f3e0a0df0494">

>**`compute_cost`**
<img width="582" alt="Screenshot 2024-09-17 at 5 41 16 PM" src="https://github.com/user-attachments/assets/158baa4e-ccc5-444c-b5ca-c4b3a6900430">
*After implementing the code, the cost sum initialized.
<img width="728" alt="Screenshot 2024-09-17 at 5 49 39 PM" src="https://github.com/user-attachments/assets/3956dd85-45c2-4d8d-8d53-81786f4efa4d">

>**`Gradient descent`**
<img width="620" alt="Screenshot 2024-09-17 at 5 51 43 PM" src="https://github.com/user-attachments/assets/dc1231b6-0cc3-408a-9b86-86c9a5674543">

*It calculates <img width="91" alt="Screenshot 2024-09-17 at 5 52 48 PM" src="https://github.com/user-attachments/assets/0f46c6e0-c45e-495d-8844-4d349ed26fc8">

>**`compute_gradient function`**
<img width="624" alt="Screenshot 2024-09-17 at 5 53 41 PM" src="https://github.com/user-attachments/assets/c16fcb42-9d85-4be0-96fe-1d3501c31078">

*Ran the function, and plotted them correctly.
<img width="681" alt="Screenshot 2024-09-17 at 5 55
<img width="627" alt="Screenshot 2024-09-17 at 5 56 23 PM" src="https://github.com/user-attachments/assets/b1391f67-b128-4263-a1f9-eff6f6deb969">
 11 PM" src="https://github.com/user-attachments/assets/141a345b-15a8-4fe3-8e65-0af6f6c3d69d">

>**`Batch Gradient descent`**
*Ran the algorithm and initiated the cost sum.
<img width="718" alt="Screenshot 2024-09-17 at 5 57 51 PM" src="https://github.com/user-attachments/assets/0a04c3dc-4ae4-4f69-8634-14a7a43e4bae">
*Expected output: w, b found by gradient descent 	1.16636235 -3.63029143940436

**Calculating the predictions of the dataset**
<img width="427" alt="Screenshot 2024-09-17 at 6 01 18 PM" src="https://github.com/user-attachments/assets/e409ca14-5324-4f02-84f8-757bc0392f2d">
<img width="393" alt="Screenshot 2024-09-17 at 6 01 45 PM" src="https://github.com/user-attachments/assets/a6810227-94d5-4344-bdc2-61113e7b6d50">
*The final values of 𝑤,𝑏 can also be used to make predictions on profits. Let's predict what the profit would be in areas of 35,000 and 70,000 people. 

*The model takes in population of a city in 10,000s as input. 
*Therefore, 35,000 people can be translated into an input to the model as np.array([3.5])
*Similarly, 70,000 people can be translated into an input to the model

<img width="703" alt="Screenshot 2024-09-17 at 6 03 08 PM" src="https://github.com/user-attachments/assets/f8f51a21-a36a-4243-a5dd-62ef8671eec4">
 as np.array([7.])

_Code is found in the `Code`section in three documents, titled [computecost_linearregression](https://github.com/corytishii/prompt_engineering/commit/e6730a704abba2b61c1fa3d61feaa7b897f132ce), [compute_gradient](https://github.com/corytishii/prompt_engineering/commit/02118e89e4be0a52ca558eb856ebf9f771cb4534), [batch_gradient_descent](https://github.com/corytishii/prompt_engineering/commit/2cf8060fb04a4dce325ac793d158ff799ce0f2d6)

### Classification (why it's an insufficient method/approach to model categorical data)

>**`Problems with Classification`**
<img width="363" alt="Screenshot 2024-09-19 at 3 17 59 PM" src="https://github.com/user-attachments/assets/44a8fb9d-907d-4004-a148-4a98798a1cc1">
*There's a strike contrast between regression and classification.
*Examples of classification problems are things like: identifying email as Spam or Not Spam or determining if a tumor is malignant or benign. These are examples of binary classification where there are two possible outcomes. Outcomes can be described in pairs of 'positive'/'negative' such as 'yes'/'no, 'true'/'false' or '1'/'0'. 
*Plots of classification data sets often use symbols to indicate the outcome of an example. In the plots below, 'X' is used to represent the positive values while 'O' represents negative outcomes. 

<img width="791" alt="Screenshot 2024-09-19 at 3 24 33 PM" src="https://github.com/user-attachments/assets/9c40c974-a90b-48cf-a309-110922682f12">
*Utilizing the code in the listed document, it created these plots below.
<img width="795" alt="Screenshot 2024-09-19 at 3 18 42 PM" src="https://github.com/user-attachments/assets/d58f8126-132f-4258-a1fa-d02a97165191">
*Single variable plot: positive results are shown both a red 'X's and as y=1. Negative results are blue 'O's and are located at y=0.
*In linear regression, y would not have been limited to two values but could have been any value.
*For the two-variable plot, the y axis is not available. Positive results are shown as red 'X's, while negative results use the blue 'O' symbol.
*In the case of linear regression with multiple variables, y would not have been limited to two values and a similar plot would have been three-dimensional.

>**`Approach with Linear Regression`**
<img width="645" alt="Screenshot 2024-09-19 at 3 26 01 PM" src="https://github.com/user-attachments/assets/c5274b6a-ac17-4497-843b-546ff6577dcf">
*Utilizing the code above, data plotted proved inaccuracies, demonstrated that linear data did not match the data.
<img width="672" alt="Screenshot 2024-09-19 at 3 28 40 PM" src="https://github.com/user-attachments/assets/c197c748-f091-46ed-919e-30fd05dd90e6">

_Code is found in the `Code`section, titled [classification_problemsarrise](https://github.com/corytishii/prompt_engineering/commit/dada1433e303e6ab5c6a638d55f661caf1e99196)

***

### Logistic Regression
**`Logistic Regression`**

*For a classification task, we can start by using our linear regression model, 𝑓𝐰,𝑏(𝐱(𝑖))=𝐰⋅𝐱(𝑖)+𝑏, to predict 𝑦 given 𝑥. 
*We would like the predictions of our classification model to be between 0 and 1 since our output variable 𝑦 is either 0 or 1. 
*Can be accomplished by using a "sigmoid function" which maps all input values to values between 0 and 1. 
<img width="272" alt="Screenshot 2024-09-19 at 4 08 43 PM" src="https://github.com/user-attachments/assets/b841e0ee-f76f-44fd-8422-c47da73d1846">

**`Formula for Sigmoid function`**
<img width="100" alt="Screenshot 2024-09-19 at 4 09 47 PM" src="https://github.com/user-attachments/assets/b7a031df-65b8-41f6-805e-038e47d18cc0">
*In logistic regression, z (the input to the sigmoid function), is the output of a linear regression model. 
*For a single example, 𝑧 is scalar.
*For multiple examples, 𝑧 may be a vector consisting of 𝑚 values, one for each example. 
*The implementation of the sigmoid function should cover both of these potential input formats.

*NumPy has a function called [exp()](https://numpy.org/doc/stable/reference/generated/numpy.exp.html), which offers a convenient way to calculate the exponential ( 𝑒𝑧) of all elements in the input array (z).
*In addition to working with a single number as an input, as shown below.
<img width="303" alt="Screenshot 2024-09-19 at 4 13 52 PM" src="https://github.com/user-attachments/assets/9865db54-e903-40cb-8748-2d55580e9692">

>**`The sigmoid function is implemented`**
<img width="493" alt="Screenshot 2024-09-19 at 4 15 00 PM" src="https://github.com/user-attachments/assets/0eb019e9-1b4e-4189-8721-e0df4fd893f5">

>**`What the output of this function is for various value of `z`.`**
<img width="535" alt="Screenshot 2024-09-19 at 4 15 56 PM" src="https://github.com/user-attachments/assets/2fedb642-df88-4762-b0c0-bcca341392f3">

*Values in the left column are z, and the values in the right column are sigmoid(z). As you can see, the input values to the sigmoid range from -10 to 10, and the output values range from 0 to 1. 

>**`Plot this function using the `matplotlib` library.`**
<img width="558" alt="Screenshot 2024-09-19 at 4 18 13 PM" src="https://github.com/user-attachments/assets/b499e557-8c6e-46a5-860a-771df82a844a">

*The sigmoid function approaches 0 as z goes to large negative values and approaches 1 as z goes to large positive values.

>**`Logistic Regression.`**
<img width="957" alt="Screenshot 2024-09-19 at 4 19 38 PM" src="https://github.com/user-attachments/assets/2cb833db-181a-4687-ad81-03d5b884683a">
*A logistic regression model applies the sigmoid to the familiar linear regression model.

>**`Applying logistic regression to the categorical data example of tumor classification.`**
<img width="348" alt="Screenshot 
<img width="823" alt="Screenshot 2024-09-19 at 4 21 57 PM" src="https://github.com/user-attachments/assets/c6adcd07-52b9-472f-8151-ad1590795c42">
2024-09-19 at 4 21 15 PM" src="https://github.com/user-attachments/assets/624216f1-1dcd-429f-a500-a559b1e5e3e3">

_Code is found in the `Code`section, titled [logicstic_regression](https://github.com/corytishii/prompt_engineering/commit/2e253db419d7e7939e8c27cc14985fdc5d793fc4)

***

### Logistic Regression, Decision Boundary 
**`Dataset`**
*The input variable `X` is a numpy array which has 6 training examples, each with two features
*The output variable `y` is also a numpy array with 6 examples, and y is either 0 or 1

<img width="631" alt="Screenshot 2024-09-19 at 4 47 22 PM" src="https://github.com/user-attachments/assets/e10cae4e-46a6-4359-ba69-f2cf5f384327">
`X = np.array([[0.5, 1.5], [1,1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])
y = np.array([0, 0, 0, 1, 1, 1]).reshape(-1,1) `

**`Plotting data`**
*The data points with label 𝑦=1 are shown as red crosses, while the data points with label 𝑦=0 are shown as blue circles. 
<img width="425" alt="Screenshot 2024-09-19 at 4 46 51 PM" src="https://github.com/user-attachments/assets/e5edeb9e-1c3e-45e9-ac53-549c8b9d9e06">

**`Logistic regression model`**
*Training a logistic regression model on this data is formed 
𝑓(𝑥)=𝑔(𝑤0𝑥0+𝑤1𝑥1+𝑏)
where 𝑔(𝑧)=11+𝑒−𝑧, which is the sigmoid function

*If we trained the model and get the parameters as 𝑏=−3,𝑤0=1,𝑤1=1. That is,
𝑓(𝑥)=𝑔(𝑥0+𝑥1−3)

*To understand what this trained model is predicting by plotting its decision boundary.

**`Refresher on logistic regression and decision boundary`**
*For logistic regression, the model is represented as
𝑓𝐰,𝑏(𝐱(𝑖))=𝑔(𝐰⋅𝐱(𝑖)+𝑏)
where 𝑔(𝑧) is known as the sigmoid function and it maps all input values to values between 0 and 1:

𝑔(𝑧)=11+𝑒−𝑧
and 𝐰⋅𝐱 is the vector dot product:
𝐰⋅𝐱=𝑤0𝑥0+𝑤1𝑥1

*Interpreted the output of the model (𝑓𝐰,𝑏(𝑥)) as the probability that 𝑦=1 given 𝐱 and parameterized by 𝐰 and 𝑏.
*To get a final prediction (𝑦=0 or 𝑦=1) from the logistic regression model, we can use the following heuristic -
if 𝑓𝐰,𝑏(𝑥)>=0.5, predict 𝑦=1

if 𝑓𝐰,𝑏(𝑥)<0.5, predict 𝑦=0

**`plot the sigmoid function to see where 𝑔(𝑧)>=0.5`**
<img width="558" alt="Screenshot 2024-09-19 at 4 55 13 PM" src="https://github.com/user-attachments/assets/e94dd23e-e183-460c-bf85-d557e74aa731">
*𝑔(𝑧)>=0.5 for 𝑧>=0
*For a logistic regression model, 𝑧=𝐰⋅𝐱+𝑏. Therefore,
if 𝐰⋅𝐱+𝑏>=0, the model predicts 𝑦=1
if 𝐰⋅𝐱+𝑏<0, the model predicts 𝑦=0

**`Plotting decision boundary`**
*The logistic regression model has the form
𝑓(𝐱)=𝑔(−3+𝑥0+𝑥1)
*This model predicts 𝑦=1 if −3+𝑥0+𝑥1>=0
*Plotting −3+𝑥0+𝑥1=0, which is equivalent to 𝑥1=3−𝑥0.
<img width="475" alt="Screenshot 2024-09-19 at 5 09 59 PM" src="https://github.com/user-attachments/assets/ae5500b9-77c2-448e-bfc8-7166bade70d9">
<img width="473" alt="Screenshot 2024-09-19 at 5 10 24 PM" src="https://github.com/user-attachments/assets/f0602e5c-9f65-46db-afc0-1d1ffe8b7b7b">
*The blue line represents the line 𝑥0+𝑥1−3=0 and it should intersect the x1 axis at 3 (if we set 𝑥1 = 3, 𝑥0 = 0) and the x0 axis at 3 (if we set 𝑥1 = 0, 𝑥0 = 3). 
*The shaded region represents −3+𝑥0+𝑥1<0. The region above the line is −3+𝑥0+𝑥1>0.
*Any point in the shaded region (under the line) is classified as 𝑦=0. Any point on or above the line is classified as 𝑦=1. This line is known as the "decision boundary".
*With using higher order polynomial terms (eg: 𝑓(𝑥)=𝑔(𝑥20+𝑥1−1), we can come up with more complex non-linear boundaries.

_Code is found in the `Code`section, titled [logisticregression, decisionboundary](https://github.com/corytishii/prompt_engineering/commit/4eb6ea11b5015cbd2598fbd6e02f840071871a01)

***

### Logistic Regression, Logistic Loss 
**`Squared error for logistic regression?`**
*For Linear Regression, we used the squared error cost function: The equation for the squared error cost with one variable is: 
𝐽(𝑤,𝑏)=12𝑚∑𝑖=0𝑚−1(𝑓𝑤,𝑏(𝑥(𝑖))−𝑦(𝑖))2
where
𝑓𝑤,𝑏(𝑥(𝑖))=𝑤𝑥(𝑖)+𝑏
<img width="382" alt="Screenshot 2024-09-19 at 5 51 38 PM" src="https://github.com/user-attachments/assets/474da2fc-60eb-4a9f-9541-f0d787cff01b">

*The squared error cost had the nice property that following the derivative of the cost leads to the minimum.
<img width="422" alt="Screenshot 2024-09-19 at 5 52 30 PM" src="https://github.com/user-attachments/assets/b22f09a3-c73b-4a93-a7b0-56bfea9ca9e8">
*The cost function worked well for linear regression, it is natural to consider it for logistic regression as well. 
*𝑓𝑤𝑏(𝑥) now has a non-linear component, the sigmoid function: 𝑓𝑤,𝑏(𝑥(𝑖))=𝑠𝑖𝑔𝑚𝑜𝑖𝑑(𝑤𝑥(𝑖)+𝑏).


**`squared error cost on the example from an earlier lab, now including the sigmoid`.**
*Training data:
<img width="624" alt="Screenshot 2024-09-19 at 5 54 46 PM" src="https://github.com/user-attachments/assets/4245f86a-dd6e-4497-b280-fad0c6904609">
<img width="660" alt="Screenshot 2024-09-19 at 5 55 33 PM" src="https://github.com/user-attachments/assets/1548c9c7-7f84-40d4-ad33-d7ea442c5497">
*The surface is not as smooth as the `soup bowl` from linear regression.
*Logistic regression requires a cost function more suitable to its non-linear nature. This starts with a Loss function. 

**`Logistic Loss Function`**
<img width="746" alt="Screenshot 2024-09-19 at 5 57 27 PM" src="https://github.com/user-attachments/assets/2c4597e6-7f5f-4226-9e33-fbd846d853d3">
*It uses a loss function more suited to the task of categorization where the target is 0 or 1 rather than any number. 
**Loss** is a measure of the difference of a single example to its target value while the
**Cost** is a measure of the losses over the training set

*Defined as 
𝑙𝑜𝑠𝑠(𝑓𝐰,𝑏(𝐱(𝑖)),𝑦(𝑖))is the cost for a single data point, which is:
<img width="412" alt="Screenshot 2024-09-19 at 6 00 00 PM" src="https://github.com/user-attachments/assets/5c39f835-b996-497a-9ccc-085db80504c2">
*𝑓𝐰,𝑏(𝐱(𝑖)) is the model's prediction, while 𝑦(𝑖) is the target value.
*𝑓𝐰,𝑏(𝐱(𝑖))=𝑔(𝐰⋅𝐱(𝑖)+𝑏) where function 𝑔 is the sigmoid function.

*The defining feature of this loss function is the fact that it uses two separate curves. One for the case when the target is zero or (𝑦=0) and another for when the target is one (𝑦=1). Combined, these curves provide the behavior useful for a loss function, namely, being zero when the prediction matches the target and rapidly increasing in value as the prediction differs from the target.

<img width="624" alt="Screenshot 2024-09-19 at 6 01 57 PM" src="https://github.com/user-attachments/assets/9caa01e4-155c-4f2f-b9fe-06bb5c20bf6c">
*Combined, the curves are similar to the quadratic curve of the squared error loss. Note, the x-axis is 𝑓𝐰,𝑏 which is the output of a sigmoid. The sigmoid output is strictly between 0 and 1.

*The loss function above can be rewritten to be easier to implement. 
𝑙𝑜𝑠𝑠(𝑓𝐰,𝑏(𝐱(𝑖)),𝑦(𝑖))=(−𝑦(𝑖)log(𝑓𝐰,𝑏(𝐱(𝑖)))−(1−𝑦(𝑖))log(1−𝑓𝐰,𝑏(𝐱(𝑖)))
*𝑦(𝑖) can have only two values, 0 and 1. One can then consider the equation in two pieces:
when 𝑦(𝑖)=0, the left-hand term is eliminated:

𝑙𝑜𝑠𝑠(𝑓𝐰,𝑏(𝐱(𝑖)),0)=(−(0)log(𝑓𝐰,𝑏(𝐱(𝑖)))−(1−0)log(1−𝑓𝐰,𝑏(𝐱(𝑖)))
=−log(1−𝑓𝐰,𝑏(𝐱(𝑖)))

and when 𝑦(𝑖)=1, the right-hand term is eliminated:
𝑙𝑜𝑠𝑠(𝑓𝐰,𝑏(𝐱(𝑖)),1)=(−(1)log(𝑓𝐰,𝑏(𝐱(𝑖)))−(1−1)log(1−𝑓𝐰,𝑏(𝐱(𝑖)))
=−log(𝑓𝐰,𝑏(𝐱(𝑖)))

*With the new logistic loss function, a cost function can be produced that incorporates the loss from all the examples. 

**`the cost vs parameters curve `**
<img width="918" alt="Screenshot 2024-09-19 at 6 06 02 PM" src="https://github.com/user-attachments/assets/bf198189-b336-49ab-bd05-084ebf93c995">
*well suited to gradient descent! It does not have plateaus, local minima, or discontinuities. Note, it is not a bowl as in the case of squared error. Both the cost and the log of the cost are plotted to illuminate the fact that the curve, when the cost is small, has a slope and continues to decline. 

_Code is found in the `Code`section, titled [logisticregression_logisticloss](https://github.com/corytishii/prompt_engineering/commit/fa8587e7adf863fb56ef0480ebbd0dc0a1056c66)

***

### Cost Function for Logistic Regression
**`Dataset`**
*The ataset used in the decision boundary.
<img width="461" alt="Screenshot 2024-09-19 at 6 38 03 PM" src="https://github.com/user-attachments/assets/7e87fe83-dfa3-4a69-a496-5bf2692686ac">
`X_train = np.array([[0.5, 1.5], [1,1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])  #(m,n)
y_train = np.array([0, 0, 0, 1, 1, 1])        
*The data points with label 𝑦=1 are shown as red crosses, while the data points with label 𝑦=0 are shown as blue circles.                                   #(m,)`
<img width="417" alt="Screenshot 2024-09-19 at 6 41 11 PM" src="https://github.com/user-attachments/assets/3b50e297-5bb4-4da7-ace0-707e51852fb5">

**`Cost function`**
*While developing a logistic loss function, loss is defined to apply to one example. We combine the losses to form the cost, which includes all the examples.
*the cost function is of the form
𝐽(𝐰,𝑏)=1𝑚∑𝑖=0𝑚−1[𝑙𝑜𝑠𝑠(𝑓𝐰,𝑏(𝐱(𝑖)),𝑦(𝑖))]
where
*𝑙𝑜𝑠𝑠(𝑓𝐰,𝑏(𝐱(𝑖)),𝑦(𝑖)) is the cost for a single data point, which is:
𝑙𝑜𝑠𝑠(𝑓𝐰,𝑏(𝐱(𝑖)),𝑦(𝑖))=−𝑦(𝑖)log(𝑓𝐰,𝑏(𝐱(𝑖)))−(1−𝑦(𝑖))log(1−𝑓𝐰,𝑏(𝐱(𝑖)))
*where m is the number of training examples in the data set and: 
<img width="163" alt="Screenshot 2024-09-19 at 6 44 10 PM" src="https://github.com/user-attachments/assets/69aa7b89-1819-42d9-9190-1f94e61da40b">

**`Code Description`**
*The algorithm for compute_cost_logistic loops over all the examples calculating the loss for each example and accumulating the total.
*Note: The variables X and y are not scalar values but matrices of shape (𝑚,𝑛) and (𝑚,) respectively, where 𝑛 is the number of features and 𝑚 is the number of training examples.
<img width="563" alt="Screenshot 2024-09-19 at 6 45 53 PM" src="https://github.com/user-attachments/assets/2b5d9f7d-81be-4729-994c-ea8497add18f">

*Check the implementation of the cost function using the cell below.
<img width="517" alt="Screenshot 2024-09-19 at 6 46 59 PM" src="https://github.com/user-attachments/assets/a1020b86-779a-4f6c-8d30-471c407a974e">
*The expected outputs matched.

**`Example`**
*What the cost function output is for a different value of 𝑤. 
*We plotted the decision boundary for 𝑏=−3,𝑤0=1,𝑤1=1. That is, we had b = -3, w = np.array([1,1]).

*Let's say we want to see if 𝑏=−4,𝑤0=1,𝑤1=1, or b = -4, w = np.array([1,1]) provides a better model.

*Plotting the decision boundary for these two different 𝑏 values to see which one fits the data better.
*For 𝑏=−3,𝑤0=1,𝑤1=1, we'll plot −3+𝑥0+𝑥1=0 (shown in blue)
*For 𝑏=−4,𝑤0=1,𝑤1=1, we'll plot −4+𝑥0+𝑥1=0 (shown in magenta)
<img width="483" alt="Screenshot 2024-09-19 at 6 49 50 PM" src="https://github.com/user-attachments/assets/c92bb807-9238-4b79-acd1-83100c87895b">
<img width="414" alt="Screenshot 2024-09-19 at 6 50 54 PM" src="https://github.com/user-attachments/assets/0acf0c30-6c2d-4cd6-87e3-ecb6ffefc4fa">
*`b = -4, w = np.array([1,1])` is a worse model for the training data. Let's find out if the cost function implementation reflects this finding.

<img width="710" alt="Screenshot 2024-09-19 at 6 52 42 PM" src="https://github.com/user-attachments/assets/fe9f40e8-8a19-4c6d-b36b-147d6676e550">
*The cost function behaves as expected and the cost for `b = -4, w = np.array([1,1])` is indeed higher than the cost for `b = -3, w = np.array([1,1])`


_Code is found in the `Code`section, titled [costfunction_logisticregression](https://github.com/corytishii/prompt_engineering/commit/a363a6ac6784a83a1d11ec1a6b8b978f4eb0292f)

***

### Gradient Descent -- Logistic Regression
**`Dataset`**
<img width="678" alt="Screenshot 2024-09-23 at
<img width="353" alt="Screenshot 2024-09-23 at 4 37 26 PM" src="https://github.com/user-attachments/assets/e6a13f33-55e0-45c0-9a7f-01b76f8633df">
 4 37 15 PM" src="https://
<img width="407" alt="Screenshot 2024-09-23 at 4 40 16 PM" src="https://github.com/user-attachments/assets/1a4e3af6-1d31-4bc4-b9fa-44ce4ea11b3f">
github.com/user-attachments/assets/a96591bd-0042-46d0-9cb7-ab0041a5d9f9">

**`Logistic Gradient Descent`**
*gradient descent algorithm utilizes the gradient calculation:
<img width="317" alt="Screenshot 2024-09-23 at 4 43 02 PM" src="https://github.com/user-attachments/assets/8b877eb6-b740-4758-a2c2-4df3367af2cd">
*gradient descent for logistic regression:
<img width="382" alt="Screenshot 2024-09-23 at 4 42 17 PM" src="https://github.com/user-attachments/assets/900f91ce-a95c-4117-b5f8-257484fd0c88">
*Where each iteration performs simultaneous updates on 𝑤𝑗 for all 𝑗, where 
<img width="267" alt="Screenshot 2024-09-23 at 4 42 04 PM" src="https://github.com/user-attachments/assets/9bc5d14c-e7e1-4ed4-9271-e8fd19349184">
*m is the number of training examples in the data set 
*𝑓𝐰,𝑏(𝑥(𝑖)) is the model's prediction, while 𝑦(𝑖) is the target
*For a logistic regression model
𝑧=𝐰⋅𝐱+𝑏
𝑓𝐰,𝑏(𝑥)=𝑔(𝑧)
where 𝑔(𝑧) is the sigmoid function:
<img width="94" alt="Screenshot 2024-09-23 at 4 47 14 PM" src="https://github.com/user-attachments/assets/40f33920-1c15-4615-9c5f-dfd26b957a4f">

**`Gradient Descent Implementation`**
*gradient descent algorithm implementation has two components: 
*The loop implementing equation

**`Calculating the Gradient, Code Description`**
*Implements equation (2),(3) above for all 𝑤𝑗 and 𝑏. There are many ways to implement this:
<img width="609" alt="Screenshot 2024-09-23 at 4 51 31 PM" src="https://github.com/user-attachments/assets/13b684ad-06c5-4953-96a7-3ef7671eea5b">

*Checked the implementation of the gradient function, came up with errors
<img width="720" alt="Screenshot 2024-09-23 at 4 52 41 PM" src="https://github.com/user-attachments/assets/2672f6df-929b-47e4-866f-4d052e67e262">

**`Gradient Descent Code`**
*Ran the run gradient descent, also came up with errors.
<img width="750" alt="Screenshot 2024-09-23 at 4 54 40 PM" src="https://github.com/user-attachments/assets/ee7767b5-00c5-46b2-8965-895f55b9b458">

**`Data set`**
*With two parameters, 𝑤, 𝑏, it is possible to plot the cost function using a contour plot to get a better idea of what gradient descent is up to.
<img width="354" alt="Screenshot 2024-09-23 at 4 56 34 PM" src="https://github.com/user-attachments/assets/ddc41bd0-0e71-4b9b-aa0c-b7fce3915d1c">
*The data points with label 𝑦=1 are shown as red crosses, while the data points with label 𝑦=0 are shown as blue circles.
<img width="424" alt="Screenshot 2024-09-23 at 4 58 12 PM" src="https://github.com/user-attachments/assets/14fd4005-3789-44f6-97d8-a9954b02101e">

`w_range = np.array([-1, 7])
b_range = np.array([1, -14])
quad = plt_quad_logistic( x_train, y_train, w_range, b_range )`
<img width="838" alt="Screenshot 2024-09-23 at 4 59 38 PM" src="https://github.com/user-attachments/assets/be25fc03-8b98-4ddf-86b0-9c2811e0dc4e">



_Code is found in the `Code`section, titled [gradientdescent_logisticregression](https://github.com/corytishii/prompt_engineering/commit/cc162fa1cbf94e817c154453580eb14f9ae6ba1d)


***

### Logistic Regression using Scikit-Learn
**`Dataset`**
`import numpy as np

X = np.array([[0.5, 1.5], [1,1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])
y = np.array([0, 0, 0, 1, 1, 1])`

**`Fit the Model`**
*The code below imports the [logistic regression model](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression) from scikit-learn. We can fit this model on the training data by calling `fit` function.
<img width="653" alt="Screenshot 2024-09-23 at 5 11 29 PM" src="https://github.com/user-attachments/assets/7f2ad5f6-98ab-466b-ad70-b3888aa68512">

**`Make Predictions`**
*The predictions made by this model by calling the `predict` function.
<img width="383" alt="Screenshot 2024-09-23 at 5 25 32 PM" src="https://github.com/user-attachments/assets/e9fc5814-bd22-4566-bc69-ec3772a54041">

**`Calculate accuracy`**
*We can calculate this accuracy of this model by calling the `score` function.
<img width="483" alt="Screenshot 2024-09-23 at 5 26 39 PM" src="https://github.com/user-attachments/assets/d3bd9813-f465-4e34-a68e-47073db233ec">

_Code is found in the `Code`section, titled [logisticregression_scikit-learn](https://github.com/corytishii/prompt_engineering/commit/4d2c9972733c89424aab9c2cb7bd814cd2b4c70e)

***

###Overfitting
**`Goals`**
`%matplotlib widget
import matplotlib.pyplot as plt
from ipywidgets import Output
from plt_overfit import overfit_example, output
plt.style.use('./deeplearning.mplstyle')`

**`Overfitting`**
`plt.close("all")
display(output)
ofit = overfit_example(False)`
<img width="773" alt="Screenshot 2024-09-23 at 5 59 57 PM" src="https://github.com/user-attachments/assets/e14a0487-c8c4-496d-b553-5304a819e94e">
<img width="759" alt="Screenshot 2024-09-23 at 6 00 17 PM" src="https://github.com/user-attachments/assets/5701f520-000c-47c4-bcd5-09f995692ea7">
<img width="716" alt="Screenshot 2024-09-23 at 6 00 41 PM" src="https://github.com/user-attachments/assets/63309148-bf94-4faa-8fcd-7647140177aa">

*The 'ideal' curves represent the generator model to which noise was added to achieve the data set.
*'fit' does not use pure gradient descent to improve speed. These methods can be used on smaller data sets. 


_Code is found in the `Code`section, titled [overfitting](https://github.com/corytishii/prompt_engineering/commit/fb914787447e7430df490b62dcced579159d1714)

***

### Regularized Cost and Gradient
**`import numpy as np
%matplotlib widget
import matplotlib.pyplot as plt
from plt_overfit import overfit_example, output
from lab_utils_common import sigmoid
np.set_printoptions(precision=8)`**

**`Adding regularization`**
<img width="870" alt="Screenshot 2024-09-25 at 4 03 16 PM" src="https://github.com/user-attachments/assets/6aa7106c-53d5-4f06-b930-654d6a5b1286">
*`Cost`
*Functions differ significantly between linear and logistic regression, but adding regularization to the equations is the same.
*`Gradient`
*The gradient functions for linear and logistic regression are very similar. They differ only in the implementation of 𝑓𝑤𝑏.

**`Cost functions with regularization`**
**Cost function for regularized linear regression**
*The equation for the cost function regularized linear regression:
<img width="984" alt="Screenshot 2024-09-25 at 4 06 47 PM" src="https://github.com/user-attachments/assets/60cefe20-9b57-40a9-9668-58dba70f57d4">
*To the cost function without regularization:
<img width="260" alt="Screenshot 2024-09-25 at 4 07 52 PM" src="https://github.com/user-attachments/assets/462b1dad-ac76-4dae-8a9e-c25dc0a09a42">
*The key difference is the regularization term: 
<img width="89" alt="Screenshot 2024-09-25 at 4 08 20 PM" src="https://github.com/user-attachments/assets/83e8a8fa-fb63-4ab4-bb1a-5da55ba7366e">
*Encourages gradient descent to minimize the size of the parameters.

*The standard pattern is being used, a `for loop` over all `m`.
*After the code was implemented & ran:
<img width="637" alt="Screenshot 2024-09-25 at 4 10 55 PM" src="https://github.com/user-attachments/assets/71c9764b-fd9e-4fff-a8f0-75d50f76a941">

**`Cost function for regularized logistic regression`**
*In regularized logistic regression, the cost function is of the form : <img width="983" alt="Screenshot 2024-09-25 at 4 12 13 PM" src="https://github.com/user-attachments/assets/13a82a95-c598-41d9-9186-a0fc7a39b6ea">
*& Then to the cost function without regularization:<img width="515" alt="Screenshot 2024-09-25 at 4 13 10 PM" src="https://github.com/user-attachments/assets/1d1cdf37-5154-4b4a-8405-32180f4be1cb">
*The case in linear regression above, the difference is the regularization term: 
<img width="91" alt="Screenshot 2024-09-25 at 4 13 43 PM" src="https://github.com/user-attachments/assets/0fc86d5f-a9c9-46a9-8a75-f72636885b6f">
*This term encourages gradient descent to minimize the size of the parameters. The parameter 𝑏 is not regularized.

*`Ran the cell`
<img width="653" alt="Screenshot 2024-09-25 at 4 15 44 PM" src="https://github.com/user-attachments/assets/c42d4e68-15fd-4733-af57-0f4d189e8e9d">

*`Gradient descent with regularization`*
*Algorithm for running gradient descent does not change with regularization:
<img width="319" alt="Screenshot 2024-09-25 at 4 32 07 PM" src="https://github.com/user-attachments/assets/22f25ce3-f152-40e8-9441-342d722a8da7">
*Where each iteration performs simultaneous updates on 𝑤𝑗 for all 𝑗.
*Its main change with regularization is computing the gradients.

*`Computing the Gradient with regularization (both linear/logistic)`*
*Gradient calculation for both linear and logistic regression are nearly identical, differing only in computation of 𝑓𝐰𝑏.
<img width="642" alt="Screenshot 2024-09-25 at 4 34 46 PM" src="https://github.com/user-attachments/assets/e5935433-8735-494b-98a5-bedde2920715">

*The term which adds regularization is: <img width="45" alt="Screenshot 2024-09-25 at 4 35 57 PM" src="https://github.com/user-attachments/assets/559ed49a-f0c5-415b-b878-e8f099c3bf88">

**`Gradient function for regularized linear regression`**
*`Ran the cell`
<img width="781" alt="Screenshot 2024-09-25 at 4 37 06 PM" src="https://github.com/user-attachments/assets/68c61a8c-d65c-456e-bba7-663e7a7b3f22">

**`Gradient function for regularized logistic regression`**
<img width="715" alt="Screenshot 2024-09-25 at 4 38 32 PM" src="https://github.com/user-attachments/assets/b134a51f-37ca-4b6b-bf63-354d1f82c440">
*`Ran the cell`
<img width="794" alt="Screenshot 2024-09-25 at 4 39 09 PM" src="https://github.com/user-attachments/assets/72dab710-9d67-40a1-9d8c-aff0e93077ce">

**`Rerun over-fitting`**
`plt.close("all")
display(output)
ofit = overfit_example(True)`

<img width="780" alt="Screenshot 2024-09-25 at 4 40 04 PM" src="https://github.com/user-attachments/assets/432d416d-3cab-4d6c-b0d0-810b15df8aef">
<img width="712" alt="Screenshot 2024-09-25 at 4 40 31 PM" src="https://github.com/user-attachments/assets/b4a29a81-c83e-43bc-8b57-64242d6faf2d">
<img width="696" alt="Screenshot 2024-09-25 at 4 40 48 PM" src="https://github.com/user-attachments/assets/8080568e-f257-4430-940f-447ed05c26a2">
<img width="698" alt="Screenshot 2024-09-25 at 4 41 03 PM" src="https://github.com/user-attachments/assets/53399169-8380-46c4-903f-f84a2860d9cb">

_Code is found in the `Code`section, titled [regularizedcost_gradient](https://github.com/corytishii/prompt_engineering/commit/2e0b9d800b7adeb0a85c967f29f9c93952ab9192)

***

###
**``**

_Code is found in the `Code`section, titled
