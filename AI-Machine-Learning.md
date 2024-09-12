# Machine Learning

### Model Representation & Linear Regression

`Model Function`
<img width="626" alt="Screenshot 2024-09-12 at 3 31 23 PM" src="https://github.com/user-attachments/assets/533ef8ae-3ce1-4763-91ba-a00276912b3a">

`Notations`
<img width="736" alt="Screenshot 2024-09-12 at 3 31 35 PM" src="https://github.com/user-attachments/assets/23513822-da1f-4d2a-b75e-fe144ef0dae7">

`Problem Statement`
<img width="374" alt="Screenshot 2024-09-12 at 3 31 48 PM" src="https://github.com/user-attachments/assets/159b84e1-eae3-40d0-ab7a-49005c9bb13e">
<img width="262" alt="Screenshot 2024-09-12 at 3 31 53 PM" src="https://github.com/user-attachments/assets/3bbcc3ac-8871-4f94-8ee4-656b1d57e1ec">

`Model Function`
<img width="372" alt="Screenshot 2024-09-12 at 3 32 09 PM" src="https://github.com/user-attachments/assets/d7addbcc-9a5c-454c-804a-3a31bc4ab9ea">

***

### Cost Function
`Cost Function`
### The `cost` function for linear regression with one variable.
<img width="962" alt="Screenshot 2024-09-12 at 4 38 41 PM" src="https://github.com/user-attachments/assets/c6bf4081-7a45-433d-b6f3-2fae1af7bf06">

`Problem Statement`
<img width="254" alt="Screenshot 2024-09-12 at 4 38 56 PM" src="https://github.com/user-attachments/assets/9b04fa5d-1e96-49fb-8022-52f79a225b9d">

`Computing Cost`
<img width="993" alt="Screenshot 2024-09-12 at 4 39 17 PM" src="https://github.com/user-attachments/assets/14bcf720-cc77-4a39-853b-67fa4e9aea30">
*𝑓𝑤,𝑏(𝑥(𝑖)) is our prediction for example 𝑖 using parameters 𝑤,𝑏. 
*(𝑓𝑤,𝑏(𝑥(𝑖))−𝑦(𝑖))2 is the squared difference between the target value and the prediction. 
*These differences are summed over all the `𝑚` examples and divided by `2m` to produce the cost, 𝐽(𝑤,𝑏). 

`Cost Function Intuition`
<img width="371" alt="Screenshot 2024-09-12 at 4 39 34 PM" src="https://github.com/user-attachments/assets/9841808e-cf95-4513-9391-ad4e84f4a181">
*Finding a model 𝑓𝑤,𝑏(𝑥)=𝑤𝑥+𝑏, with parameters 𝑤,𝑏, which will accurately predict house values given an input 𝑥. The cost is a measure of how accurate the model is on the training data.
*This shows that if 𝑤 and 𝑏 can be selected such that the predictions 𝑓𝑤,𝑏(𝑥) match the target data 𝑦, the (𝑓𝑤,𝑏(𝑥(𝑖))−𝑦(𝑖))2 term will be zero and the cost minimized. 

