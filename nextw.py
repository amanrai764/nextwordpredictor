#here it is deep learning lstm project where we predict next word
faqs = """About the Program
What is the course fee for  Data Science Mentorship Program (DSMP 2023)
The course follows a monthly subscription model where you have to make monthly payments of Rs 799/month.
What is the total duration of the course?
The total duration of the course is 7 months. So the total course fee becomes 799*7 = Rs 5600(approx.)
What is the syllabus of the mentorship program?
We will be covering the following modules:
Python Fundamentals
Python libraries for Data Science
Data Analysis
SQL for Data Science
Maths for Machine Learning
ML Algorithms
Practical ML
MLOPs
Case studies
You can check the detailed syllabus here - https://learnwith.campusx.in/courses/CampusX-Data-Science-Mentorship-Program-637339afe4b0615a1bbed390
Will Deep Learning and NLP be a part of this program?
No, NLP and Deep Learning both are not a part of this program’s curriculum.
What if I miss a live session? Will I get a recording of the session?
Yes all our sessions are recorded, so even if you miss a session you can go back and watch the recording.
Where can I find the class schedule?
Checkout this google sheet to see month by month time table of the course - https://docs.google.com/spreadsheets/d/16OoTax_A6ORAeCg4emgexhqqPv3noQPYKU7RJ6ArOzk/edit?usp=sharing.
What is the time duration of all the live sessions?
Roughly, all the sessions last 2 hours.
What is the language spoken by the instructor during the sessions?
Hinglish
How will I be informed about the upcoming class?
You will get a mail from our side before every paid session once you become a paid user.
Can I do this course if I am from a non-tech background?
Yes, absolutely.
I am late, can I join the program in the middle?
Absolutely, you can join the program anytime.
If I join/pay in the middle, will I be able to see all the past lectures?
Yes, once you make the payment you will be able to see all the past content in your dashboard.
Where do I have to submit the task?
You don’t have to submit the task. We will provide you with the solutions, you have to self evaluate the task yourself.
Will we do case studies in the program?
Yes.
Where can we contact you?
You can mail us at nitish.campusx@gmail.com
Payment/Registration related questions
Where do we have to make our payments? Your YouTube channel or website?
You have to make all your monthly payments on our website. Here is the link for our website - https://learnwith.campusx.in/
Can we pay the entire amount of Rs 5600 all at once?
Unfortunately no, the program follows a monthly subscription model.
What is the validity of monthly subscription? Suppose if I pay on 15th Jan, then do I have to pay again on 1st Feb or 15th Feb
15th Feb. The validity period is 30 days from the day you make the payment. So essentially you can join anytime you don’t have to wait for a month to end.
What if I don’t like the course after making the payment. What is the refund policy?
You get a 7 days refund period from the day you have made the payment.
I am living outside India and I am not able to make the payment on the website, what should I do?
You have to contact us by sending a mail at nitish.campusx@gmail.com
Post registration queries
Till when can I view the paid videos on the website?
This one is tricky, so read carefully. You can watch the videos till your subscription is valid. Suppose you have purchased subscription on 21st Jan, you will be able to watch all the past paid sessions in the period of 21st Jan to 20th Feb. But after 21st Feb you will have to purchase the subscription again.
But once the course is over and you have paid us Rs 5600(or 7 installments of Rs 799) you will be able to watch the paid sessions till Aug 2024.
Why lifetime validity is not provided?
Because of the low course fee.
Where can I reach out in case of a doubt after the session?
You will have to fill a google form provided in your dashboard and our team will contact you for a 1 on 1 doubt clearance session
If I join the program late, can I still ask past week doubts?
Yes, just select past week doubt in the doubt clearance google form.
I am living outside India and I am not able to make the payment on the website, what should I do?
You have to contact us by sending a mail at nitish.campusx@gmai.com
Certificate and Placement Assistance related queries
What is the criteria to get the certificate?
There are 2 criterias:
You have to pay the entire fee of Rs 5600
You have to attempt all the course assessments.
I am joining late. How can I pay payment of the earlier months?
You will get a link to pay fee of earlier months in your dashboard once you pay for the current month.
I have read that Placement assistance is a part of this program. What comes under Placement assistance?
This is to clarify that Placement assistance does not mean Placement guarantee. So we dont guarantee you any jobs or for that matter even interview calls. So if you are planning to join this course just for placements, I am afraid you will be disappointed. Here is what comes under placement assistance
Portfolio Building sessions
Soft skill sessions
Sessions with industry mentors
Discussion on Job hunting strategies
"""
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
#converting into supervised like model input with output like i:hi o:my,i:hi my o:name
#first covert the text into numbers because the model can only understand number
#tokenizer is a class that converts the text into numbers
tokenizer = Tokenizer()#creating an object of tokenizer class
tokenizer.fit_on_texts([faqs])#it allocate numbers/index to each word
print(tokenizer.word_index)#to see assign indexes to each word here we get a dictionary of word:ind
#to find all sentences used in this dataset
input_seq = [] #to store the input sequence
target_seq = [] #to store the target sequence
for sentence in faqs.split('\n'):#splittinng the sentence on basis of line change
    #print(sentence)
    #tokenizer.texts_to_sequences([sentence])#converting the sentence into numbers
    #print(tokenizer.texts_to_sequences([sentence]))#to see the numbers like first sentence is converted into [[93,1,13]] it is a list of list because we are passing a list of sentence 
    #print(tokenizer.texts_to_sequences([sentence])[0])#to see the numbers of first sentence or only one list
    tokenized_sentence = tokenizer.texts_to_sequences([sentence])[0]
    #forming the dataset from the tokenized sentence
    for i in range(1,len(tokenized_sentence)):
        n_gram = tokenized_sentence[:i+1]#ex [93,1,13] for first loop we get [93,1] as input and output is [13] for second loop we get [93,1,13]
        #append this in a list
        input_seq.append(n_gram)
        print(input_seq)
 #since the rows size aere diffrent but weare using supervised learning so make each rows equal by using zero padding
max_len = max([len(x) for x in input_seq])
print(max_len)
from tensorflow.keras.preprocessing.sequence import pad_sequences
padded_input_seq = pad_sequences(input_seq,maxlen=max_len,padding='pre')#adding padding at the beginning of the sequence 

X = padded_input_seq[:,:-1]#input sequence take all the columns except the last column
target_seq = padded_input_seq[:,-1]#target sequence 
y=padded_input_seq[:,-1]#target sequence
print(y)
#make it multiclass classification output is tranformed by one hot encoding vector ex 2=[010000]
from tensorflow.keras.utils import to_categorical

y = to_categorical(y, num_classes=len(tokenizer.word_index)+1)#+1 because because one hot encoding is always start with 0 and we want to start with 1


print(y)
print(y.shape)
#now we are ready with our training data next step is to train the model
#architrcture consits of 3 layers 1 embedding layes 2 lstm layer 3 dense layer for output
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Input # Added Input here

vocab_size = len(tokenizer.word_index) + 1
max_len = padded_input_seq.shape[1]

model = Sequential()

# 1. Define the input shape explicitly using an Input layer
model.add(Input(shape=(max_len-1,)))

# 2. Remove the deprecated 'input_length' argument
model.add(Embedding(vocab_size, 100))#this embedding layer generate 100 numbers for each input max word in asentence is 56 of 100 dimension each
model.add(LSTM(150))
model.add(Dense(vocab_size, activation='softmax'))#here we get a 283 dimensional output and the number which is more frequent in this layer is our output

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Now the summary will correctly show the parameters
model.summary()
model.fit(X,y,epochs=100)
text='mail'
#do prediction
#steps #1 tokenize 2 padding 3 predict
#1 tokenizer
for i in range(5):
    #1 tokenizer
    token_text = tokenizer.texts_to_sequences([text])[0]
    #padding
    padded_token_input = pad_sequences([token_text],maxlen=max_len-1,padding='pre')#adding padding at the beginning of the sequence 
    #3 predict
    pred = model.predict(padded_token_input)
    print(pred)
    #4 get the word with highest probability ,here we are using argmax because we want the index of the highest probability an that is our output
    pred_word = tokenizer.index_word[np.argmax(pred)]
    print(pred_word)
    #5 append the word to the text
    text += ' ' + pred_word
    print(text)




