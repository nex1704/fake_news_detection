#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[3]:


sns.set_style("whitegrid")


# In[4]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\Fake.csv.zip")


# In[5]:


df


# In[6]:


df.head()


# In[7]:


df.info()


# In[8]:


df.shape


# In[9]:


df.isnull().sum()


# In[10]:


df.describe()


# sns.histplot(df["subject"])

# In[12]:


sns.countplot(x=df["subject"])


# In[13]:


df['text_length']=df['text'].apply(len)


# In[15]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="subject",y="text_length")
plt.title("sub vs text")
plt.xlabel("subject")
plt.ylabel("text")
plt.show()


# In[ ]:




