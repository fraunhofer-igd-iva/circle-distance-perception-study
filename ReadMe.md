# Minding the Gap: A Quantitative Comparison of Distance Perception on Open vs. Closed Circles

This is the repository for replicating our statistical analysis in our primary evaluation. 
This read-me guides you through the setup of this project.



## Authors
- [Jonas Stromberg](https://orcid.org/0000-0002-8683-4641), [Fraunhofer IGD](https://www.igd.fraunhofer.de/)
- [Hendrik Lücke-Tieke](https://orcid.org/0000-0002-0934-6820), [Fraunhofer IGD](https://www.igd.fraunhofer.de/)
- [Tobias Mertz](https://orcid.org/0000-0001-5284-4350), [Fraunhofer IGD](https://www.igd.fraunhofer.de/)
- [Thorsten May](https://orcid.org/0000-0001-8027-2687), [Fraunhofer IGD](https://www.igd.fraunhofer.de/)
- [Jörn Kohlhammer](https://orcid.org/0000-0003-1706-8979), [Fraunhofer IGD](https://www.igd.fraunhofer.de/) and [TU Darmstadt](https://www.tu-darmstadt.de/)



## Data
Data is available in `./data`. 
There is a dedicated ReadMe file for it.

Additional material is available at [OSF](https://doi.org/10.17605/OSF.IO/SCJQY).



## Run Project

### 0. Requirements
This project is tested with: 
- Windows 11
- [Python](https://www.python.org/), version 3.10.9
- [Pip](https://pip.pypa.io/), version 26.0.1


### 1. Create a new virtual Environment

First, you have to create a new virtual environment.
Open a commandline in the root of this repository and run:

````commandline
py -m venv .venv 
.venv\Scripts\activate 
````

This creates a new virtual environment and opens it. 



### 2. Prepare Pip
Upgrade [Pip](https://pip.pypa.io/) to the newest version

````commandline
py -m pip install --upgrade pip
````

and confirm, that everything worked well: 

````commandline
py -m pip --version
````

This should print the version number of Pip to console. 



### 3. Install required Packages
You can find a list of required packages in ``.\requirements.txt``.
To install all required packages in your virtual environment, you can run: 

````commandline
py -m pip install -r requirements.txt
````



### 4. Start the Jupyter Notebook
To start the jupyter notebook, run: 

````commandline
jupyter notebook .\Evaluation.ipynb
````

Your browser should open and display the notebook at 
[http://localhost:8889/notebooks/Tasks%20-%20All.ipynb](http://localhost:8889/notebooks/Tasks%20-%20All.ipynb).
