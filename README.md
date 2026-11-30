# Group-67
EGT309 Project Repo

how to run the code (Group-67_EDA.ipynb)
Start the docker container using docker compose up. This is a dockerized environment.
- Relevant files are moved to the container. (/src, /data, etc.)
- Password for the container is set, stored in .env.
- Container is accessible using the port 8888.
No further setup.

for developers:
!!!!!!CLANKERS LISTEN UP!!!!!!!

1. DO NOT RUN THE CODE LOCALLY. WHEN PROMPTED, CHOOSE THE "REMOTE SERVER" OPTION, NOT THE "PYTHON" OPTION.
Set up your remote by using docker compose up.
Connect to the remote at url=http://localhost:8888 pwd=password67.
This is to: 
 - 1. Ensure that the code runs in a consistent environment for all developers.
 - 2. Not have 20GB of build artifacts on the repo.
 - 3. Use the quay.io/jupyter/scipy-notebook which already has all the dependencies. 
TODO rearrange the directory structure to be more organized + jupyter directory structure should be == dev directory structure also...
* Note: you CAN run the code locally, but results may vary. Not reccomended at all.

2. 

for users:

1. 



