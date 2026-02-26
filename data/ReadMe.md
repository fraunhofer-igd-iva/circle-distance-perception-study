# Read Me

This file contains information about the interview raw data.
The interview was done with [SoSciSurvey](https://www.soscisurvey.de/).
For more information please refer to the [documentation](https://www.soscisurvey.de/help/doku.php/en:start).

The raw data file is ```./interview.csv```. 

A description of the variables is given in the codebook ```./codebook.xlsx```.

The output of the generators are provided per task in ```./suite-for-<task>.csv```. 
A description of the columns is given in the following. 



## Suite for $T_{NEA}$ and $T_{FAR}$
Both tasks $T_{NEA}$ and $T_{FAR}$ have the same configuration.

Description for columns of suite ```suite-for-nearest.csv``` and ```suite-for-farthest.csv``` is:

```
id                   Trial id
open                 True, if the circle is open, False if the circle is closed
edge                 See below.
n_points             Number of points in total (= #distractors + 1 query + 1 target)
points               Position of points along the axis. The axis is assumed to be in [0, 1]
neighborhood_rank    Distance rank of data point to the query. 
                     Query point as rank 0, target for $T_{NEA}$ has rank 1 and target for $T_{FAR}$ has largest rank
distances            Total distance (in range [0,1], computed with Radial Euclidean) of points to the query.
```

Definition of "Edge"-Attribute:
```
 Definition of "Edge"-Attribute:
     In case of open axis:    Edge is 0, if the query point is somewhere on the axis.
                              Edge is 1, if the query point is on the left pol of the axis = 0°.
                              Edge is 2, if the query point is on the right pol of the axis = 360°.

     In case of closed axis:                   Similarity
                                      |   No   |   cc   |   cw   |
                                  ----|--------|--------|--------|
                               D  No  |   00   |   10   |   20   |
                               i  ----|--------|--------|--------|
                               s  cc  |   01   |   11   |   21   |
                               s  ----|--------|--------|--------|
                               i  cw  |   02   |   12   |   22   |
                               m  ----|--------|--------|--------|

       no = not crossing 0°
       cc = crossing 0° counterclockwise
       cw = crossing 0° counterclockwise
```



## Suite for $T_{OOT}$
Description for columns of suite ```suite-for-out-of-two.csv``` is:

```
id                   Trial id
open                 True, if the circle is open, False if the circle is closed
n_points             Number of points in total (= #distractors + 1 query + 1 target)
edge                 See below.
configuration        See below.
points               Position of points along the axis. The axis is assumed to be in [0, 1]
neighborhood_rank    Distance rank of data point to the query. Query point as rank 0.
distances            Total distance (in range [0,1], computed with Radial Euclidean) of points to the query.
options              Indices of the two provided options as an array
```

Definition of "Edge"-Attribute:
```
Definition of "Edge"-Attribute:
    In case of open axis:    Edge is 0, if the query point is somewhere on the axis
                             Edge is 1, if the query point is on the left pol of the axis = 0°
                             Edge is 2, if the query point is on the right pol of the axis = 360°
    In case of closed axis:                  close option
                                     |   No   |   cc   |   cw   |
                                 ----|--------|--------|--------|
                              f  No  |   00   |   10   |   20   |
                              a  ----|--------|--------|--------|
                              r  cc  |   01   |   11   |   21   |
                                 ----|--------|--------|--------|
                              o  cw  |   02   |   12   |   22   |
                              p  ----|--------|--------|--------|
      no = not crossing 0°
      cc = crossing 0° counterclockwise
      cw = crossing 0° counterclockwise
```

Definition of "Configuration"-Attribute. In case of closed circle, the shorter distance between the query and 
both options is decisive for the decision of the configuration attribute.
 
```
Definition of "Configuration"-Attribute:
    0: Query is between both options, Target is counter-clockwise
    1: Query is between both options, Target is clockwise
    2: Query is right (counter-clockwise) from both options
    3: Query is left (clockwise) from both options
```


## Suite for $T_{CLU}$
Used trials are listed in the codebook.

Description for columns of suite ```suite-for-clustering.csv``` is:

```
id                   Trial id
open                 True, if the circle is open, false if the circle is closed
edge                 If open=False: True, if a cluster extends across the gap, otherwise false.
                     If open=True: Always False.
n_points             Number of points in total
points               Position of points along the axis as an array. The axis is assumed to be in [0, 1]
borders              Position of borders of the intended clusters as an array
                     On odd indices, a cluster starts, on even indices, the cluster ends.
distances            Distances between neighboring points on the one-dimensional axis      
n_cluster_seeds      Number of intended clusters
n_cluster_min        Alorithmic determined minimum estimated visible number of clusters
n_cluster_max        Alorithmic determined maximum estimated visible number of clusters
n_cluster_db_silh    Number of clusters determined via the silhouette score
```
