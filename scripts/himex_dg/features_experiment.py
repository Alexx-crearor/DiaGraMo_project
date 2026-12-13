"""Run the geometry, motor hierarchy and full factorial cross-task ablations."""
import argparse
from itertools import combinations

from nested import inputs, np, search
from representations import cache_matrix, read_matrix
from residuals import conditional_null, cross_task, task_pairs
from raw_temporal_v2_lite_common import awake_during_session


def run(phase):
    data=inputs()
    components={'Kinematic': data['X']}
    if phase=='P2':
        cache_matrix(data,'P2')
    components.update(read_matrix(data,'P2'))
    reps=['Kinematic','GeoTime','GeoArc','Kinematic+GeoTime','Kinematic+GeoArc','Kinematic+GeoTime+GeoArc']
    if phase in ('P3','P4'):
        if phase=='P3':
            cache_matrix(data,'P3')
        components.update(read_matrix(data,'P3'))
        components['Geometry']=np.column_stack([components['GeoTime'],components['GeoArc']])
        reps=['Kinematic','Geometry','Hierarchical','Kinematic+Hierarchical','Geometry+Hierarchical',
              'Kinematic+Geometry+Hierarchical']
    pairs=task_pairs(components['Adaptation'],data['schema']['tasks']) if phase=='P4' else []
    if phase=='P4':
        names=['Kinematic','Geometry','Hierarchical','CrossTask']
        reps=['+'.join(subset) for size in range(1,5) for subset in combinations(names,size)]

    def matrix(rep,train,test):
        a,b=[],[]
        for name in rep.split('+'):
            if name=='CrossTask':
                x,z=cross_task(pairs,data['y'],train,test)
            else:
                x,z=components[name][train],components[name][test]
            a.append(x)
            b.append(z)
        return np.column_stack(a),np.column_stack(b)

    if phase=='P4':
        block=np.column_stack([components[name] for name in ('Kinematic','Geometry','Hierarchical')])
        conditional_null(data,block,pairs)
    search(matrix,data,phase,reps,['LightGBM','ElasticNet'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['P2','P3','P4'])
    with awake_during_session():
        run(parser.parse_args().phase)
