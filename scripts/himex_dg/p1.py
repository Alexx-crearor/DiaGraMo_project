"""Benchmark tabular classifiers on the locked Kinematic matrix."""
from nested import inputs, search
from raw_temporal_v2_common import gpu_worker
from raw_temporal_v2_lite_common import awake_during_session

CLASSIFIERS = ['LightGBM','CatBoost','SVM','ElasticNet','TabPFN','TabICL','EBM']


if __name__=='__main__':
    data=inputs()
    x=data['X']

    def matrix(rep, train, test):
        return x[train], x[test]

    with gpu_worker(), awake_during_session():
        search(matrix,data,'P1',['Kinematic'],CLASSIFIERS)
